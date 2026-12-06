import torch
from torch import optim
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import random
import copy
import argparse
import warnings
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, f1_score, accuracy_score
from torch.utils.data import DataLoader
from timm.scheduler import CosineLRScheduler
from dataloader import collate_fn

# Project model and dataset imports.
from models import GESNet
from dataloader import CustomVideoDataset
from utils import get_element_wise_mask_inverse

import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")


# 1. Environment setup and random seeds
def set_random_seed(seed=3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

def worker_init_fn(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)

# 2. Score normalization
def normalize_score(score, task='SU', epsilon=0.01):
    if task == 'SU':
        min_score = 8
        max_score = 30
    elif task == 'NP':
        min_score = 7
        max_score = 24
    elif task == 'All_SU' or task == 'All_NP':
        min_score = 7
        max_score = 30
    elif task == 'RARP':
        min_score = 18
        max_score = 28
    else:
        raise ValueError(f"Unknown task name: {task}")
    norm_score = (score - min_score) / (max_score - min_score)
    norm_score = norm_score * (1 - 2 * epsilon) + epsilon  # [epsilon, 1-epsilon]
    return norm_score

def denormalize_score(norm_score, task='SU', epsilon=0.01):
    score = (norm_score - epsilon) / (1 - 2 * epsilon)
    if task == 'SU':
        min_score = 8
        max_score = 30
    elif task == 'NP':
        min_score = 7
        max_score = 24
    elif task == 'All_SU' or task == 'All_NP':
        min_score = 7
        max_score = 30
    elif task == 'RARP':
        min_score = 18
        max_score = 28
    else:
        raise ValueError(f"Unknown task name: {task}")
    return score * (max_score - min_score) + min_score


def compute_normalized_sequence_losses(output, g_labels, e_labels, lengths, criteria):
    """
    Length-normalized action, error, and temporal smoothing losses.
    """
    num_stages = len(output['gestures'])
    B, _, T = output['gestures'][0].shape
    device = g_labels.device
    # Valid-frame mask: [B, T].
    mask = torch.arange(T).to(device).expand(B, T) < lengths.unsqueeze(1)
    mask_f = mask.float()
    # TMSE mask with T-1 length: [B, T-1].
    mask_tmse = mask_f[:, 1:]
    total_gest, total_err, total_tmse = 0.0, 0.0, 0.0
    for i in range(num_stages):
        # 1. Action classification with per-frame CE loss.
        gest_raw = F.cross_entropy(output['gestures'][i], g_labels, reduction='none')
        total_gest += (gest_raw * mask_f).sum(dim=1) / (lengths.float() + 1e-6)
        # 2. Error detection.
        err_raw = F.cross_entropy(output['errors'][i], e_labels, reduction='none')
        total_err += (err_raw * mask_f).sum(dim=1) / (lengths.float() + 1e-6)
        # 3. TMSE temporal smoothing.
        log_probs = F.log_softmax(output['errors'][i], dim=1)
        # Squared log-probability differences between adjacent frames.
        diff = (log_probs[:, :, 1:] - log_probs[:, :, :-1]) ** 2
        # Focus on transitions in the error state.
        tmse_raw = diff[:, 1, :] * mask_tmse
        total_tmse += tmse_raw.sum(dim=1) / (lengths.float() - 1 + 1e-6)
    # Average over the batch and normalize by stage count.
    return total_gest.mean() / num_stages, total_err.mean() / num_stages, total_tmse.mean() / num_stages


# 3. Training and validation
def train_one_epoch(model, dataloader, optimizer, criteria, device, task_name, epoch, args):
    model.train()
    total_loss = 0.0
    # --- Temperature annealing ---
    tau_start, tau_end, anneal_epochs = 1.0, 0.1, 60
    tau = max(tau_end, tau_start - (tau_start - tau_end) * (epoch / anneal_epochs))
    # Match the authors' released upstream training implementation.
    # These weights differ from the compact loss formula in the paper.
    w_mse, w_mae = 5.0, 20.0
    w_gest = max(0.2, 0.6 - (epoch / 200))
    w_err, w_tmse = 0.5, args.lambda_ * 0.5
    w_cot = 0.5
    w_global_energy = 1.0
    # Loss monitor.
    monitor = {
        'total': 0.0,
        'skill': 0.0,
        'ms_tcn': 0.0,
        'cot': 0.0,
        'g16': 0.0,
        'mask_rate': 0.0
    }

    accumulation_steps = args.grad_accum_steps
    num_batches = len(dataloader)
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, data in enumerate(dataloader):
        names, lengths, dv3_feat, e_labels, g_labels, s_label = data
        dv3_feat, g_labels, lengths = dv3_feat.to(device), g_labels.to(device).long(), lengths.to(device)
        e_labels, s_label = e_labels.to(device).long(), s_label.to(device)
        s_norm = torch.tensor([normalize_score(s.item(), task_name) for s in s_label]).to(device).float()

        # A. Inverse scheduled sampling.
        masked_g_labels, current_rate = get_element_wise_mask_inverse(g_labels, lengths, epoch, start_pct=0.30)
        # B. Forward pass with v_jitter.
        output = model(dv3_feat, masked_g_labels, lengths, tau=tau)
        # C. Regression loss for the main KPI.
        loss_skill = w_mse * criteria['mse'](output['score'], s_norm) + \
                     w_mae * criteria['l1'](output['score'], s_norm)
        # D. Length-normalized TCN supervision.
        l_gest, l_err, l_tmse = compute_normalized_sequence_losses(output, g_labels, e_labels, lengths, criteria)
        loss_ms_tcn = w_gest * l_gest + w_err * l_err + w_tmse * l_tmse
        # E. CoT observer-alignment loss, as in the authors' released code.
        logits = output['cot_logits']
        B_T, num_obs, _ = logits.shape

        target = torch.arange(num_obs).unsqueeze(0).expand(B_T, -1).to(device)
        loss_cot_raw = F.cross_entropy(logits.view(-1, num_obs), target.reshape(-1), reduction='none')
        loss_cot = loss_cot_raw.mean()

        loss_global_penalty = torch.abs(output['global_energy'] - 0.10)
        # F. Aggregate losses using the authors' released weighting scheme.
        aux_loss = 0.1 * (loss_ms_tcn + w_cot * loss_cot)
        global_energy_loss = w_global_energy * loss_global_penalty
        batch_loss = loss_skill + aux_loss + global_energy_loss

        # Accumulate per-video mean losses across micro-batches. Weighting by
        # sample count also handles a smaller final batch correctly.
        group_start = (batch_idx // accumulation_steps) * accumulation_steps
        group_sample_count = min(
            accumulation_steps * args.bs,
            len(dataloader.dataset) - group_start * args.bs,
        )
        scaled_loss = batch_loss * (len(s_label) / group_sample_count)
        scaled_loss.backward()
        is_group_end = ((batch_idx + 1) % accumulation_steps == 0 or
                        batch_idx + 1 == num_batches)
        if is_group_end:
            # Clip once after accumulating the effective batch gradients.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        monitor['total'] += batch_loss.item()
        monitor['skill'] += loss_skill.item()
        monitor['ms_tcn'] += (w_gest * l_gest + w_err * l_err).item()
        monitor['cot'] += (w_cot * loss_cot).item()
        monitor['g16'] += global_energy_loss.item()
        monitor['mask_rate'] += current_rate

        total_loss += batch_loss.item()

    # Compute averages.
    num_batches = len(dataloader)
    for key in monitor:
        monitor[key] /= num_batches

    # Print loss contribution report.
    skill_percent = (monitor['skill'] / monitor['total']) * 100
    print(f"Epoch {epoch:03d} | Loss: {monitor['total']:.4f} [Skill: {skill_percent:.1f}%] | "
          f"Mask: {monitor['mask_rate']:.2f}")

    return monitor['total'], tau, monitor['mask_rate']


def validate(model, dataloader, device, task_name, epoch):
    model.eval()
    all_skill_preds, all_skill_gts = [], []
    all_err_preds, all_err_gts = [], []
    all_gest_preds, all_gest_gts = [], []

    if not hasattr(validate, "best_mae"): validate.best_mae = float('inf')
    viz_cache = []

    with torch.no_grad():
        for data in dataloader:
            names, lengths, dv3_feat, e_labels, g_labels, s_labels = data
            output = model(
                dv3_feat.to(device), g_labels.to(device), lengths.to(device),
                training_mode=False
            )

            pred_scores_norm = output['score'].cpu().numpy()
            for i in range(len(pred_scores_norm)):
                all_skill_preds.append(denormalize_score(pred_scores_norm[i], task_name))
                all_skill_gts.append(s_labels[i].item())

            err_probs_all = F.softmax(output['errors'][-1], dim=1)[:, 1, :]

            for b in range(len(lengths)):
                v_len = lengths[b].item()
                item_data = {
                    'name': names[b],
                    'v_gate': output['v_gate'][b, :v_len].cpu().numpy(),
                    'err_probs': err_probs_all[b, :v_len].cpu().numpy(),
                    'cot_gates': output['cot_gates'][b, :v_len].cpu().numpy(),  # [T, 16, 64]
                    'raw_feat': output['raw_feat'][b, :v_len].cpu().numpy()  # [T, 16, 64]
                }
                if "soft_weights" in output:
                    item_data['soft_weights'] = output['soft_weights'][b, 0, :v_len].cpu().numpy()
                viz_cache.append(item_data)

                # Collect classification metrics.
                all_err_preds.extend(torch.argmax(output['errors'][-1][b, :, :v_len], dim=0).cpu().numpy())
                all_err_gts.extend(e_labels[b, :v_len].numpy().astype(int))
                all_gest_preds.extend(torch.argmax(output['gestures'][-1][b, :, :v_len], dim=0).cpu().numpy())
                all_gest_gts.extend(g_labels[b, :v_len].numpy().astype(int))

    scc, _ = spearmanr(all_skill_gts, all_skill_preds)
    mae = mean_absolute_error(all_skill_gts, all_skill_preds)

    err_acc = accuracy_score(all_err_gts, all_err_preds)
    err_f1 = f1_score(all_err_gts, all_err_preds, average='macro')
    gest_acc = accuracy_score(all_gest_gts, all_gest_preds)
    gest_f1 = f1_score(all_gest_gts, all_gest_preds, average='macro')

    is_best = mae < validate.best_mae
    if is_best: validate.best_mae = mae

    return scc, mae, err_acc, err_f1, gest_acc, gest_f1


# 4. Main training loop
def train_and_validate(args, data_split_path, task_name, fold_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_random_seed(args.seed)

    train_loader = DataLoader(CustomVideoDataset(data_split_path, train=True), batch_size=args.bs, shuffle=True,
                              num_workers=4, worker_init_fn=worker_init_fn, collate_fn=collate_fn)
    test_loader = DataLoader(CustomVideoDataset(data_split_path, train=False), batch_size=args.bs, shuffle=False,
                             num_workers=4, collate_fn=collate_fn)

    model = GESNet(
        clip_feat_path=args.clip_path,
        num_actions=args.num_gest,
        num_stages=args.stages,
        num_layers=args.layers,
        use_soft_error=args.soft_pooling,
        use_tdf=True
    ).to(device)

    # Keep learnable_delta and g16_prompt in separate LR groups.
    optimizer = optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'learnable_delta' not in n and 'g_global_prompt' not in n],
         'lr': args.lr},
        {'params': model.learnable_delta, 'lr': args.lr},
        {'params': model.g_global_prompt, 'lr': args.lr}
    ], weight_decay=1e-4)

    scheduler = CosineLRScheduler(optimizer, t_initial=args.epo, lr_min=5e-6, warmup_t=5, warmup_lr_init=1e-7)
    criteria = {'mse': nn.MSELoss(), 'l1': nn.L1Loss(), 'ce': nn.CrossEntropyLoss(ignore_index=-100)}

    all_records = []
    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    history_path = os.path.join(
        args.results_dir, f'{task_name}_{args.setting}_{fold_name}_epochs.csv'
    )
    checkpoint_path = os.path.join(
        args.checkpoint_dir, f'{task_name}_{args.setting}_{fold_name}_best.pt'
    )
    best_selection_key = None
    for epoch in range(args.epo):
        # Pass epoch to compute tau.
        avg_loss, current_tau, mask_rate = train_one_epoch(model, train_loader, optimizer, criteria, device, task_name, epoch, args)
        scc, mae, e_acc, e_f1, g_acc, g_f1 = validate(model, test_loader, device, task_name, epoch=epoch)
        scheduler.step(epoch)
        all_records.append({
            'epoch': epoch + 1,
            'scc': float(scc),
            'mae': float(mae),
            'error_accuracy': float(e_acc),
            'error_f1': float(e_f1),
            'gesture_accuracy': float(g_acc),
            'gesture_f1': float(g_f1),
            'loss': float(avg_loss),
            'tau': float(current_tau),
            'mask_rate': float(mask_rate),
        })
        selection_key = (float(scc), -float(mae))
        if best_selection_key is None or selection_key > best_selection_key:
            best_selection_key = selection_key
            checkpoint = {
                'model_state_dict': {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                },
                'epoch': epoch + 1,
                'metrics': all_records[-1],
                'task_name': task_name,
                'setting': args.setting,
                'fold': fold_name,
                'model_config': {
                    'num_actions': args.num_gest,
                    'num_stages': args.stages,
                    'num_layers': args.layers,
                    'use_soft_error': args.soft_pooling,
                    'use_tdf': True,
                    'clip_feat_path': os.path.abspath(args.clip_path),
                },
                'training_config': {
                    'seed': args.seed,
                    'batch_size': args.bs,
                    'learning_rate': args.lr,
                    'epochs': args.epo,
                    'lambda_tmse': args.lambda_,
                    'gradient_accumulation_steps': args.grad_accum_steps,
                    'loss_profile': 'authors_upstream',
                    'loss_weights': {
                        'mse': 5.0,
                        'mae': 20.0,
                        'gesture': max(0.2, 0.6 - ((epoch) / 200)),
                        'error': 0.5,
                        'temporal_smoothing': args.lambda_ * 0.5,
                        'observer_classification': 0.5,
                        'global_energy_penalty': 1.0,
                        'auxiliary_multiplier': 0.1,
                    },
                },
            }
            temporary_checkpoint = checkpoint_path + '.tmp'
            torch.save(checkpoint, temporary_checkpoint)
            os.replace(temporary_checkpoint, checkpoint_path)
        # Persist progress every epoch so an interrupted session still leaves
        # a usable history for completed epochs.
        pd.DataFrame(all_records).to_csv(history_path, index=False)
        print(
            f"Epoch [{epoch + 1}/{args.epo}] Loss: {avg_loss:.4f} | Tau: {current_tau:.2f} | SCC: {scc:.4f} MAE: {mae:.4f}")
        print(f"      [Aux] Err Acc: {e_acc:.3f} | Gest Acc: {g_acc:.3f}\n")

    # The released implementation evaluates the held-out fold each epoch.
    # Select the epoch with highest SCC (MAE breaks ties) and save every
    # epoch so the selection can be audited later.
    best_record = max(all_records, key=lambda r: (r['scc'], -r['mae']))
    fold_record = {'fold': fold_name, **best_record, 'checkpoint': checkpoint_path}
    print(f"Selected {fold_name}: SCC={best_record['scc']:.5f}, "
          f"MAE={best_record['mae']:.5f} at epoch {best_record['epoch']}")
    print(f"Best checkpoint saved to {checkpoint_path}")
    return fold_record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-setting', default='LOUO', type=str, help='LOUO/LOSO3')
    parser.add_argument('-task_name', default='All_SU', type=str, help='NP/SU/All_NP/All_SU')
    parser.add_argument('-epo', default=200, type=int)
    parser.add_argument('-bs', default=8, type=int)
    parser.add_argument('--grad-accum-steps', default=1, type=int,
                        help='Micro-batches per optimizer step; effective batch is approximately bs * this value')
    parser.add_argument('-lr', default=None, type=float,
                        help='Defaults to 6e-4 for JIGSAWS and 1e-3 for RARP')
    parser.add_argument('-stages', default=4, type=int)
    parser.add_argument('-layers', default=10, type=int)
    parser.add_argument('-seed', default=3407, type=int)
    parser.add_argument('-num_gest', default=None, type=int, help='8 for RARP, 15 for JIGSAWS')
    parser.add_argument('-lambda_', default=0.15, type=float)  # TMSE weight.
    pool_group = parser.add_mutually_exclusive_group()
    pool_group.add_argument('--soft_pooling', dest='soft_pooling', action='store_true')
    pool_group.add_argument('--no_soft_pooling', dest='soft_pooling', action='store_false')
    parser.set_defaults(soft_pooling=True)
    parser.add_argument('-clip_path', default=None, help='Task-specific CLIP gesture embeddings (.npy)')
    parser.add_argument('--data-root', default='data', help='Directory containing JIGSAWS/ and/or RARP/')
    parser.add_argument('--results-dir', default='results')
    parser.add_argument('--checkpoint-dir', default=None,
                        help='Where best-per-fold model checkpoints are saved (default: results/checkpoints)')
    parser.add_argument('--fold', default=None,
                        help='Run a single fold (e.g. 1out or F1) instead of the whole protocol')
    args = parser.parse_args()
    if args.bs < 1 or args.grad_accum_steps < 1:
        raise ValueError('Batch size and gradient accumulation steps must be positive')
    if args.checkpoint_dir is None:
        args.checkpoint_dir = os.path.join(args.results_dir, 'checkpoints')

    if args.num_gest is None:
        args.num_gest = 8 if args.task_name == 'RARP' else 15
    if args.lr is None:
        args.lr = 1e-3 if args.task_name == 'RARP' else 6e-4
    if args.clip_path is None:
        if args.task_name == 'RARP':
            args.clip_path = os.path.join('utils', 'rarp_gesture_clip_feat.npy')
        else:
            args.clip_path = os.path.join(args.data_root, 'JIGSAWS', 'clip_gestures.npy')
    if not os.path.isfile(args.clip_path):
        raise FileNotFoundError(f'CLIP prompt embedding file not found: {args.clip_path}')

    print(f'Setting: {args.setting}')
    print(f'Task Name: {args.task_name}')
    print(f'Epoch: {args.epo}')
    print(f'Learning Rate: {args.lr}')
    print(f'Seed: {args.seed}')
    print(f'Soft Pooling: {args.soft_pooling}')

    set_random_seed(args.seed)

    # Cross-validation setup.
    setting = args.setting
    task_name = args.task_name

    if setting == 'LOSO3':
        outs = ['1out', '2out', '3out', '4out', '5out']
        dataset_name = 'JIGSAWS'
    elif setting == 'LOUO' and task_name == 'All_NP':
        outs = ['1out', '2out', '3out', '4out', '5out', '6out', '7out']
        dataset_name = 'JIGSAWS'
    elif setting == 'LOUO' and task_name == 'All_SU':
        outs = ['1out', '2out', '3out', '4out', '5out', '6out', '7out', '8out']
        dataset_name = 'JIGSAWS'
    elif setting == '4fold' and task_name == 'RARP':
        outs = ['F1', 'F2', 'F3', 'F4']
        dataset_name = 'RARP'
    else:
        raise ValueError(f"Invalid setting '{setting}' or task_name '{task_name}'")

    if args.fold is not None:
        if args.fold not in outs:
            raise ValueError(f"Fold '{args.fold}' is not valid for {setting}/{task_name}; choose from {outs}")
        outs = [args.fold]

    fold_results = []
    for out in outs:
        root_data_path = os.path.join(args.data_root, dataset_name)
        if dataset_name == 'JIGSAWS':
            task_group = 'NP' if task_name in ('NP', 'All_NP') else 'SU'
            root_data_path = os.path.join(root_data_path, task_group)
        data_split_path = os.path.join(root_data_path, setting, out)
        print(f"\n>>> Starting cross-validation fold: {out}")

        fold_results.append(train_and_validate(args, data_split_path, task_name, out))

    results_frame = pd.DataFrame(fold_results)
    os.makedirs(args.results_dir, exist_ok=True)
    result_path = os.path.join(args.results_dir, f'{task_name}_{setting}_folds.csv')
    results_frame.to_csv(result_path, index=False)
    print(f'\nFold metrics saved to {result_path}')
    print('Cross-validation mean ± sample SD:')
    for metric in ['scc', 'mae', 'error_accuracy', 'error_f1', 'gesture_accuracy', 'gesture_f1']:
        print(f"  {metric}: {results_frame[metric].mean():.5f} ± "
              f"{results_frame[metric].std(ddof=1):.5f}")

if __name__ == "__main__":
    main()
