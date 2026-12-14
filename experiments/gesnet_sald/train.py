"""Train GES-Net baselines and SALD variants on the official fold files.

This is an experiment driver for the public HRL-Mike/GES-Net repository.  It
imports that repository's GESNet, CustomVideoDataset, collate_fn, and scheduled
gesture-guidance helper rather than maintaining a fork of its model code.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    recall_score,
)
from torch import nn, optim
from torch.utils.data import DataLoader
from timm.scheduler import CosineLRScheduler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gesnet-root", type=Path,
                        default=Path(__file__).resolve().parents[2],
                        help="GES-Net checkout (defaults to this repository)")
    parser.add_argument("--clip-path", type=Path, required=True,
                        help="GES-Net CLIP prompt features (.npy)")
    parser.add_argument("--fold", action="append", required=True, metavar="NAME=DIR",
                        help="Official fold directory containing train.csv/test.csv; repeat per fold")
    parser.add_argument("--task-name", choices=["SU", "NP", "All_SU", "All_NP", "RARP"], required=True)
    parser.add_argument("--variants", nargs="+", default=["gesnet", "masked", "sald"],
                        choices=["gesnet", "masked", "sald"],
                        help="Run original objective, feature-mask control, and/or SALD")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=None,
                        help="Default: 6e-4 for JIGSAWS, 1e-3 for RARP (paper settings)")
    parser.add_argument("--stages", type=int, default=4)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--num-gestures", type=int, default=None,
                        help="Defaults to 8 for RARP and 15 for JIGSAWS")
    parser.add_argument("--tmse-lambda", type=float, default=0.15)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    pool_group = parser.add_mutually_exclusive_group()
    pool_group.add_argument("--soft-pooling", dest="soft_pooling", action="store_true")
    pool_group.add_argument("--no-soft-pooling", dest="soft_pooling", action="store_false")
    parser.set_defaults(soft_pooling=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--mask-prob", type=float, default=0.05,
                        help="Per-feature zero-mask probability for hard path")
    parser.add_argument("--sald-coef", type=float, default=0.1,
                        help="Coefficient on the SALD-weighted skill loss")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Temperature in sigmoid(advantage / temperature)")
    parser.add_argument("--detach-weights", action="store_true",
                        help="Detach normalized AGD weights; default allows gradients through weights")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/gesnet_sald"))
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def score_bounds(task: str) -> tuple[float, float]:
    return {
        "SU": (8.0, 30.0),
        "NP": (7.0, 24.0),
        "All_SU": (7.0, 30.0),
        "All_NP": (7.0, 30.0),
        "RARP": (18.0, 28.0),
    }[task]


def normalize_scores(scores: torch.Tensor, task: str, eps: float = 0.01) -> torch.Tensor:
    low, high = score_bounds(task)
    scaled = (scores - low) / (high - low)
    return scaled * (1.0 - 2.0 * eps) + eps


def denormalize_score(score: float, task: str, eps: float = 0.01) -> float:
    low, high = score_bounds(task)
    return ((float(score) - eps) / (1.0 - 2.0 * eps)) * (high - low) + low


def per_video_skill_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Match upstream skill objective (5*MSE + 20*MAE), retaining [batch]."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    return 5.0 * (pred - target).square() + 20.0 * (pred - target).abs()


def normalized_sequence_losses(
    output: dict[str, Any], gesture_labels: torch.Tensor,
    error_labels: torch.Tensor, lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Length-normalized GES-Net gesture, error, and temporal losses."""
    stages = len(output["gestures"])
    batch, _, max_t = output["gestures"][0].shape
    valid = torch.arange(max_t, device=gesture_labels.device)[None, :] < lengths[:, None]
    valid = valid.float()
    valid_tmse = valid[:, 1:]
    gest_total = output["score"].new_zeros(batch)
    err_total = output["score"].new_zeros(batch)
    tmse_total = output["score"].new_zeros(batch)
    for gest_logits, err_logits in zip(output["gestures"], output["errors"]):
        gest_ce = F.cross_entropy(gest_logits, gesture_labels, reduction="none")
        err_ce = F.cross_entropy(err_logits, error_labels, reduction="none")
        gest_total += (gest_ce * valid).sum(1) / lengths.float().clamp_min(1)
        err_total += (err_ce * valid).sum(1) / lengths.float().clamp_min(1)
        log_probs = F.log_softmax(err_logits, dim=1)
        changes = (log_probs[:, :, 1:] - log_probs[:, :, :-1]).square()
        tmse_total += (changes[:, 1, :] * valid_tmse).sum(1) / (lengths.float() - 1).clamp_min(1)
    return (gest_total.mean() / stages, err_total.mean() / stages,
            tmse_total.mean() / stages)


def original_objective(
    output: dict[str, Any], scores_norm: torch.Tensor,
    gesture_labels: torch.Tensor, error_labels: torch.Tensor,
    lengths: torch.Tensor, epoch: int, tmse_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the public GES-Net training objective and return per-video skill loss."""
    skill_each = per_video_skill_loss(output["score"], scores_norm)
    loss_skill = skill_each.mean()
    l_gest, l_err, l_tmse = normalized_sequence_losses(
        output, gesture_labels, error_labels, lengths
    )
    w_gest = max(0.2, 0.6 - (epoch / 200.0))
    loss_ms_tcn = w_gest * l_gest + 0.5 * l_err + (tmse_lambda * 0.5) * l_tmse

    logits = output["cot_logits"]
    n_obs = logits.shape[1]
    target = torch.arange(n_obs, device=logits.device)[None, :].expand(logits.shape[0], -1)
    loss_cot = F.cross_entropy(logits.reshape(-1, n_obs), target.reshape(-1))
    loss_global = torch.abs(output["global_energy"] - 0.10)
    total = loss_skill + 0.1 * (loss_ms_tcn + 0.5 * loss_cot) + loss_global
    return total, skill_each


def apply_feature_mask(features: torch.Tensor, probability: float) -> torch.Tensor:
    """Mask feature elements without dropping/warping timestamps or labels."""
    if probability <= 0:
        return features
    keep = torch.rand_like(features).ge(probability).to(features.dtype)
    return features * keep / (1.0 - probability)


def normalized_agd_weights(
    hard_loss: torch.Tensor, easy_loss: torch.Tensor,
    temperature: float, detach_weights: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SALD/AGD batch-normalized weights, with an optional stop-gradient ablation."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    advantage = hard_loss - easy_loss.detach()
    unnormalized = torch.sigmoid(advantage / temperature)
    weights = unnormalized * (len(advantage) / unnormalized.sum().clamp_min(1e-12))
    if detach_weights:
        weights = weights.detach()
    return weights, advantage.detach()


def _same_rng_forward(model, features, guidance, lengths, tau):
    """No-grad easy reference pass; preserve dropout draws for the gradient pass."""
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if features.is_cuda else None
    with torch.no_grad():
        easy = model(features, guidance, lengths, tau=tau, training_mode=True)
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state_all(cuda_rng)
    return easy


def train_epoch(model, loader, optimizer, device, task, epoch, args, mask_fn):
    model.train()
    tau = max(0.1, 1.0 - 0.9 * (epoch / 60.0))
    totals: dict[str, list[float]] = {k: [] for k in ["loss", "base", "sald", "advantage"]}
    accumulation_steps = args.grad_accum_steps
    num_batches = len(loader)
    optimizer.zero_grad(set_to_none=True)
    for batch_idx, batch in enumerate(loader):
        _, lengths, features, error_labels, gesture_labels, raw_scores = batch
        features = features.to(device)
        lengths = lengths.to(device).long()
        error_labels = error_labels.to(device).long()
        gesture_labels = gesture_labels.to(device).long()
        scores_norm = normalize_scores(raw_scores.to(device).float(), task)

        # Keep GES-Net's inverse scheduled gesture guidance identical for both paths.
        guidance, _ = mask_fn(gesture_labels, lengths, epoch, start_pct=0.30)
        hard_features = (apply_feature_mask(features, args.mask_prob)
                         if args.variant in {"masked", "sald"} else features)
        easy_skill = None
        if args.variant == "sald":
            easy_output = _same_rng_forward(model, features, guidance, lengths, tau)
            easy_skill = per_video_skill_loss(easy_output["score"], scores_norm)

        # Original GES-Net objective remains active on the differentiable hard path.
        hard_output = model(hard_features, guidance, lengths, tau=tau, training_mode=True)
        base_loss, hard_skill = original_objective(
            hard_output, scores_norm, gesture_labels, error_labels,
            lengths, epoch, args.tmse_lambda,
        )
        sald_loss = base_loss.new_zeros(())
        advantage_mean = 0.0
        if easy_skill is not None:
            weights, advantages = normalized_agd_weights(
                hard_skill, easy_skill, args.temperature, args.detach_weights
            )
            sald_loss = args.sald_coef * (weights * hard_skill).mean()
            advantage_mean = float(advantages.mean().item())
        total_loss = base_loss + sald_loss
        # Match upstream gradient accumulation, scaling each micro-batch by
        # its share of the effective batch (including a smaller final group).
        group_start = (batch_idx // accumulation_steps) * accumulation_steps
        group_sample_count = min(
            accumulation_steps * args.batch_size,
            len(loader.dataset) - group_start * args.batch_size,
        )
        (total_loss * (len(raw_scores) / group_sample_count)).backward()
        group_end = ((batch_idx + 1) % accumulation_steps == 0 or
                     batch_idx + 1 == num_batches)
        if group_end:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        totals["loss"].append(float(total_loss.detach().item()))
        totals["base"].append(float(base_loss.detach().item()))
        totals["sald"].append(float(sald_loss.detach().item()))
        totals["advantage"].append(advantage_mean)
    return {k: float(np.mean(v)) if v else 0.0 for k, v in totals.items()}, tau


@torch.no_grad()
def evaluate(model, loader, device, task):
    model.eval()
    scores_true: list[float] = []
    scores_pred: list[float] = []
    err_true: list[int] = []
    err_pred: list[int] = []
    err_prob: list[float] = []
    gest_true: list[int] = []
    gest_pred: list[int] = []
    for _, lengths, features, error_labels, gesture_labels, raw_scores in loader:
        features = features.to(device)
        lengths_device = lengths.to(device).long()
        # Match the upstream evaluate() call, including its default training_mode=True.
        output = model(features, gesture_labels.to(device).long(), lengths_device,
                       training_mode=False)
        for p, y in zip(output["score"].cpu().tolist(), raw_scores.tolist()):
            scores_pred.append(denormalize_score(p, task))
            scores_true.append(float(y))
        probs = F.softmax(output["errors"][-1], dim=1)[:, 1, :]
        err_classes = output["errors"][-1].argmax(dim=1)
        gest_classes = output["gestures"][-1].argmax(dim=1)
        for i, length in enumerate(lengths.tolist()):
            err_true.extend(error_labels[i, :length].long().tolist())
            err_pred.extend(err_classes[i, :length].cpu().tolist())
            err_prob.extend(probs[i, :length].cpu().tolist())
            gest_true.extend(gesture_labels[i, :length].long().tolist())
            gest_pred.extend(gest_classes[i, :length].cpu().tolist())

    scc_value = spearmanr(scores_true, scores_pred).statistic if len(set(scores_true)) > 1 else float("nan")
    if not math.isfinite(float(scc_value)):
        scc_value = None
    # Binary positive-error measures; macro F1 is included for parity with upstream.
    try:
        auprc = float(average_precision_score(err_true, err_prob))
    except ValueError:
        auprc = None
    if auprc is not None and not math.isfinite(auprc):
        auprc = None
    return {
        "scc": float(scc_value) if scc_value is not None else None,
        "mae": float(mean_absolute_error(scores_true, scores_pred)),
        "gesture_macro_f1": float(f1_score(gest_true, gest_pred, average="macro", zero_division=0)),
        "error_macro_f1": float(f1_score(err_true, err_pred, average="macro", zero_division=0)),
        "error_recall": float(recall_score(err_true, err_pred, pos_label=1, zero_division=0)),
        "error_auprc": auprc,
    }


def parse_fold(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError("fold must be NAME=DIR")
    name, path = raw.split("=", 1)
    return name, Path(path)


def display_number(value: Any) -> str:
    return f"{float(value):.4f}" if value is not None and math.isfinite(float(value)) else "N/A"


def run_fold(args, fold_name, fold_dir, variant, model_class, dataset_class, collate_fn, mask_fn):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)
    train_data = dataset_class(str(fold_dir), train=True)
    test_data = dataset_class(str(fold_dir), train=False)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_fn,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_fn,
    )
    model = model_class(
        clip_feat_path=str(args.clip_path), num_actions=args.num_gestures,
        num_stages=args.stages, num_layers=args.layers,
        use_soft_error=args.soft_pooling, use_tdf=True,
    ).to(device)
    optimizer = optim.Adam([
        {"params": [p for n, p in model.named_parameters()
                    if "learnable_delta" not in n and "g_global_prompt" not in n], "lr": args.lr},
        {"params": model.learnable_delta, "lr": args.lr},
        {"params": model.g_global_prompt, "lr": args.lr},
    ], weight_decay=1e-4)
    scheduler = CosineLRScheduler(
        optimizer, t_initial=args.epochs, lr_min=5e-6,
        warmup_t=5, warmup_lr_init=1e-7,
    )

    run_dir = args.output_dir / variant / fold_name / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best: dict[str, Any] | None = None
    history = []
    for epoch in range(args.epochs):
        train_metrics, tau = train_epoch(model, train_loader, optimizer, device, args.task_name,
                                         epoch, args, mask_fn)
        metrics = evaluate(model, test_loader, device, args.task_name)
        scheduler.step(epoch)
        record = {"epoch": epoch + 1, "tau": tau, **train_metrics, **metrics}
        history.append(record)
        print(f"[{variant} {fold_name} seed={args.seed}] epoch {epoch+1:03d}/{args.epochs} "
              f"loss={train_metrics['loss']:.4f} SCC={display_number(metrics['scc'])} "
              f"MAE={display_number(metrics['mae'])} G-F1={display_number(metrics['gesture_macro_f1'])} "
              f"E-F1={display_number(metrics['error_macro_f1'])} "
              f"E-AP={display_number(metrics['error_auprc'])}")
        # Match the upstream public script's checkpoint selection criterion.
        if best is None or (metrics["scc"] is not None and
                            (best["scc"] is None or
                             (metrics["scc"], -metrics["mae"]) >
                             (best["scc"], -best["mae"]))):
            best = record
            torch.save({"model": model.state_dict(), "epoch": epoch + 1,
                        "variant": variant, "fold": fold_name, "seed": args.seed},
                       run_dir / "best.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
    if best is None:
        raise RuntimeError(f"No finite validation result for {variant}/{fold_name}")
    return {"variant": variant, "fold": fold_name, "seed": args.seed, **best}


def main():
    args = parse_args()
    if not 0.0 <= args.mask_prob < 1.0:
        raise ValueError("--mask-prob must be in [0, 1)")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive")
    if args.grad_accum_steps < 1 or args.batch_size < 1:
        raise ValueError("--grad-accum-steps and --batch-size must be positive")
    if args.num_gestures is None:
        args.num_gestures = 8 if args.task_name == "RARP" else 15
    if args.lr is None:
        args.lr = 1e-3 if args.task_name == "RARP" else 6e-4
    gesnet_root = args.gesnet_root.resolve()
    if not (gesnet_root / "models.py").exists():
        raise FileNotFoundError(f"No models.py found in --gesnet-root {gesnet_root}")
    sys.path.insert(0, str(gesnet_root))
    from models import GESNet
    from dataloader import CustomVideoDataset, collate_fn
    from utils import get_element_wise_mask_inverse

    parsed_folds = [parse_fold(x) for x in args.fold]
    all_results = []
    for variant in args.variants:
        args.variant = variant
        for fold_name, fold_dir in parsed_folds:
            all_results.append(run_fold(
                args, fold_name, fold_dir, variant, GESNet,
                CustomVideoDataset, collate_fn, get_element_wise_mask_inverse,
            ))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "comparison.json"
    json_path.write_text(json.dumps(all_results, indent=2, allow_nan=False))
    csv_path = args.output_dir / "comparison.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0]))
        writer.writeheader()
        writer.writerows(all_results)

    print("\nFold-level results (best SCC epoch, same folds/seed for each variant):")
    for row in all_results:
        print(f"{row['variant']:>8} {row['fold']:>8} SCC={display_number(row['scc'])} "
              f"MAE={display_number(row['mae'])} gesture-F1={display_number(row['gesture_macro_f1'])} "
              f"error-F1={display_number(row['error_macro_f1'])} "
              f"error-recall={display_number(row['error_recall'])} "
              f"error-AUPRC={display_number(row['error_auprc'])}")
    summary = []
    for variant in args.variants:
        rows = [row for row in all_results if row["variant"] == variant]
        item: dict[str, Any] = {"variant": variant, "folds": len(rows), "seed": args.seed}
        for metric in ["scc", "mae", "gesture_macro_f1", "error_macro_f1", "error_recall", "error_auprc"]:
            values = [float(row[metric]) for row in rows if row[metric] is not None]
            item[f"{metric}_mean"] = float(np.mean(values)) if values else None
            item[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)
        summary.append(item)
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False))
    summary_csv = args.output_dir / "summary.csv"
    with summary_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("\nMean ± SD across supplied folds:")
    for item in summary:
        print(f"{item['variant']:>8} SCC={display_number(item['scc_mean'])}±{display_number(item['scc_std'])} "
              f"MAE={display_number(item['mae_mean'])}±{display_number(item['mae_std'])} "
              f"gesture-F1={display_number(item['gesture_macro_f1_mean'])} "
              f"error-F1={display_number(item['error_macro_f1_mean'])} "
              f"error-recall={display_number(item['error_recall_mean'])} "
              f"error-AUPRC={display_number(item['error_auprc_mean'])}")
    print(f"\nWrote {json_path}, {csv_path}, {summary_path}, and {summary_csv}")


if __name__ == "__main__":
    main()
