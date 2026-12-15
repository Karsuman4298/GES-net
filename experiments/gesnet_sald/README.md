# SALD experiments for GES-Net

This directory contains an experimental training driver for the first-stage idea in `GES-Net_SALD_Research_Idea.pdf`: self-referenced advantage weighting of the video-level skill loss. It imports the model, dataset, collation, and scheduled gesture-guidance code from this repository. It does not modify GES-Net inference or add trainable parameters.

## Training objective

The `gesnet` control is the released GES-Net training objective. `masked` applies mild element-wise dropout to extracted video features, then uses the same original objective. `sald` uses the same masked input as its differentiable hard path and also forwards the unmasked features through the same model, under `no_grad`, for an easy reference. Dropout draws inside the easy and hard model passes are synchronized. The proposed weighting is:

```text
A_i = L_hard,i - stop_gradient(L_easy,i)
u_i = sigmoid(A_i / temperature)
w_i = batch_size * u_i / sum(u)
L = L_GESNet(hard) + sald_coefficient * mean(w_i * L_hard,i)
```

The original GES-Net losses remain active on the hard path: skill MSE/MAE, gesture/error supervision, temporal smoothing, observer alignment, and global-energy regularization. Masking acts on extracted DINO features, leaving sequence timing and labels intact. `--detach-weights` is an ablation that stops gradients through the weights; default SALD allows them.

This implements video-level skill weighting only. It is a research hypothesis, not a demonstrated improvement. The temporal AGD extension in the proposal is not implemented here.

## Data prerequisites

Run from the repository root after preparing the same features and official splits used by the GES-Net scripts:

- JIGSAWS feature pickles under `data/JIGSAWS/pkl_files/`, the official split CSVs under `data/JIGSAWS/{NP,SU}/{LOSO3,LOUO}/`, and `data/JIGSAWS/clip_gestures.npy`.
- RARP feature pickles under `data/RARP/pkl_files/`, split CSVs under `data/RARP/4fold/`, and `utils/rarp_gesture_clip_feat.npy`.
- Python dependencies listed in the repository `requirements.txt`.

The feature pickle schema must be the one consumed by `CustomVideoDataset` in `dataloader.py`. Do not commit dataset archives or extracted data to Git.

## Run all variants

The commands below train the baseline, masking control, and SALD on identical folds and seeds. They save a best checkpoint and epoch history for every variant/fold, along with fold-level and aggregate CSV/JSON summaries. The default model settings match this checkout's upstream configuration: 200 epochs, batch size 8, seed 3407, four stages, ten layers, soft pooling, and the task-specific default learning rate.

The JIGSAWS launcher maps `NP`/`SU` to `All_NP`/`All_SU` in LOUO mode, matching the upstream score normalization range (7--30). The task-specific NP/SU ranges apply to LOSO3.

```bash
# JIGSAWS NP, LOSO3 (five held-out folds)
TASK=NP SETTING=LOSO3 bash scripts/run_sald_jigsaws.sh

# JIGSAWS suturing, LOUO (eight held-out folds)
TASK=SU SETTING=LOUO bash scripts/run_sald_jigsaws.sh

# RARP-skill, four folds
bash scripts/run_sald_rarp.sh
```

Set `EPOCHS`, `BATCH_SIZE`, `SEED`, `MASK_PROB`, `SALD_COEF`, `TEMPERATURE`, `OUTPUT_DIR`, or `VARIANTS` in the environment to override defaults. To run a single fold for a smoke-sized exploratory run, use the Python command directly with one `--fold NAME=DIR` argument.

Example single fold:

```bash
python experiments/gesnet_sald/train.py \
  --task-name NP --clip-path data/JIGSAWS/clip_gestures.npy \
  --fold 1out=data/JIGSAWS/NP/LOSO3/1out \
  --variants gesnet masked sald --epochs 200 --batch-size 8 --seed 3407
```

## Outputs and interpretation

By default results go under `results_sald/`. Each run directory contains `best.pt` and `history.json`; the root contains `comparison.csv`, `comparison.json`, `summary.csv`, and `summary.json`. Metrics include skill SCC/MAE, gesture macro-F1, error macro-F1, positive error recall, and error AUPRC. Means and sample standard deviations are calculated across the folds supplied to that run.

Compare the `gesnet` baseline row with the corresponding published protocol before interpreting SALD. The paper's reported skill scores are:

| Dataset/protocol | SCC | MAE |
|---|---:|---:|
| JIGSAWS NP LOSO | 0.91 ± 0.02 | 1.92 ± 0.96 |
| JIGSAWS NP LOUO | 0.90 ± 0.22 | 2.10 ± 1.40 |
| JIGSAWS SU LOSO | 0.91 ± 0.10 | 2.21 ± 0.68 |
| JIGSAWS SU LOUO | 0.79 ± 0.23 | 2.25 ± 1.01 |
| RARP-skill 4-fold | 0.76 ± 0.15 | 1.38 ± 0.11 |

Exact reproduction still depends on matching the paper's data preprocessing, feature weights, split definitions, and software/hardware versions. The upstream code selects the best epoch on the held-out `test.csv` by SCC (MAE breaks ties); this runner preserves that behavior for comparison with the released implementation. For a leakage-free new experiment, create a validation split from training data and reserve test folds for final evaluation.
