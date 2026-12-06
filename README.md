# GES-Net reproduction

Code for reproducing the GES-Net surgical skill-assessment experiments. The project uses frame-level visual features together with gesture and binary error annotations, and predicts one GRS score per procedure.

## Datasets

The paper uses Needle-Passing (28 trials) and Suturing (39 trials) from JIGSAWS, plus RARP-skill (33 trials). Knot-Tying is not used by the paper. JIGSAWS contains two AVI views per trial; this workflow defaults to `capture1`. The official JIGSAWS terms restrict the data to academic research, so the videos and annotations are not tracked by Git. Download them from the [official JIGSAWS release](https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/).

The public [consensus error-label repository](https://github.com/UVA-DSA/ExecProc_Error_Analysis) provides additional binary labels for Needle-Passing and Suturing. Clone it separately and keep it outside this Git repo. The standard JIGSAWS task ZIPs do not include those error labels.

The repository ignores local archives, raw videos, generated pickle files, and feature data. Do not commit or push those files. The `Experimental_setup` archive is useful as a reference, but its segment-level manifests omit NP trial `Needle_Passing_H002`; the preparation script makes full-video folds from the task metadata and includes H002.

## Environment

Use a Linux server with an NVIDIA CUDA GPU and install the PyTorch build that matches its CUDA driver. The paper reports an RTX 6000 GPU. DINOv3 ViT-B/16 weights require separate access through Meta's official release. Use the required software versions on the server and record them with the result files.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

Install PyTorch with CUDA support using the command appropriate for your server. Clone Meta's [DINOv3 implementation](https://github.com/facebookresearch/dinov3) and obtain the ViT-B/16 checkpoint through its official model-access process.

## Prepare the data

Assume the four JIGSAWS ZIPs are in `JIGSAWS/`, the RARP archive is `RARP-skill.zip`, and the UVA error-label repository has been cloned to `external/ExecProc_Error_Analysis`.

```bash
python scripts/extract_jigsaws.py \
  --archives-dir JIGSAWS \
  --output-root data/raw/JIGSAWS

python scripts/prepare_jigsaws.py \
  --raw-root data/raw/JIGSAWS \
  --error-root external/ExecProc_Error_Analysis/Error_Labels \
  --output-root data/JIGSAWS \
  --dinov3-repo /path/to/dinov3 \
  --dinov3-weights /path/to/dinov3_vitb16_checkpoint.pth \
  --device cuda

python scripts/encode_clip_prompts.py \
  --output data/JIGSAWS/clip_gestures.npy \
  --device cuda

python scripts/prepare_rarp.py \
  --archive RARP-skill.zip \
  --output-root data/RARP
```

The JIGSAWS preprocessor uses the official 15-class gesture vocabulary, maps `G1`–`G15` to model labels 0–14, reads the GRS field from each task's metadata, samples video at 5 Hz, and writes per-video pickles. It creates the paper's five supertrial-out folds and subject-out folds under `data/JIGSAWS/{NP,SU}/...`. RARP's provided features are already cached in its pickle files.

To rebuild JIGSAWS fold CSVs from existing processed pickles without decoding videos or recomputing DINOv3 features, run:

```bash
python scripts/rebuild_jigsaws_splits.py \
  --pkl-dir data/JIGSAWS/pkl_files \
  --output-root data/JIGSAWS
```

## Train all full-model folds

After preprocessing, one command launches every implemented full-model protocol in sequence:

```bash
bash scripts/run_reproduction.sh
```

### Retrain with the authors' upstream loss implementation

The default training code uses the loss weights and global-energy penalty from the authors' released GitHub implementation. To rerun every implemented fold and keep these new outputs separate from earlier runs, use:

```bash
bash scripts/retrain_upstream.sh
```

This runs 29 fold trainings (NP LOSO/LOUO, SU LOSO/LOUO, and RARP four-fold), 200 epochs each, with batch size 8. Results, epoch histories, and best-per-fold checkpoints are written to `results_upstream/` by default. Override settings as needed, for example `RESULTS_DIR=results_upstream BATCH_SIZE=1 GRAD_ACCUM_STEPS=8 START_FROM=rarp bash scripts/retrain_upstream.sh` to run the RARP stage with gradient accumulation on a lower-memory GPU. You can also override `EPOCHS`, `DATA_ROOT`, `JIGSAWS_CLIP`, and `RARP_CLIP` as described below. The script resumes by stage, not by epoch; a failed stage must be rerun from its beginning.

The upstream loss settings are: skill loss `5 × MSE + 20 × MAE`; gesture loss weight `max(0.2, 0.6 - epoch/200)`; error loss weight `0.5`; temporal-smoothing weight `0.5 × lambda` (default `lambda=0.15`); observer-classification weight `0.5`; and a global-energy penalty `abs(global_energy - 0.10)`. The auxiliary sum is multiplied by `0.1`. Scheduled masking starts at 30%, matching the released code. These implementation settings do not exactly match the compact loss equation and 35% masking rate stated in the paper; this run is intended to reproduce the authors' released code behavior.

Set `EPOCHS`, `DATA_ROOT`, `RESULTS_DIR`, `JIGSAWS_CLIP`, or `RARP_CLIP` in the environment to override defaults. For example, `EPOCHS=2 bash scripts/run_reproduction.sh` runs a short pipeline check; use the default 200 epochs for the paper configuration. Each command can also be run on its own:

To continue after a completed stage or a stopped run, set `START_FROM` to `np_loso` (default), `np_louo`, `su_loso`, `su_louo`, or `rarp`. For example, `START_FROM=np_louo bash scripts/run_reproduction.sh` skips the already completed NP LOSO experiment. If GPU memory is limited, `START_FROM=rarp BATCH_SIZE=1 GRAD_ACCUM_STEPS=8 bash scripts/run_reproduction.sh` runs RARP with one video per micro-batch and accumulates gradients to an effective batch size of 8.

```bash
python main.py -setting LOSO3 -task_name NP -num_gest 15 \
  -clip_path data/JIGSAWS/clip_gestures.npy --data-root data
python main.py -setting LOUO -task_name All_NP -num_gest 15 \
  -clip_path data/JIGSAWS/clip_gestures.npy --data-root data
python main.py -setting LOSO3 -task_name SU -num_gest 15 \
  -clip_path data/JIGSAWS/clip_gestures.npy --data-root data
python main.py -setting LOUO -task_name All_SU -num_gest 15 \
  -clip_path data/JIGSAWS/clip_gestures.npy --data-root data
python main.py -setting 4fold -task_name RARP -num_gest 8 \
  -clip_path utils/rarp_gesture_clip_feat.npy --data-root data
```

The defaults are 200 epochs, batch size 8, four temporal stages, ten layers per stage, seed 3407, and paper learning rates (JIGSAWS `6e-4`, RARP `1e-3`). The main method enables soft error weighting by default; `--no_soft_pooling` disables it for an ablation. Fold metrics and epoch histories are written as CSV files under `results/`. The selected best-SCC model for every fold (MAE breaks SCC ties) is saved under `results/checkpoints/` as `{task}_{setting}_{fold}_best.pt`. Each checkpoint contains the model state, selected epoch, metrics, and model/training configuration.

Example for loading a saved fold checkpoint:

```python
import torch
from models import GESNet

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load(
    'results/checkpoints/NP_LOSO3_1out_best.pt',
    map_location='cpu',
    weights_only=True,
)
config = checkpoint['model_config']
model = GESNet(
    clip_feat_path=config['clip_feat_path'],
    num_actions=config['num_actions'],
    num_stages=config['num_stages'],
    num_layers=config['num_layers'],
    use_soft_error=config['use_soft_error'],
    use_tdf=config['use_tdf'],
).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print('Selected epoch:', checkpoint['epoch'])
print('Fold metrics:', checkpoint['metrics'])
```

## Important reproducibility notes

This is a runnable reproduction scaffold, not a guarantee of bit-for-bit replication of the paper's scores. The released source and paper differ in several details, and the paper does not publish every preprocessing choice:

- The paper says DINOv3 ViT-B/16 pretrained on “LVD-142M”; Meta's DINOv3 release identifies its web checkpoint as LVD-1689M. Confirm the exact author checkpoint before claiming an exact reproduction.
- The paper does not specify which JIGSAWS video view to use; this workflow uses `capture1` consistently. Different camera views will change the input features and results.
- The paper specifies the CLIP prompt template but not the complete prompt strings. `configs/jigsaws_gesture_prompts.json` uses the standard JIGSAWS gesture names with that template.
- The official RARP pickles have `[T, 3, 768]` features; the released collator selects feature slot 1. The paper describes CLS features, so verify this representation with the authors before comparing exact RARP scores.
- The published paper's CoT alignment description and the released implementation's per-frame observer classification target do not fully specify the same training target. The code preserves the released target pending author clarification.
- The published paper reports ablations and baseline comparisons that are not all implemented in the released repository. This workflow runs the full GES-Net folds; it does not reproduce every external baseline or every ablation row.
- The training code evaluates the held-out fold each epoch, as the released code does. It saves the highest-SCC epoch per fold and reports the mean and sample standard deviation. This uses each held-out fold for epoch selection, so interpret these values according to the paper's protocol and do not treat them as an untouched test estimate.

The raw JIGSAWS and RARP files are excluded from Git. The JIGSAWS release is academic-research-only; distribute code and data-preparation scripts, and let each experimenter obtain the data from its source.
