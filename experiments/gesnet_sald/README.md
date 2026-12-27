# SALD experiments for GES-Net

This experiment compares the usual GES-Net training objective with two changes to the video features and skill-score loss. All three variants use the same GES-Net model, data folds, and random seed so their results can be compared directly.

## Training variants

- **`gesnet`** trains with the existing GES-Net objective.
- **`masked`** randomly masks individual values in the precomputed DINO features during training, then uses the existing objective. Frames and labels are left in place.
- **`sald`** uses the same masked input for its gradient-bearing pass, and also runs the unmasked input through the model as an easy reference. The reference pass does not update model parameters. Dropout draws are matched between the two passes.

For each video, SALD compares the skill loss from the masked and unmasked passes. A larger masked-pass loss gives that video a larger normalized weight. SALD adds the weighted masked-pass skill loss to the usual GES-Net loss:

```text
A_i = L_hard,i - stop_gradient(L_easy,i)
u_i = sigmoid(A_i / temperature)
w_i = batch_size * u_i / sum(u)
L = L_GESNet(hard) + sald_coefficient * mean(w_i * L_hard,i)
```

The original GES-Net losses stay active: skill-score regression, gesture and error supervision, temporal smoothing, observer alignment, and global-energy regularization. `--detach-weights` is an optional ablation; by default gradients can pass through the weights. The weighting is applied per video, not per frame.

## Data and environment

Run commands from the repository root. The scripts expect prepared feature pickles and fold CSVs in these locations:

- JIGSAWS pickles: `data/JIGSAWS/pkl_files/`
- JIGSAWS splits: `data/JIGSAWS/{NP,SU}/{LOSO3,LOUO}/`
- JIGSAWS CLIP prompt features: `data/JIGSAWS/clip_gestures.npy`
- RARP pickles: `data/RARP/pkl_files/`
- RARP splits: `data/RARP/4fold/`
- RARP CLIP prompt features: `utils/rarp_gesture_clip_feat.npy`

Install the packages in `requirements.txt`. The dataset archives and extracted datasets are not included in Git. The pickles must use the schema read by `CustomVideoDataset` in `dataloader.py`.

## Run the experiments

Each launcher runs `gesnet`, `masked`, and `sald` on the same folds. Defaults are 200 epochs, batch size 8, seed 3407, four temporal stages, and ten layers.

```bash
# Needle Passing, leave-one-supertrial-out (five folds)
TASK=NP SETTING=LOSO3 bash scripts/run_sald_jigsaws.sh

# Needle Passing, leave-one-user-out (seven folds)
TASK=NP SETTING=LOUO bash scripts/run_sald_jigsaws.sh

# Suturing, leave-one-supertrial-out (five folds)
TASK=SU SETTING=LOSO3 bash scripts/run_sald_jigsaws.sh

# Suturing, leave-one-user-out (eight folds)
TASK=SU SETTING=LOUO bash scripts/run_sald_jigsaws.sh

# RARP-skill, four folds
bash scripts/run_sald_rarp.sh
```

The JIGSAWS launcher uses task-specific score ranges for LOSO3 and the combined `All_NP`/`All_SU` score range for LOUO. The launchers accept `EPOCHS`, `BATCH_SIZE`, `SEED`, `MASK_PROB`, `SALD_COEF`, `TEMPERATURE`, `OUTPUT_DIR`, and `VARIANTS` as environment overrides.

To run one fold directly, pass it as `NAME=DIR`:

```bash
python experiments/gesnet_sald/train.py \
  --task-name NP \
  --clip-path data/JIGSAWS/clip_gestures.npy \
  --fold 1out=data/JIGSAWS/NP/LOSO3/1out \
  --variants gesnet masked sald \
  --epochs 200 --batch-size 8 --seed 3407 --num-workers 1
```

## Results

For each variant and fold, the run directory contains `best.pt` and `history.json`. The output root contains `comparison.csv`, `comparison.json`, `summary.csv`, and `summary.json`. Metrics include skill SCC and MAE, gesture macro-F1, error macro-F1, error recall, and error AUPRC. The summary reports the mean and sample standard deviation across the folds included in that run.

The released training procedure evaluates the held-out fold each epoch and saves the checkpoint with the highest SCC, using MAE to break ties. This keeps the run comparable with that implementation, but the held-out fold is also used for checkpoint selection. For an independent final evaluation, select checkpoints with a validation split made from the training data and evaluate the test fold once.

Compare SALD with both `gesnet` and `masked`: the first shows the change from the original objective, while the second shows whether feature masking alone accounts for the result.
