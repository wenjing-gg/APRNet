# APRNet

**Anatomy-guided Progressive Pseudo-label Rectification for Semi-supervised Maxillary Sinus Segmentation**

![APRNet training framework](figures/framework.png)

APRNet segments the left and right maxillary sinuses in CT and CBCT volumes with a VISTA3D backbone.

1. **Anatomy-aware pretraining** learns foreground from volume-specific air masks. The loss combines the left and right probabilities.
2. **Semantic misalignment rectification** uses labeled masks, cross-class suppression and centroid constraints to learn side identity.
3. **Co-refinement** combines anatomical evidence and network predictions to supervise unlabeled patches alongside labeled patches.

## Installation

Use Python 3.10 or later. Install PyTorch for your hardware and a C++ compiler for DenseCRF.

```bash
python -m pip install -r requirements.txt
```

## Data

Place raw volumes in `images/` and masks in `labels/` under the dataset root. Use matching case IDs and NIfTI or NRRD files. Encode background as 0, left sinus as 1 and right sinus as 2. Check bilateral coverage, label order and image orientation. The last array axis must follow the anatomical left–right axis.

Supply a split file for each run. For example, `splits.json` can contain

```json
{
  "train": {
    "20": {
      "labeled": ["A"],
      "unlabeled": ["B", "C", "D", "E"]
    }
  },
  "test": ["F"]
}
```

Keep the test cases fixed across runs. Vary the labeled subset and seed between runs, and use the same split for every method within a run.

| Dataset | Training cases | Test cases | Epochs I / II / III | Batch size |
|---|---:|---:|---:|---:|
| NasalSeg | 104 | 26 | 50 / 50 / 150 | 4 |
| ToothFairy3 bilateral subset | 36 | 9 | 150 / 150 / 150 | 16 |

## Training

The following Bash commands train one NasalSeg run at 20% labeling. For ToothFairy3, set `--dataset toothfairy3` and change the data path.

```bash
root=data/NasalSeg
out=outputs/run1
args=(--dataset nasalseg --dataset-root "$root" --split-ratio 20 --output-dir "$out" --seed 1337)

python train.py --stage unsup "${args[@]}"
python train.py --stage sup "${args[@]}" --init-checkpoint "$out/unsup_20/best_model.pth"
python train.py --stage corefined "${args[@]}" --init-checkpoint "$out/sup_20/best_model.pth"
```

Use `--split-json` to select a run-specific split file. Each stage saves its checkpoint by minimum training loss. Stage III uses the labeled training loss for selection. By default, unlabeled patches enter Stage III at epoch 11 with weight 0.25. The fusion ramp spans 30 epochs.

## Evaluation

```bash
python eval.py --dataset-root "$root" --split-ratio 20 \
  --checkpoint "$out/corefined_20/best_model.pth" \
  --output-json "$out/test.json" --prediction-dir "$out/predictions"
```

Stages II and III use the sliding-window argmax directly. For the Stage I foreground comparison, the volume midpoint assigns sides. BSCR measures side confusion on the network's class predictions.

The JSON includes case scores and test means. HD95 and ASSD use pooled bidirectional surface distances in millimeters. Two empty masks have perfect overlap and zero distance. If only one is empty, overlap is zero and distance equals the field-of-view diagonal.

## Three-run statistics

```bash
python summarize.py --runs APRNet outputs/run{1,2,3}/test.json \
  --output-json outputs/summary.json
```

Add one `--runs METHOD FILE1 FILE2 FILE3` group per competing method for the same dataset and labeling ratio. The script reports the mean and sample standard deviation of the three test means. It averages each case across runs for two-sided paired t-tests against the strongest competitor per metric and side, then applies Benjamini–Hochberg correction across 12 tests.

## Paper results (bilateral mDice)

| Dataset | 5% | 10% | 20% | 50% |
|---|---:|---:|---:|---:|
| NasalSeg (Table II) | 0.9138 | 0.9347 | 0.9511 | 0.9587 |
| ToothFairy3 bilateral subset (Table III) | 0.7827 | 0.8708 | 0.9373 | 0.9397 |
