# APRNet: Anatomy-guided Progressive Pseudo-label Rectification for Semi-supervised Maxillary Sinus Segmentation

## Table of Contents

- [Overview](#overview)
- [Requirements](#requirements)
- [Training](#training)
- [Evaluation](#evaluation)
- [Results](#results)

<a id="overview"></a>

## 🔊 Overview

APRNet segments the left and right maxillary sinuses in CT and cone-beam CT (CBCT) scans with limited annotations. It first learns to locate the sinuses, then uses labeled scans to distinguish the two sides. Finally, it combines anatomical cues with model predictions to refine pseudo-labels for unlabeled scans.

![The three stages of APRNet training](figures/framework.png)

<a id="requirements"></a>

## 📋 Requirements

Use Python 3.10 or later, PyTorch and a C++ compiler for DenseCRF. From the repository root, run

```bash
pip install -r requirements.txt
```

<a id="training"></a>

## 🌈 Training

### 📜 Data Preparation

Organize NIfTI or NRRD files by case ID. Provide masks for labeled training cases and test cases.

```text
data/NasalSeg/
├── images/
├── labels/
└── splits.json
```

Use **0** for background, **1** for the left sinus and **2** for the right sinus. The last array axis must follow the anatomical left–right direction.

<details>
<summary>Example splits.json for 20% labeled training data</summary>

Use case IDs without file extensions. In this example, only case A has a training mask, and case F is reserved for testing.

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

</details>

### Train APRNet

Run the three stages in order. This Bash example uses NasalSeg with 20% labeled training data.

```bash
args=(--dataset nasalseg --dataset-root data/NasalSeg --split-ratio 20)

python train.py "${args[@]}" --stage unsup
python train.py "${args[@]}" --stage sup \
  --init-checkpoint outputs/unsup_20/best_model.pth
python train.py "${args[@]}" --stage corefined \
  --init-checkpoint outputs/sup_20/best_model.pth
```

For ToothFairy3, set `--dataset toothfairy3` and point `--dataset-root` to the bilateral subset.

<a id="evaluation"></a>

## 🌟 Evaluation

Evaluate the final checkpoint and save the predicted masks and test scores.

```bash
python eval.py --dataset-root data/NasalSeg --split-ratio 20 \
  --checkpoint outputs/corefined_20/best_model.pth \
  --prediction-dir outputs/predictions --output-json outputs/test.json
```

<a id="results"></a>

## 📜 Results

### 💡 Quantitative Comparison

The paper reports mean Dice across the left and right sinuses at four labeling rates (Tables II and III). Higher scores indicate better overlap.

| Dataset | 5% labeled | 10% labeled | 20% labeled | 50% labeled |
| --- | ---: | ---: | ---: | ---: |
| NasalSeg | 0.9138 | 0.9347 | 0.9511 | **0.9587** |
| ToothFairy3 (bilateral subset) | 0.7827 | 0.8708 | 0.9373 | **0.9397** |
