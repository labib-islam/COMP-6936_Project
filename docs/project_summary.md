# Project summary for the report

**Brain tumor MRI classification with four pretrained CNNs, and whether their explanations point at the tumor**
COMP 6936 course project · BRISC2025 · status as of Dec. 4, 2026

This document collects everything that was done, every setting used and every result, so the report can be written from it. All numbers come from the files in `results/`. Figures are linked relative to this file; open it from the repository so the images show.

**Contents**
1. [Research questions](#1-research-questions)
2. [Data](#2-data)
3. [Preprocessing](#3-preprocessing)
4. [Models and training](#4-models-and-training)
5. [RQ1: classification results](#5-rq1-classification-results)
6. [Explanation methods (XAI)](#6-explanation-methods-xai)
7. [Scoring explanations against the expert masks](#7-scoring-explanations-against-the-expert-masks)
8. [RQ2: do the explanations align with the tumor?](#8-rq2-do-the-explanations-align-with-the-tumor)
9. [RQ3: what makes alignment easier or harder?](#9-rq3-what-makes-alignment-easier-or-harder)
10. [RQ4: do better classifiers explain better?](#10-rq4-do-better-classifiers-explain-better)
11. [Main findings](#11-main-findings)
12. [Changes from the proposal](#12-changes-from-the-proposal)
13. [Limitations](#13-limitations)
14. [Code and how to reproduce](#14-code-and-how-to-reproduce)
15. [Figure and table checklist for the report](#15-figure-and-table-checklist-for-the-report)
16. [References](#16-references)

---

## 1. Research questions

| | Question |
|---|---|
| **RQ1** | Which of four ImageNet-pretrained CNN architectures classifies brain MRI best, and are the differences statistically significant? |
| **RQ2** | Do Grad-CAM and Integrated Gradients (IG) explanations align with expert tumor masks, and how does this differ across architectures? |
| **RQ3** | How does alignment vary with tumor class, MRI plane, tumor size and prediction correctness? |
| **RQ4** | Is classification performance related to localization quality? |

**Motivation.** Brain tumor classifiers on public datasets often report about 99% accuracy (the BRISC2025 paper reports over 99% with a transformer model [1]). Accuracy does not show *why* a model decides: it could use the tumor, or shortcuts such as anatomy or acquisition artefacts. Saliency maps are often judged by eye; here they are scored against expert masks, with chance-level controls.

---

## 2. Data

**Dataset:** BRISC2025 [1]: 6,000 contrast-enhanced T1-weighted MRI slices (JPEG), 4 classes, 3 planes (axial, coronal, sagittal), with expert tumor masks for every tumor image. No patient IDs are provided.

**Splits.** The official test set (1,000 images) was kept untouched until final evaluation. The official training set (5,000) was split 85/15 into train and validation, **stratified by class and plane together** (`src/preprocessing/make_split.py`, `data/splits.csv`).

| Split | Glioma | Meningioma | No tumor | Pituitary | Total |
|---|---:|---:|---:|---:|---:|
| Train | 975 | 1,130 | 906 | 1,239 | 4,250 |
| Validation | 172 | 199 | 161 | 218 | 750 |
| Test | 254 | 306 | 140 | 300 | 1,000 |
| **All** | 1,401 | 1,635 | 1,207 | 1,757 | 6,000 |

| Split | Axial | Coronal | Sagittal |
|---|---:|---:|---:|
| Train | 1,356 | 1,424 | 1,470 |
| Validation | 239 | 252 | 259 |
| Test | 398 | 305 | 297 |

- **Masks:** 860 of the 1,000 test images have a tumor mask (all except the 140 no-tumor images). These 860 are used for all XAI scoring.
- **Image sizes vary:** most are 512×512; widths range from 174 to 1,365 px.
- **Tumors are small:** the median tumor covers **1.24%** of the image area on the 860 test images (range 0.08% to 15.4%).

![One example per class with the expert mask outlined in red](../results/figures/slides/sample_glioma.png) ![](../results/figures/slides/sample_meningioma.png) ![](../results/figures/slides/sample_pituitary.png) ![](../results/figures/slides/sample_no_tumor.png)

*Figure: one test image per class (glioma, meningioma, pituitary, no tumor); red outline = expert mask.* (`results/figures/slides/sample_*.png`)

### 2.1 Duplicate and leakage check

Because there are no patient IDs, slices of the same patient can appear in both train and test. We checked this in two ways (`temp/check_duplicates.py`, outputs `results/duplicates.csv` and `results/figures/check_duplicates.png`):

1. **Exact copies:** identical files by MD5 hash.
2. **Near-duplicates:** every image converted to a 64×64 letterboxed grayscale thumbnail, then the Pearson correlation between every cross-split pair. (A first attempt with a 9×8 difference hash was too coarse: it matched hundreds of thousands of unrelated pairs, so it was replaced.)

**Results:**
- 46 groups of byte-identical files in the dataset; **18 identical pairs cross a split boundary**: 8 train–test, 9 train–val, 1 val–test.
- **7 test images are exact copies of a training or validation image.**
- Some identical files carry **different plane tags** (e.g. the same file labelled `ax` and `co`), so plane labels are not fully reliable.
- Near-duplicates (highest-correlation match in train or val, per test image):

| Correlation threshold | Test images with a match (of 1,000) |
|---|---:|
| ≥ 0.85 | 845 |
| ≥ 0.90 | 695 |
| ≥ 0.93 | 492 |
| ≥ 0.95 | **300** |
| ≥ 0.97 | 129 |
| ≥ 0.99 | 103 |

Cross-split pairs by similarity band (all splits):

| Pair | 0.85–0.90 | 0.90–0.93 | 0.93–0.95 | 0.95–0.97 | 0.97–0.99 | ≥ 0.99 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| train–test | 3,861 | 742 | 310 | 207 | 26 | 108 | 5,254 |
| train–val | 2,632 | 514 | 209 | 134 | 23 | 10 | 3,522 |
| val–test | 712 | 126 | 48 | 48 | 6 | 21 | 961 |

Pairs at ≥ 0.95 are visually neighbouring slices of the same scan (see the figure). Only 2 pairs at ≥ 0.95 have different labels.

**Interpretation:** the official split has **patient-level leakage**; about 300 test images (30%) have a very similar slice in train/val. Test scores are therefore likely optimistic, and this affects any work using the official BRISC2025 split. We did not build a leak-free test subset (see [Changes](#12-changes-from-the-proposal)).

![Example pairs from each similarity band](../results/figures/check_duplicates.png)

*Figure (tall): example cross-split pairs from each correlation band. Use a cropped version in the report, e.g. one row per band.*

---

## 3. Preprocessing

Code: `src/preprocessing/transforms.py`, `dataset.py`. Checked visually in `results/figures/check_letterbox.png` and `check_augmentation.png`.

| Step | Setting | Why |
|---|---|---|
| Channels | grayscale JPEG converted to 3-channel RGB | the pretrained models expect 3 channels |
| **Letterbox** | scale the longer side to **384 px** (bilinear), pad to 384×384 with black, centered | no cropping (a tumor is never cut off) and no stretching; masks get the same geometry so heatmaps and masks line up pixel for pixel |
| Normalization | ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225) | all models were pretrained on ImageNet |
| Augmentation (train only) | random affine: rotation ±10°, shift ±5%, scale 0.95–1.05; horizontal flip; brightness and contrast ±10% | mild changes that keep anatomy realistic; **no vertical flips** (upside-down brains do not occur) |
| Masks | letterboxed with **nearest-neighbour** resizing, thresholded at 127 | keeps masks binary; checked: 0 empty masks after resizing, smallest mask 124 px, largest area change +5.3% (`check_masks.png`) |

At 384 px, the final convolutional feature map of all four models is a **12×12 grid**, so one Grad-CAM cell covers about 0.69% of the image, which is less than the median tumor size (1.24%) but coarse for small tumors.

![Letterbox check](../results/figures/check_letterbox.png)

---

## 4. Models and training

### 4.1 Architectures

All four are ImageNet-pretrained models from `torchvision`, with the final layer replaced by a new 4-class linear layer (`src/training/models.py`).

| Model | Year | Design idea | Parameters | Grad-CAM layer |
|---|---|---|---:|---|
| ResNet50 [3] | 2016 | residual (skip) connections | 25.6 M | `layer4[-1]` |
| DenseNet121 [4] | 2017 | dense connections, feature reuse | 8.0 M | `features.denseblock4` |
| EfficientNetV2-S [5] | 2021 | searched and compound-scaled design | 21.5 M | `features[-1]` |
| ConvNeXt-Tiny [6] | 2022 | CNN modernised with transformer-style choices | 28.6 M | `features[-1]` |

**Why these four:** four distinct CNN designs spanning 2016–2022; similar size (8–29 M parameters); all available with ImageNet weights in torchvision; and, being CNNs, all have a 12×12 final convolutional grid at 384 px, so Grad-CAM is applied the same way to each. Vision transformers were not used because Grad-CAM does not transfer to them as cleanly.

### 4.2 Training protocol

Code: `src/training/train.py`, run on Google Colab (NVIDIA T4) via `notebooks/`. Identical recipe for every model:

| | Stage 1: head only | Stage 2: full fine-tuning |
|---|---|---|
| Trainable | new output layer only (backbone frozen) | all layers |
| Optimizer | AdamW [8], weight decay 0.01 | AdamW, weight decay 0.01 |
| Learning rate | 1e-3, constant | **1e-4**, cosine decay to 0 over 15 epochs [7] |
| Epochs | 3 | up to 15, **early stopping** with patience 5 on validation macro-F1 |

- **Why two stages:** the new layer starts random; training it alone first stops its large early errors from damaging the pretrained features. The 10× lower learning rate in stage 2 then adapts the backbone gently.
- **Loss:** cross-entropy with **class weights** n_total / (n_classes × n_class), from the training split.
- **Batch size** 16; **mixed precision (AMP)** on.
- **Checkpoint:** the epoch with the best validation macro-F1 (`best.pt`) is kept and used for testing and XAI.
- **Seeds:** every model trained with **3 seeds (42, 43, 44)**: 12 runs in total.
- **Hyperparameters were fixed in advance, not tuned** (see [Changes](#12-changes-from-the-proposal)).

### 4.3 Training runs

| Model | Seed | Best val F1 | Best epoch | Epochs run | Minutes | Peak GPU memory (MB) |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 42 | 0.9988 | 11 | 16 | 21.1 | 3,375 |
| ConvNeXt-Tiny | 43 | 0.9960 | 17 | 18 | 23.6 | 3,375 |
| ConvNeXt-Tiny | 44 | 0.9947 | 10 | 15 | 19.7 | 3,375 |
| DenseNet121 | 42 | 0.9960 | 18 | 18 | 24.9 | 3,292 |
| DenseNet121 | 43 | 0.9988 | 12 | 17 | 23.3 | 3,292 |
| DenseNet121 | 44 | 0.9960 | 12 | 17 | 23.7 | 3,292 |
| EfficientNetV2-S | 42 | 0.9960 | 14 | 18 | 26.2 | 3,980 |
| EfficientNetV2-S | 43 | 0.9947 | 13 | 18 | 26.1 | 3,980 |
| EfficientNetV2-S | 44 | 0.9959 | 14 | 18 | 26.2 | 3,980 |
| ResNet50 | 42 | 0.9974 | 15 | 18 | 22.4 | 2,499 |
| ResNet50 | 43 | 0.9973 | 13 | 18 | 22.4 | 2,499 |
| ResNet50 | 44 | 0.9921 | 8 | 13 | 16.2 | 2,499 |

"Epochs" count both stages (3 + up to 15 = 18 max). **5 of 12 runs stopped early.** Total training time ≈ **4.6 GPU hours**. Validation F1 for all runs is between 0.992 and 0.999, so no retraining with other settings was done.

Example (DenseNet121, seed 42): validation F1 rose from 0.78 to 0.88 during stage 1, jumped to 0.98 in the first stage-2 epoch, and peaked at 0.996.

![Learning curves](../results/figures/learning_curves.png)

*Figure: training and validation curves for all runs.* (`results/figures/learning_curves.png`)

### 4.4 Model selection

The model for RQ1 reporting and the main XAI analysis was **selected on mean validation macro-F1 before the test set was used**: **DenseNet121** (0.9970).

A **representative seed** per model was also fixed in advance, for the XAI analysis: the seed whose validation F1 is closest to that model's mean (lower seed on a tie). This explains a typical run rather than the luckiest.

| Model | Val F1 seeds 42 / 43 / 44 | Mean | Representative seed |
|---|---|---:|---:|
| DenseNet121 | 0.9960 / 0.9988 / 0.9960 | 0.9970 | **42** (tie with 44) |
| ConvNeXt-Tiny | 0.9988 / 0.9960 / 0.9947 | 0.9965 | **43** |
| ResNet50 | 0.9974 / 0.9973 / 0.9921 | 0.9956 | **43** |
| EfficientNetV2-S | 0.9960 / 0.9947 / 0.9959 | 0.9955 | **44** |

---

## 5. RQ1: classification results

Code: `src/evaluation/predict.py` (test predictions per run), `evaluate.py` (metrics and tests).

### 5.1 Overall

| Model | Val macro-F1 | Test accuracy | Test macro-F1 | 95% CI, test F1 (rep. seed) |
|---|---:|---:|---:|---|
| **DenseNet121** | **0.9970 ± 0.0016** | **0.9943 ± 0.0012** | **0.9947 ± 0.0010** | 0.991 – 0.999 |
| EfficientNetV2-S | 0.9955 ± 0.0008 | 0.9940 ± 0.0010 | 0.9943 ± 0.0005 | 0.989 – 0.998 |
| ResNet50 | 0.9956 ± 0.0030 | 0.9927 ± 0.0023 | 0.9932 ± 0.0024 | 0.989 – 0.998 |
| ConvNeXt-Tiny | 0.9965 ± 0.0021 | 0.9907 ± 0.0021 | 0.9914 ± 0.0021 | 0.984 – 0.996 |

*Mean ± sample SD over 3 seeds. CI: 2,000 bootstrap resamples of the 1,000 test images, for the representative seed.* (`results/test_summary.csv`)

- **Macro-F1** (unweighted mean of per-class F1) is the main metric because classes are unequal in size (140 to 306 test images).
- DenseNet121 is best on **both validation and test**, but the gaps are in the third decimal place, about the same size as the seed-to-seed SD (0.0005–0.0024), and the confidence intervals overlap heavily.

Per run (`results/test_runs.csv`):

| Model | Seed | Val F1 | Test accuracy | Test F1 | Test errors |
|---|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | 42 | 0.9988 | 0.993 | 0.9938 | 7 |
| ConvNeXt-Tiny | 43 | 0.9960 | 0.990 | 0.9903 | 10 |
| ConvNeXt-Tiny | 44 | 0.9947 | 0.989 | 0.9900 | 11 |
| DenseNet121 | 42 | 0.9960 | 0.995 | 0.9952 | 5 |
| DenseNet121 | 43 | 0.9988 | 0.995 | 0.9952 | 5 |
| DenseNet121 | 44 | 0.9960 | 0.993 | 0.9935 | 7 |
| EfficientNetV2-S | 42 | 0.9960 | 0.995 | 0.9949 | 5 |
| EfficientNetV2-S | 43 | 0.9947 | 0.994 | 0.9943 | 6 |
| EfficientNetV2-S | 44 | 0.9959 | 0.993 | 0.9938 | 7 |
| ResNet50 | 42 | 0.9974 | 0.994 | 0.9948 | 6 |
| ResNet50 | 43 | 0.9973 | 0.994 | 0.9943 | 6 |
| ResNet50 | 44 | 0.9921 | 0.990 | 0.9904 | 10 |

![Validation and test macro-F1 per run](../results/figures/test_runs.png)

*Figure (new): validation and test macro-F1 of all 12 runs; the black bar is each model's mean. The spread between seeds is as large as the gaps between models.* (`results/figures/test_runs.png`, from `src/evaluation/plot_runs.py`)

### 5.2 Statistical comparison

**McNemar's exact test** on every pair of models (representative seeds), on the 1,000 test images, with **Holm correction** for 6 comparisons (`results/test_mcnemar.csv`). The test only uses images where exactly one of the two models is right; under the null hypothesis those split 50/50.

| Model A | Model B | Only A right | Only B right | p | p (Holm) |
|---|---|---:|---:|---:|---:|
| DenseNet121 | ConvNeXt-Tiny | 7 | 2 | 0.180 | 1.0 |
| DenseNet121 | ResNet50 | 3 | 2 | 1.000 | 1.0 |
| DenseNet121 | EfficientNetV2-S | 4 | 2 | 0.688 | 1.0 |
| ConvNeXt-Tiny | ResNet50 | 1 | 5 | 0.219 | 1.0 |
| ConvNeXt-Tiny | EfficientNetV2-S | 3 | 6 | 0.508 | 1.0 |
| ResNet50 | EfficientNetV2-S | 4 | 3 | 1.000 | 1.0 |

**No difference is significant** (all Holm-adjusted p = 1.0). With fewer than 10 disagreements per pair, the test has very little power.

**RQ1 answer:** DenseNet121 scores best on validation and test, but the four architectures are **statistically tied** at about 99.1–99.5% macro-F1.

### 5.3 Per class and per plane

DenseNet121 (seed 42) per class (`results/test_per_class.csv`):

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Glioma | 1.000 | 0.992 | 0.996 | 254 |
| Meningioma | 0.990 | 0.993 | 0.992 | 306 |
| No tumor | 0.993 | 1.000 | 0.996 | 140 |
| Pituitary | 0.997 | 0.997 | 0.997 | 300 |
| **Macro average** | 0.995 | 0.996 | **0.995** | 1,000 |

Accuracy per plane, mean over 3 seeds (`results/test_per_plane.csv`):

| Model | Axial (398) | Coronal (305) | Sagittal (297) |
|---|---:|---:|---:|
| ConvNeXt-Tiny | 0.989 | 0.991 | 0.992 |
| DenseNet121 | 0.994 | 0.996 | 0.993 |
| EfficientNetV2-S | 0.996 | 0.995 | 0.991 |
| ResNet50 | 0.993 | 0.995 | 0.990 |

No plane is consistently harder.

![Confusion matrix](../results/figures/test_confusion_matrix.png)

*Figure: test confusion matrix of the selected model (DenseNet121, seed 42).* (`results/figures/test_confusion_matrix.png`)

### 5.4 Errors of the selected model

DenseNet121 (seed 42) makes **5 errors in 1,000** test images:

| Image | True | Predicted | Plane | Note |
|---|---|---|---|---|
| test_00229 | glioma | meningioma | sagittal | wrong in 10 of 12 runs |
| test_00234 | glioma | meningioma | sagittal | |
| test_00281 | meningioma | no tumor | axial | the explanation for the true class still lands on the tumor (section 9.4) |
| test_00365 | meningioma | pituitary | axial | **wrong in all 12 runs**: a hard case or a possible label error |
| test_00826 | pituitary | meningioma | coronal | wrong in 9 of 12 runs |

The same few images are wrong across runs, so the errors are mostly about the images, not the model.

---

## 6. Explanation methods (XAI)

Code: `src/xai/methods.py` (methods), `explain.py` (run on all test images, on Colab via `notebooks/colab_xai.ipynb`). Both methods were **implemented from scratch** in PyTorch (no Captum or pytorch-grad-cam) and checked with the tests described below.

Explanations are computed for the **predicted class** (the main analysis). For wrong predictions, they are also computed for the **true class**.

### 6.1 Grad-CAM [9]

1. Forward pass; record the activations of the last convolutional block (12×12 grid, table in 4.1).
2. Backpropagate the **logit** of the target class to those activations.
3. Weight each feature map by its average gradient, sum, apply ReLU (keep only positive evidence).
4. Upsample bilinearly from 12×12 to 384×384 and scale to 0–1.

Implementation detail: the model's weights are frozen, so the input image is given `requires_grad` to make gradients flow.

### 6.2 Integrated Gradients [10]

1. **Baseline:** a black image, i.e. zero intensity *before* normalization, which is about (−2.12, −2.04, −1.80) after ImageNet normalization. It matches the black letterbox padding.
2. Move from the baseline to the real image along a straight path; at each point, compute the gradient of the target logit with respect to the input pixels.
3. Average the gradients along the path and multiply by (image − baseline). This gives one attribution per pixel and channel.
4. **Heatmap:** sum the absolute attributions over the 3 channels. Two versions: `ig_raw` (no smoothing) and **`ig_smooth`** (Gaussian blur, sigma = 4 px), the main one.

**Numerical integration:** **Gauss–Legendre quadrature with 50 points.** A first version with 50 equally spaced steps was inaccurate: the convergence error reached 29% on some images and did not shrink steadily.

**Convergence check (completeness).** IG's attributions should add up to score(image) − score(baseline). For each image:

> relative error = |sum of attributions − (score(image) − score(baseline))| / |score(image) − score(baseline)|

Images with a relative error **above 5%** were recomputed with **200 points**.

| Model (rep. seed) | Recomputed with 200 points | Still > 5% after 200 | Median relative error |
|---|---:|---:|---:|
| DenseNet121 | 118 | 0 | 1.2% |
| ConvNeXt-Tiny | 36 | 0 | 0.5% |
| ResNet50 | 505 | 45 (5%) | 1.8% |
| EfficientNetV2-S | 684 | **155 (18%)** | 2.4% |

Removing the unconverged images changes the IG pointing score by at most 0.03 (`results/xai_ig_converged.csv`):

| Model | Images kept | Pointing, all 860 | Pointing, converged only | Energy, all | Energy, converged only |
|---|---:|---:|---:|---:|---:|
| ResNet50 | 815 | 0.626 | 0.631 | 0.136 | 0.138 |
| DenseNet121 | 860 | 0.633 | 0.633 | 0.138 | 0.138 |
| EfficientNetV2-S | 705 | 0.603 | 0.572 | 0.137 | 0.125 |
| ConvNeXt-Tiny | 860 | 0.794 | 0.794 | 0.191 | 0.191 |

No conclusion changes.

### 6.3 Which runs were explained

| | Grad-CAM | IG |
|---|---|---|
| Runs | **all 12** (4 models × 3 seeds) | **4** (representative seed per model) |
| Images | 860 masked test images, predicted class (plus true class for errors) | same |

IG is about 50–200 times more expensive than Grad-CAM per image, so it was run on one seed per model. Heatmaps were saved for 15 fixed example images (5 per tumor class) and for every wrong prediction (`results/xai/<run>/maps/`, not in git).

![Method check](../results/figures/check_methods_0.png)

*Figure: self-test of both methods on one image.* (`results/figures/check_methods_0.png`)

---

## 7. Scoring explanations against the expert masks

Code: `src/xai/masks.py`, `scores.py` (with unit tests). All scores are computed only inside the **valid region** (the letterboxed image without padding), so black padding never counts.

| Metric | Definition | Meaning |
|---|---|---|
| **Pointing game** [11] | 1 if the single hottest pixel of the heatmap is inside the mask, else 0; averaged = hit rate | does the map's peak land on the tumor? |
| **Energy** | sum of heatmap values inside the mask / sum over the whole valid region | what share of the map's total "heat" falls on the tumor? |
| **Energy ratio** | energy / tumor area share | how many times more heat the tumor gets than a flat map would give it (1 = no better than flat) |

**Chance levels** (`results/xai/prior_scores.csv`), needed because tumors are small and not randomly placed:

| Baseline | What it is | Pointing | Energy |
|---|---|---:|---:|
| **Uniform map** | the same value everywhere; it knows nothing. Its pointing hit rate equals the tumor's share of the image, and its energy ratio is exactly 1 | **0.019** | 0.019 |
| **Average-mask prior** | the average of all training tumor masks, used as the heatmap for every image; it "knows" where tumors usually are but never looks at the image | **0.220** | 0.081 |

A heatmap must beat the **prior** to show that it localizes *this* tumor rather than the usual tumor location. The prior is our adaptation of the center baseline used with the pointing game [11]; the uniform map is the standard no-information baseline.

**Statistical tests:** pointing hits are paired binary outcomes on the same 860 images → **McNemar's exact test**; energy is paired continuous → **Wilcoxon signed-rank test**. P-values are Holm-corrected within each model. RQ3 uses **Kruskal–Wallis** across groups; RQ4 uses **Spearman** rank correlation.

---

## 8. RQ2: do the explanations align with the tumor?

Code: `src/xai/summarize_xai.py`. 860 masked test images, representative seed, predicted class. (`results/xai_rq2.csv`, `xai_rq2_tests.csv`)

### 8.1 Scores

| Model | Method | Pointing (95% CI) | Energy (95% CI) | Median energy ratio |
|---|---|---|---|---:|
| ResNet50 | Grad-CAM | 0.386 (0.353–0.421) | 0.164 (0.152–0.175) | 6.2 |
| | IG raw | 0.541 (0.507–0.574) | 0.141 (0.132–0.149) | 7.1 |
| | **IG smooth** | **0.626** (0.594–0.658) | 0.136 (0.128–0.145) | 6.9 |
| DenseNet121 | Grad-CAM | 0.499 (0.466–0.530) | 0.095 (0.089–0.102) | 4.1 |
| | IG raw | 0.579 (0.547–0.612) | 0.143 (0.134–0.152) | 6.2 |
| | **IG smooth** | **0.633** (0.598–0.665) | 0.138 (0.130–0.147) | 5.9 |
| EfficientNetV2-S | Grad-CAM | **0.114** (0.093–0.135) | 0.074 (0.070–0.079) | 3.8 |
| | IG raw | 0.584 (0.549–0.619) | 0.142 (0.133–0.151) | 6.5 |
| | **IG smooth** | **0.603** (0.571–0.636) | 0.137 (0.129–0.146) | 6.2 |
| ConvNeXt-Tiny | Grad-CAM | 0.428 (0.394–0.462) | 0.170 (0.160–0.180) | 8.7 |
| | IG raw | 0.776 (0.748–0.803) | 0.202 (0.191–0.212) | 10.8 |
| | **IG smooth** | **0.794** (0.766–0.820) | **0.191** (0.181–0.202) | 9.9 |
| *Chance* | *Prior* | *0.220* (0.191–0.248) | *0.081* (0.076–0.086) | *4.8* |
| *Chance* | *Uniform* | *0.019* | *0.019* | *1.0* |

*CIs: bootstrap over images.*

![Pointing game per model and method, with chance lines](../results/figures/slides/rq2_pointing.png)

*Figure: pointing-game hit rate per model; blue = Grad-CAM, orange = IG (smoothed); dashed = prior, dotted = uniform.* (`results/figures/slides/rq2_pointing.png`, from `src/presentation/make_slide_figures.py`)

### 8.2 Tests (Holm-corrected within model)

| Model | Comparison | Pointing p (Holm) | Energy p (Holm) |
|---|---|---|---|
| ResNet50 | Grad-CAM vs IG | < 1e-36 (IG higher) | < 1e-11 (**Grad-CAM higher**) |
| | Grad-CAM vs prior | < 1e-11 | < 1e-24 |
| | IG vs prior | < 1e-58 | < 1e-36 |
| DenseNet121 | Grad-CAM vs IG | < 1e-11 (IG higher) | < 1e-84 (IG higher) |
| | Grad-CAM vs prior | < 1e-29 | **0.50 (n.s.)** |
| | IG vs prior | < 1e-58 | < 1e-20 |
| EfficientNetV2-S | Grad-CAM vs IG | < 1e-101 (IG higher) | < 1e-118 (IG higher) |
| | Grad-CAM vs prior | < 1e-8 (**Grad-CAM worse**) | < 1e-8 (**Grad-CAM worse**) |
| | IG vs prior | < 1e-52 | < 1e-28 |
| ConvNeXt-Tiny | Grad-CAM vs IG | < 1e-66 (IG higher) | < 1e-21 (IG higher) |
| | Grad-CAM vs prior | < 1e-16 | < 1e-46 |
| | IG vs prior | < 1e-104 | < 1e-76 |

### 8.3 RQ2 answer

- **All methods beat the uniform map by far** (pointing 0.11–0.79 vs 0.02).
- **IG beats Grad-CAM on the pointing game for all 4 models**, significantly. On energy, IG is higher for 3 models, but **ResNet50's Grad-CAM has more energy on the tumor than its IG** (0.164 vs 0.136).
- **The prior is a strong baseline (0.22).** IG beats it for every model. Grad-CAM beats it on pointing for 3 models, but:
  - **EfficientNetV2-S Grad-CAM (0.11) is significantly worse than the prior** on both metrics. Its maps look plausible but tend to peak next to the tumor (checked visually); this holds for all 3 seeds (0.11–0.17).
  - DenseNet121 Grad-CAM energy is not better than the prior (p = 0.50).
- **Architecture matters a lot:** ConvNeXt-Tiny with IG localizes best (0.79 pointing, 0.19 energy); the same method gives 0.60–0.63 on the other models.
- **Raw vs smoothed IG:** smoothing raises pointing by 0.02–0.09 and lowers energy slightly; conclusions are the same.

![Same images, all models](../results/figures/xai_models.png)

*Figure: the same three test images explained by all four models (representative seeds), Grad-CAM and IG. All four models classify these three images correctly with confidence 1.00, so the maps differ only in where each model looks.* (`results/figures/xai_models.png`)

![DenseNet121 examples](../results/figures/slides/xai_dense_examples.png)

*Figure: DenseNet121, one glioma, meningioma and pituitary image (left to right); top: Grad-CAM, bottom: IG smoothed. White outline: expert mask; cross: hottest pixel. On the glioma, IG's peak misses the tumor although the map still puts 3.2× its fair share of heat on it; gliomas are the hardest class for IG (section 9).* (`results/figures/slides/xai_dense_examples.png`)

![Best and worst examples](../results/figures/xai_examples.png)

*Figure: DenseNet121, best and worst of 5 fixed example images per class.* (`results/figures/xai_examples.png`)

---

## 9. RQ3: what makes alignment easier or harder?

Representative seeds, predicted class, IG = smoothed. (`results/xai_rq3.csv`; p-values: Kruskal–Wallis on energy.)

### 9.1 By tumor class (strong effect, all p < 1e-74)

Pointing hit rate:

| Model | Method | Glioma (254) | Meningioma (306) | Pituitary (300) |
|---|---|---:|---:|---:|
| ResNet50 | Grad-CAM | 0.31 | 0.73 | 0.10 |
| | IG | 0.45 | 0.97 | 0.42 |
| DenseNet121 | Grad-CAM | 0.39 | 0.85 | 0.24 |
| | IG | 0.41 | 0.98 | 0.47 |
| EfficientNetV2-S | Grad-CAM | 0.15 | 0.12 | 0.08 |
| | IG | 0.34 | 0.95 | 0.47 |
| ConvNeXt-Tiny | Grad-CAM | 0.30 | 0.71 | 0.25 |
| | IG | 0.57 | 0.97 | 0.80 |

**Meningiomas are easy** (IG 0.95–0.98): large, bright, well-defined. **Gliomas and pituitary tumors are hard**: gliomas have diffuse, infiltrating edges; pituitary tumors are small and sit in a fixed spot, where the evidence the model uses may extend beyond the mask.

### 9.2 By tumor size (strong effect, all p < 1e-81)

Size groups are tertiles of the tumor's share of the image, computed once over the 860 images: **small < 0.81%**, medium 0.81–1.88%, **large > 1.88%**.

| Model | Method | Small (287) | Medium (286) | Large (287) |
|---|---|---:|---:|---:|
| ResNet50 | Grad-CAM | 0.09 | 0.38 | 0.69 |
| | IG | 0.44 | 0.66 | 0.77 |
| DenseNet121 | Grad-CAM | 0.14 | 0.54 | 0.82 |
| | IG | 0.52 | 0.62 | 0.75 |
| EfficientNetV2-S | Grad-CAM | 0.04 | 0.09 | 0.21 |
| | IG | 0.46 | 0.62 | 0.74 |
| ConvNeXt-Tiny | Grad-CAM | 0.24 | 0.42 | 0.62 |
| | IG | 0.75 | 0.84 | 0.80 |

**Small tumors defeat Grad-CAM** (mean over models 0.13, vs 0.54 for IG): one Grad-CAM cell (0.69% of the image) is about as large as a small tumor, so its peak cannot be placed precisely. IG works per pixel and degrades much less.

### 9.3 By MRI plane (no significant effect)

| Model | Method | Axial (346) | Coronal (257) | Sagittal (257) | p (energy) |
|---|---|---:|---:|---:|---:|
| ResNet50 | Grad-CAM | 0.38 | 0.41 | 0.37 | 0.33 |
| | IG | 0.67 | 0.63 | 0.56 | 0.14 |
| DenseNet121 | Grad-CAM | 0.51 | 0.48 | 0.49 | 0.35 |
| | IG | 0.66 | 0.60 | 0.64 | 0.38 |
| EfficientNetV2-S | Grad-CAM | 0.07 | 0.16 | 0.12 | 0.47 |
| | IG | 0.64 | 0.56 | 0.60 | 0.07 |
| ConvNeXt-Tiny | Grad-CAM | 0.47 | 0.39 | 0.41 | 0.33 |
| | IG | 0.76 | 0.83 | 0.80 | 0.07 |

![RQ3 breakdown](../results/figures/xai_rq3.png)

*Figure: pointing game by class, plane and size, per model and method.* (`results/figures/xai_rq3.png`; a simplified version averaged over models is `results/figures/slides/rq3_breakdown.png`)

### 9.4 Correct vs wrong predictions (descriptive only)

Only 5–10 wrong predictions per model (among the 860 tumor images: ResNet50 6, DenseNet121 5, EfficientNetV2-S 7, ConvNeXt-Tiny 10), too few for a reliable test.

| Model | Method | Pointing, correct | Pointing, wrong (n) |
|---|---|---:|---:|
| ResNet50 | Grad-CAM | 0.39 | 0.50 (6) |
| | IG | 0.62 | 0.83 (6) |
| DenseNet121 | Grad-CAM | 0.50 | 0.40 (5) |
| | IG | 0.63 | 1.00 (5) |
| EfficientNetV2-S | Grad-CAM | 0.11 | 0.29 (7) |
| | IG | 0.60 | 0.57 (7) |
| ConvNeXt-Tiny | Grad-CAM | 0.43 | 0.30 (10) |
| | IG | 0.80 | 0.60 (10) |

Wrong predictions are **not** consistently worse localized. A qualitative look (DenseNet121), explaining both the predicted and the true class:

- **test_00281** (meningioma → "no tumor"): the map for "no tumor" covers healthy tissue, while the map for "meningioma" sits on the tumor. The model *found* the tumor, but the "no tumor" evidence won.
- **test_00229** (glioma → meningioma): all maps lie on the tumor. The model looked in the right place and got the **type** wrong.

So a heatmap on the tumor does not guarantee a correct prediction, and an error is not necessarily a localization failure.

![Errors explained for the predicted and true class](../results/figures/xai_errors.png)

*Figure: all wrong predictions of DenseNet121, with Grad-CAM and IG for the predicted and the true class.* (`results/figures/xai_errors.png`; the two-example version is `results/figures/slides/xai_errors.png`)

---

## 10. RQ4: do better classifiers explain better?

(`results/xai_rq4.csv`, `xai_rq4_correlations.csv`)

Grad-CAM was computed for all 12 runs, so each run gives one (test F1, localization) point. IG exists only for 4 runs.

| Level | Metric | n | Spearman ρ | p |
|---|---|---:|---:|---:|
| 12 runs, Grad-CAM | pointing | 12 | **−0.11** | **0.73** |
| 12 runs, Grad-CAM | energy | 12 | −0.55 | 0.06 |
| 4 models (mean of seeds), Grad-CAM | pointing | 4 | +0.40 | 0.60 |
| 4 models, Grad-CAM | energy | 4 | −0.80 | 0.20 |
| 4 models, IG (rep. seed) | pointing | 4 | −0.40 | 0.60 |
| 4 models, IG | energy | 4 | −0.20 | 0.80 |

Grad-CAM per model (mean of 3 seeds):

| Model | Test F1 | Grad-CAM pointing | Grad-CAM energy |
|---|---:|---:|---:|
| DenseNet121 | 0.995 | **0.47** | 0.09 |
| EfficientNetV2-S | 0.994 | 0.14 | 0.08 |
| ResNet50 | 0.993 | 0.40 | 0.16 |
| ConvNeXt-Tiny | 0.991 | 0.40 | **0.17** |

**RQ4 answer: no relationship.** No correlation is significant and most are negative. The clearest cases:
- **ConvNeXt-Tiny** has the lowest test F1 but by far the best IG localization (0.79).
- **EfficientNetV2-S** has the second-best F1 but by far the worst Grad-CAM (0.14).

Within this narrow F1 range (0.990–0.995), architecture changes the explanations far more than accuracy does. With n = 4, the model-level correlations cannot be significant (the smallest possible p for Spearman with 4 points is about 0.08), so the 12-run Grad-CAM result is the main test.

![F1 vs localization](../results/figures/xai_rq4.png)

*Figure: test macro-F1 vs Grad-CAM localization for all 12 runs.* (`results/figures/xai_rq4.png`; slide version `results/figures/slides/rq4_scatter.png`)

---

## 11. Main findings

1. **Classification:** all four CNNs reach 99.1–99.5% test macro-F1. DenseNet121 is best on validation and test, but the differences are not significant: the architectures are statistically tied.
2. **Alignment:** both methods localize far better than a flat map. **IG finds the tumor more often than Grad-CAM for every model** (pointing 0.60–0.79 vs 0.11–0.50). A location-only prior already reaches 0.22, and **EfficientNetV2-S Grad-CAM falls below it**: plausible-looking heatmaps are not automatically good ones.
3. **Variation:** alignment depends strongly on **tumor class** (meningioma easy; glioma and pituitary hard) and **tumor size** (small tumors defeat Grad-CAM's 12×12 grid), but **not on MRI plane**. Errors are often well localized: the model can look at the tumor and still pick the wrong class.
4. **Relationship:** classification performance does **not** predict localization. The best explainer (ConvNeXt-Tiny with IG) is the weakest classifier. Explanations must be checked, not assumed from accuracy.
5. **Caveat:** patient-level leakage in the official split (about 30% of test images have a near-identical slice in train/val) makes the 99% scores likely optimistic.

---

## 12. Changes from the proposal

The proposal promised the items below that were changed or not done. The report should state these honestly with the reason.

| Proposal | What was done | Reason / wording suggestion |
|---|---|---|
| Learning rate tuned on validation for each model | one fixed learning rate (1e-4) for all models | time budget; all models reached ≥ 0.992 validation F1, leaving little room for tuning to change the ranking |
| AUROC | not computed | with test F1 > 0.99 and near-certain predictions, AUROC would be ≈ 1.0 for all models and could not separate them |
| Explanations for the selected model only | Grad-CAM for all 12 runs, IG for one run per model | extended, to answer RQ2–RQ4 across architectures |
| Visual rating of 90 images (good / partial / miss) | not done; qualitative example figures instead | time |
| Thresholded IoU and Dice | not computed | pointing game and energy measure localization without choosing a threshold |
| Deletion and insertion curves (faithfulness) | not done | time; future work |
| Model parameter randomization (sanity check) [12] | not done | time; future work. Partial evidence that maps depend on the model: the same images give very different maps across architectures (Grad-CAM pointing 0.11 to 0.50), and predicted-class and true-class maps differ for errors. Without it, claims should be worded as "the heatmaps align with the tumor" rather than "the model looks at the tumor". |
| Smoothing and thresholds chosen on validation images | IG smoothing fixed at sigma = 4 px in advance; no thresholds needed | raw and smoothed IG lead to the same conclusions (section 8) |
| Blurred-image IG baseline on a subset | implemented (`blurred_baseline` in `methods.py`) but not run | time; future work |
| pytorch-grad-cam and Captum | own implementations | full control; verified with self-tests and IG's completeness check |
| Near-duplicate check | done (section 2.1) | as planned; a leak-free test subset was considered but not built |

---

## 13. Limitations

1. **Patient-level leakage:** no patient IDs; 7 test images are exact copies and about 300 have a near-identical slice in train/val. Test performance is likely optimistic; this applies to any work using this official split.
2. **No hyperparameter tuning:** one recipe for all models.
3. **IG convergence:** 18% of EfficientNetV2-S and 5% of ResNet50 images stayed above the 5% completeness error even at 200 points; excluding them changes pointing by ≤ 0.03.
4. **IG on one seed per model:** model-level IG comparisons rest on one run each; the RQ4 IG correlation has only 4 points.
5. **Few errors:** 5–10 wrong predictions per model, so correct vs wrong is descriptive only.
6. **Heatmap faithfulness not verified:** no sanity check or deletion/insertion test (section 12).
7. **Plane labels are not fully reliable:** some identical files carry different plane tags.
8. **IG baseline:** only a black baseline was used; results may depend on this choice.
9. **Masks as ground truth:** the masks outline the tumor only; a model may legitimately use evidence just outside it (e.g. edema), which the metrics count as a miss.

---

## 14. Code and how to reproduce

Run from the project root with `python -m ...` (uv environment, `pyproject.toml`). Full step-by-step instructions are in `temp/instructions.md`.

| Step | Code | Output |
|---|---|---|
| Manifest and split | `src/preprocessing/build_manifest.py`, `make_split.py` | `data/splits.csv` |
| Preprocessing checks | `src/preprocessing/check_pipeline.py` | `check_letterbox.png`, `check_augmentation.png` |
| Duplicate check | `temp/check_duplicates.py` (run with `PYTHONPATH=.`) | `results/duplicates.csv`, `check_duplicates.png` |
| Training (Colab) | `src/training/train.py`, `models.py` | `runs/<model>_lr0.0001_seed<seed>/` (`best.pt`, `log.csv`, `summary.json`) |
| Test predictions | `src/evaluation/predict.py` | `runs/<run>/test_predictions.csv` |
| Test metrics and tests | `src/evaluation/evaluate.py` | `results/test_*.csv`, `test_confusion_matrix.png` |
| Learning curves | `src/evaluation/plot_curves.py` | `learning_curves.png` |
| Per-run F1 figure (new) | `src/evaluation/plot_runs.py` | `test_runs.png` |
| Mask and method checks | `src/xai/masks.py`, `methods.py` (run directly) | `check_masks.png`, `check_methods_0.png` |
| Explanations (Colab) | `src/xai/explain.py`, `notebooks/colab_xai.ipynb` | `results/xai/<run>/{gradcam,ig}_scores.csv`, `maps/` |
| XAI summary and tests | `src/xai/summarize_xai.py` | `results/xai_*.csv`, `xai_rq3.png`, `xai_rq4.png` |
| XAI figures | `src/xai/xai_figures.py` | `xai_examples.png`, `xai_models.png`, `xai_errors.png` |
| Presentation figures | `src/presentation/make_slide_figures.py` | `results/figures/slides/` |

**Compute:** training on a Colab NVIDIA T4 with mixed precision, about 16–26 minutes per run, about 4.6 GPU hours in total; XAI on Colab; analysis on a laptop.

Presentation materials: slides at https://claude.ai/artifact/HewrJvN7XoK6vLqMDo9stq (16 slides incl. references); script in `temp/presentation_script.md`.

---

## 15. Figure and table checklist for the report

Suggested, in order of the report:

| Report section | Figure / table | File |
|---|---|---|
| Data | class × split table; example images | section 2; `slides/sample_*.png` |
| Data | duplicate summary table (+ cropped example pairs) | section 2.1; `check_duplicates.png` |
| Method | preprocessing (letterbox example) | `check_letterbox.png` |
| Method | training settings table | section 4.2 |
| Method | chance levels and metric definitions | section 7 |
| RQ1 | main results table + McNemar table | sections 5.1–5.2 |
| RQ1 | per-run F1 plot or confusion matrix | `test_runs.png`, `test_confusion_matrix.png` |
| RQ2 | pointing bar chart with chance lines; scores table | `slides/rq2_pointing.png`; section 8.1 |
| RQ2 | qualitative examples | `slides/xai_dense_examples.png` or `xai_models.png` |
| RQ3 | class/size breakdown | `xai_rq3.png` or `slides/rq3_breakdown.png` |
| RQ3 | error analysis | `slides/xai_errors.png` |
| RQ4 | F1 vs localization scatter; correlation table | `xai_rq4.png`; section 10 |
| Appendix | learning curves, per-plane accuracy, per-class metrics, IG convergence table | `learning_curves.png`; sections 5.3, 6.2 |

---

## 16. References

These match the presentation's reference slide. [1], [3]–[6] and [9]–[12] are from the proposal; [2], [7], [8] were added (check their details before final use). The proposal also cited the WHO 2021 CNS tumor classification (Louis et al., *Neuro-Oncology*, 2021) for background and Saporta et al. (*Nature Machine Intelligence*, 2022) for saliency benchmarking against expert segmentations; both fit the introduction.

1. A. Fateh *et al.*, "BRISC: Annotated dataset for brain tumor segmentation and classification," arXiv:2506.14318, 2025.
2. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. CVPR*, 2009.
3. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016, pp. 770–778.
4. G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, "Densely connected convolutional networks," in *Proc. CVPR*, 2017, pp. 4700–4708.
5. M. Tan and Q. V. Le, "EfficientNetV2: Smaller models and faster training," in *Proc. ICML*, 2021, pp. 10096–10106.
6. Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, "A ConvNet for the 2020s," in *Proc. CVPR*, 2022, pp. 11976–11986.
7. I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. ICLR*, 2017.
8. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.
9. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017, pp. 618–626.
10. M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in *Proc. ICML*, 2017, pp. 3319–3328.
11. J. Zhang, S. A. Bargal, Z. Lin, J. Brandt, X. Shen, and S. Sclaroff, "Top-down neural attention by excitation backprop," *Int. J. Comput. Vis.*, vol. 126, no. 10, pp. 1084–1102, 2018.
12. J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, "Sanity checks for saliency maps," in *Proc. NeurIPS*, 2018, pp. 9505–9515.

Statistical methods to cite if desired: McNemar's test (McNemar, *Psychometrika*, 1947), Holm correction (Holm, *Scand. J. Statist.*, 1979), Wilcoxon signed-rank test (Wilcoxon, *Biometrics Bulletin*, 1945).
