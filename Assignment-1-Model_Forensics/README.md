# Assignment 1: Model Forensics

**Computer Vision Portfolio 2, THWS (Prof. Dr. Dominik Seuß)**

**Team:** Harshavardini Gowrisankar & Chandana Lakshmisagara Udayashankar

## Overview

A pre-trained ResNet-18 classifier (`landbird` vs. `waterbird`) reached 99% (waterbirds) and 98% (landbirds) accuracy in internal evaluation but failed on a customer's real-world images. This project investigates **why**, using forensic analysis only. The model weights are never retrained or modified.

## Files

| File / Folder | Description |
|---|---|
| `model_forensics.ipynb` | Main notebook with all three tasks (inspection, forensic analysis, diagnosis) |
| `waterbirds_model.py` | Provided model loader and class names (read-only, imported by the notebook) |
| `Start.py` | Provided starter script to check that the model loads (read-only) |
| `waterbirds_erm_resnet18_biased.pt` | Provided biased ResNet-18 checkpoint (read-only) |
| `data/customer_examples/` | The 5 customer images (read-only) |
| `results/task1_predictions.csv` | Predictions, confidences and ground truth for the 5 images |
| `results/task1_inspection_grid.png` | Visual grid of the 5 images with predictions |

## Setup

Python 3.11 or newer is recommended. Install the dependencies:

```bash
pip install torch torchvision pillow numpy pandas matplotlib opencv-python
```

The background-segmentation step uses a pre-trained DeepLabV3 model from torchvision. It is downloaded automatically on the first run (internet connection required).

## How to Run

1. Open `model_forensics.ipynb` from inside the `Assignment-1-Model_Forensics/` folder, so the relative paths to the model and images work.
2. Run all cells from top to bottom (**Restart Kernel → Run All**).

Optional check that the model loads:

```bash
python Start.py
```

## Methods

**Task 1: Initial Inspection & Hypothesis Formation**
- Batch inference on the 5 customer images, recording the predicted class and softmax confidence
- Manual labelling of the true bird type and background type (water / land)
- Three hypotheses: H1 background shortcut, H2 biased internal evaluation, H3 colour/texture cues

**Task 2: Forensic Analysis**
- **Grad-CAM** on `model.layer4`: where the model looks when predicting
- **Occlusion sensitivity:** how the class probability changes when image regions are covered
- **Bird-only / background-only:** the bird is segmented with DeepLabV3 and predictions are compared for each part on its own
- **Background swap:** each bird is placed on a background of the opposite type

**Task 3: Diagnosis & Verification**
- Summary of the evidence, a verdict for each hypothesis, and an explanation of the high internal accuracy

## Key Results

| Bird | True class | Background | Original prediction | After background swap |
|---|---|---|---|---|
| Cape May Warbler | landbird | land | landbird (100%) ✅ | landbird (58.16%) |
| Common Tern | waterbird | water | waterbird (100%) ✅ | waterbird (97.27%) |
| Slaty-backed Gull | waterbird | land | landbird (95.64%) ❌ | **waterbird (99.69%)** ✅ |
| Sooty Albatross | waterbird | land | landbird (95.37%) ❌ | **waterbird (99.22%)** ✅ |
| White Pelican | waterbird | water | waterbird (100%) ✅ | waterbird (99.98%) |

- **Customer accuracy: 60% (3/5).** Every image with a matching background was correct (3/3); both waterbirds photographed on land were wrong (0/2), with over 95% confidence.
- **Background swap:** changing only the background fixed both misclassified waterbirds.
- **Hypotheses:** H1 (background shortcut) supported; H2 (biased internal evaluation) plausible but not verifiable, since the original training and test data were unavailable; H3 (colour/texture cues) partially supported.

## Diagnosis

The model relies partly on **background shortcuts** (water → waterbird, land → landbird) instead of the bird's own features. Its high internal accuracy is explained by an internal test set with the same bird–background correlation as the training data, where the shortcut almost always works. Real customer photos break this correlation, so the model fails when the background does not match the bird type.

**Limitations:** imperfect segmentation (e.g. missing legs and fine details) and inpainting artefacts in the modified images may also influence the predictions.

## Contributions

- **Harshavardini Gowrisankar:** Task 1 (evaluation pipeline, prediction analysis, hypotheses) and Task 3
- **Chandana Lakshmisagara Udayashankar:** Task 2 (Grad-CAM, occlusion sensitivity, segmentation and intervention experiments) and Task 3
