# CV-Forensics-Edge

**Computer Vision Portfolio 2, THWS (Prof. Dr. Dominik Seuß)**

This repository contains our team's solutions to the two assignments of Computer Vision Portfolio 2.

## Assignments

| Assignment | Folder | Topic |
|---|---|---|
| 1. Model Forensics | [`Assignment-1-Model_Forensics/`](Assignment-1-Model_Forensics/) | Diagnosing why a biased ResNet-18 bird classifier (landbird vs. waterbird) fails on real customer images, using Grad-CAM, occlusion sensitivity and background interventions |
| 2. Efficient Aerial Land-Use Classification | [`Assignment-2-Efficient-Aerial-Land-Use/`](Assignment-2-Efficient-Aerial-Land-Use/) | Compressing a ResNet-18 EuroSAT classifier with structured channel pruning and selecting suitable edge hardware for deployment |

Each folder has its own README with setup instructions, how to run the code, results and contributions.

## Key Results

**Assignment 1:** The model relies on background shortcuts (water → waterbird, land → landbird). It got 60% (3/5) of the customer images right, and changing only the background fixed both misclassified waterbirds.

**Assignment 2:** The 50% pruned model keeps 96.10% accuracy (baseline 98.44%) with about 75% fewer parameters and 73% fewer operations. The recommended target is the NVIDIA Jetson Orin Nano Super.

## Team

| Name | Assignment |
|---|---|
| Harshavardini Gowrisankar | Assignment 1 |
| Chandana Lakshmisagara Udayashankar | Assignment 1 |
| Shreyas Hosadurga Sadananda | Assignment 2 |
| Sahana Mysore Venkatesh | Assignment 2 |

## Repository Structure

```
CV-Forensics-Edge/
├── README.md
├── Assignment-1-Model_Forensics/
│   ├── README.md
│   ├── model_forensics.ipynb                            # main notebook (Tasks 1–3)
│   ├── waterbirds_model.py                              # provided model loader
│   ├── Start.py                                         # provided starter script
│   ├── waterbirds_erm_resnet18_biased.pt                # provided biased model
│   ├── data/customer_examples/                          # the 5 customer images
│   └── results/                                         # predictions CSV and inspection grid
└── Assignment-2-Efficient-Aerial-Land-Use/
    ├── README.md
    ├── load_eurosat_dense_checkpoint.py                 # loads the model and EuroSAT data splits
    ├── baseline.py                                      # measures baseline accuracy and efficiency
    ├── prune_finetune.py                                # prunes 25% of channels and fine-tunes
    ├── evaluate_pruned.py                               # evaluates the 25% pruned model
    ├── prune_finetune_50pct.py                          # prunes 50% of channels and fine-tunes
    ├── evaluate_pruned_50pct.py                         # evaluates the 50% pruned model
    ├── baseline_results.csv                             # results for all three models
    ├── task-3-edge-device.md                            # edge hardware selection (Task 3)
    ├── eurosat_resnet18_dense_student_checkpoint.pt     # provided original model
    ├── pruned_resnet18_25pct.pt                         # 25% pruned model
    └── pruned_resnet18_50pct.pt                         # 50% pruned model
```
