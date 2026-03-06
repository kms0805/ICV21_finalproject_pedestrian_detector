# Sliding Window-based Pedestrian Detector

> SNU ECE — Introduction to Computer Vision (ICV21) Final Project

## Overview

A MATLAB implementation of sliding window-based pedestrian detection using **HOG** and **LBP** features with **SVM** classifiers, trained and evaluated on the [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/).

Four detection approaches are implemented and compared:

| # | Method | Description |
|---|--------|-------------|
| 1 | **HOG + SVM** | Baseline detector using Histogram of Oriented Gradients |
| 2 | **Cascade (AdaBoost + HOG)** | Multi-level cascade classifier for fast rejection |
| 3 | **LBP + SVM** | Detector using Local Binary Patterns |
| 4 | **HOG + LBP Hybrid** | Fusion of HOG and LBP SVM scores |

<img src="src/ex1.png">

<img src="src/table.png" width="450">

## Requirements

- **MATLAB** R2019b or later
- Computer Vision Toolbox (`extractHOGFeatures`, `extractLBPFeatures`)
- Statistics and Machine Learning Toolbox (`fitcsvm`)
- INRIA Person Dataset placed under `INRIAPerson/`

## Usage

1. Download the [INRIA Person Dataset](http://pascal.inrialpes.fr/data/human/) and extract it into the project root so the directory structure looks like:
   ```
   INRIAPerson/
   ├── train_64x128_H96/pos/
   ├── Train/neg/
   ├── Test/pos/
   └── Test/annotations/
   ```

2. Run the full pipeline:
   ```matlab
   main
   ```
   This will sequentially train and evaluate all four detection methods.

## Project Structure

```
├── main.m                              % Main pipeline script
│
├── Feature Extraction
│   ├── getHOGs.m                       % Extract HOG features from image list
│   └── getLBPs.m                       % Extract LBP features from image list
│
├── Training
│   ├── train_svm.m                     % Train linear SVM classifier
│   └── training_cascade_classifier.m   % Train AdaBoost cascade classifier
│
├── Detection
│   ├── detect.m                        % Single-feature sliding window detector
│   ├── detect_cascade.m                % Cascade classifier detector
│   ├── detect_hybrid.m                 % HOG + LBP fusion detector
│   └── detect_cascade_samples.m        % Multi-level cascade sample filtering
│
├── Sliding Window Sampling
│   ├── get_sliding_window_samples.m    % Multi-scale sliding window (HOG/LBP/raw)
│   └── get_sliding_window_samples_dual.m  % Dual HOG + LBP extraction
│
├── Post-processing
│   └── nmss.m                          % Non-Maximum Suppression (IoU-based)
│
├── Data & Annotation Utilities
│   ├── getimglist_for_train.m          % Load & crop training images
│   ├── getblocks_bbox.m               % Generate candidate blocks for cascade
│   ├── info_from_anno.m               % Parse INRIA annotation files
│   └── write_gt_from_anno.m           % Generate ground truth file (gt.txt)
│
├── src/                                % Output images
│   ├── ex1.png
│   └── table.png
└── report/
    └── icv_final_report_2018-14643.pdf
```

## Detection Pipeline

```
Training Images
     │
     ├─► getimglist_for_train()  ─► pos_list / neg_list
     │
     ├─► getHOGs() / getLBPs()   ─► feature matrices
     │
     └─► train_svm() / training_cascade_classifier()  ─► trained models
              │
              ▼
Test Images ─► get_sliding_window_samples()  ─► feature samples + bboxes
              │
              ├─► detect()           (HOG or LBP)
              ├─► detect_cascade()   (cascade)
              └─► detect_hybrid()    (HOG + LBP fusion)
                       │
                       ▼
                    nmss()  ─► Non-Maximum Suppression ─► final detections
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| Window size | 128 x 64 | Detection window (height x width) |
| Stride | 8 | Sliding window step size in pixels |
| Scales | 10 | Number of image pyramid levels |
| Scale ratio | 0.8 | Downscale factor between pyramid levels |
| HOG cell size | [8, 8] | Cell size for HOG extraction |
| HOG block size | [2, 2] | Block size for HOG normalization |
| LBP cell size | [6, 12] | Cell size for LBP extraction |
| NMS IoU threshold | 0.3 | Overlap threshold for suppression |

## References

1. N. Dalal and B. Triggs, *Histograms of Oriented Gradients for Human Detection*, CVPR 2005
2. Q. Zhu et al., *Fast Human Detection Using a Cascade of Histograms of Oriented Gradients*, CVPR 2006
3. Y. Mu, S. Yan, Y. Liu, T. Huang, B. Zhou, *Discriminative Local Binary Patterns for Human Detection in Personal Album*, CVPR 2008
