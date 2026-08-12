# Pneumonia Detection from Chest X-Rays using Deep Learning

An end-to-end deep learning project for automated pneumonia classification and localisation from chest X-ray images using convolutional neural networks (CNNs) and YOLO object detection models.

Developed as part of my MSc Artificial Intelligence dissertation, the project evaluates multiple deep learning architectures on the RSNA Pneumonia Detection Challenge dataset and compares their ability to both identify pneumonia and localise suspected regions within radiographs.

## Project Overview

Pneumonia diagnosis from chest radiographs can be challenging due to subtle abnormalities and variation in presentation. This project investigates two complementary computer vision tasks:

- **Image Classification** — predicting whether a chest X-ray contains pneumonia.
- **Object Detection** — identifying and localising pneumonia-associated regions using bounding boxes.

The experimental pipeline covers data preprocessing, class balancing, patient-level dataset splitting, transfer learning, model training, validation and held-out testing.

## Dataset

The project uses the **RSNA Pneumonia Detection Challenge** dataset, containing **26,684 frontal chest X-ray images** with patient-level pneumonia labels and bounding-box annotations for positive cases.

The preprocessing pipeline includes:

- DICOM to JPG conversion
- Min-max image normalisation
- Resizing to 1024 × 1024
- Positive-class oversampling toward a 45:55 class distribution
- Patient-level 70/15/15 train, validation and test splitting
- Separate dataset preparation for classification and object detection

The dataset itself is not included in this repository.

## Classification Models

Four pretrained CNN architectures were fine-tuned for binary pneumonia classification:

| Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **ResNet18** | **94.5%** | **95.0%** | **95.0%** | **0.945** | **0.983** | **0.976** |
| DenseNet121 | 94.0% | 94.0% | 94.0% | 0.940 | 0.975 | 0.962 |
| ResNet34 | 93.7% | 94.0% | 94.0% | 0.938 | 0.981 | 0.972 |
| EfficientNet-B0 | 93.6% | 94.0% | 94.0% | 0.936 | 0.981 | 0.975 |

**ResNet18 achieved the strongest overall classification performance**, reaching 94.5% accuracy and a ROC-AUC of 0.983.

The results demonstrate that increased architectural complexity did not necessarily translate into improved performance for this task.

## YOLO Classification

YOLOv8 classification variants were also evaluated as an alternative to the conventional CNN architectures.

| Model | Accuracy | Precision | Recall | Macro F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 67.2% | 69.0% | 67.2% | 0.666 | 0.845 | 0.858 |
| YOLOv8s | 69.9% | 75.6% | 69.9% | 0.683 | 0.860 | 0.872 |
| **YOLOv8m** | **77.8%** | **78.6%** | **77.8%** | **0.777** | **0.866** | **0.853** |
| YOLOv8l | 75.1% | 78.1% | 75.1% | 0.751 | 0.856 | 0.858 |

YOLOv8m achieved the strongest classification performance within the YOLO family. However, all YOLO classifiers were substantially outperformed by the CNN architectures, demonstrating that the specialised detection framework did not translate into stronger whole-image classification performance for this task.

### Classification Comparison

![Classification comparison](results/classification_comparison.png)

The comparison highlights the stronger image-level classification performance of ResNet18 compared with the best-performing YOLOv8 classifier.

## Pneumonia Localisation

YOLO object detection models were evaluated for their ability to identify and localise pneumonia-associated regions within chest X-rays.

### YOLOv8 Detection Results

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Mean IoU |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 0.901 | 0.901 | 0.943 | 0.630 | 0.410 |
| YOLOv8s | 0.972 | 0.936 | 0.972 | 0.733 | 0.578 |
| **YOLOv8m** | **0.975** | **0.938** | **0.974** | **0.755** | **0.605** |
| YOLOv8l | 0.957 | 0.939 | 0.970 | 0.740 | 0.542 |

YOLOv8m provided the strongest overall balance, achieving 0.975 precision, 0.938 recall, 0.974 mAP@0.5 and the highest mean IoU among the YOLOv8 variants at 0.605.

### Detection Model Comparison

![Detection model comparison](results/detection_comparison.png)

YOLOv8m achieved the strongest overall detection performance, while YOLOv10m produced stronger localisation under stricter IoU thresholds.

### Example Localisation Results

#### Best-Case Predictions

![Best-case pneumonia detection](results/best_case_detection.png)

Example predictions where the detection models successfully localised pneumonia-associated regions with strong overlap against the ground-truth annotations.

#### Challenging Cases

![Challenging pneumonia detection](results/worst_case_detection.png)

Examples of more challenging cases used during error analysis, including subtle pneumonia regions where localisation performance was less reliable.

### Extended Detection Benchmark

The strongest YOLOv8 detector was subsequently compared with newer YOLO architectures.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Mean IoU |
|---|---:|---:|---:|---:|---:|
| **YOLOv8m** | **0.975** | **0.938** | **0.974** | 0.755 | 0.605 |
| YOLOv9m | 0.960 | 0.931 | 0.964 | 0.717 | 0.562 |
| YOLOv10m | 0.938 | 0.901 | 0.959 | **0.810** | **0.644** |

YOLOv8m remained the strongest model for overall detection reliability, producing the highest precision, recall and mAP@0.5.

YOLOv10m achieved the strongest localisation performance under stricter evaluation, reaching a mAP@0.5:0.95 of 0.810 and the highest mean IoU of 0.644. This demonstrates a trade-off between overall detection sensitivity and tighter bounding-box localisation.

## Technical Pipeline

```text
RSNA DICOM Images
        │
        ▼
DICOM → JPG Conversion
        │
        ▼
Normalisation & Resizing
        │
        ▼
Class Balancing
        │
        ▼
Patient-Level 70/15/15 Split
        │
        ├───────────────────────┐
        ▼                       ▼
 CNN Classification       YOLO Detection
        │                       │
        ▼                       ▼
ResNet / DenseNet /       YOLOv8 / YOLOv9 /
EfficientNet              YOLOv10
        │                       │
        ▼                       ▼
Classification Metrics    Detection Metrics
        │                       │
        └───────────┬───────────┘
                    ▼
            Model Comparison
```

## Repository Structure

```text
pneumonia-detection-deep-learning/
│
├── src/
│   ├── preprocessing.py
│   ├── cnn_training.py
│   ├── cnn_evaluation.py
│   ├── cnn_testing.py
│   ├── yolo_classification.py
│   ├── yolo_classification_testing.py
│   ├── yolo_detection.py
│   ├── yolo_detection_benchmark.py
│   └── yolo_detection_testing.py
│
├── results/
│
├── dissertation/
│
└── README.md
```

## Technologies

**Python · PyTorch · Torchvision · Ultralytics YOLO · OpenCV · pydicom · scikit-learn · pandas · NumPy · Matplotlib**

The project also involved GPU-based model training and experimentation across multiple deep learning architectures.

## Evaluation

Classification performance was evaluated using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- ROC-AUC
- Confusion matrices
- Precision-recall analysis

Detection performance was evaluated using:

- Precision
- Recall
- mAP@0.5
- mAP@0.5:0.95
- Mean IoU

Model checkpoints were selected using validation performance before final evaluation on the held-out test set.

## Key Findings

The experiments showed that relatively lightweight architectures can perform competitively on pneumonia classification. ResNet18 produced the strongest CNN classification results despite being less complex than several alternatives.

The object-detection experiments complement classification by providing spatial localisation of suspected pneumonia regions, demonstrating how classification and detection models can address different aspects of automated chest X-ray analysis.

## Notes on Reproducibility

The original experiments were conducted using GPU compute infrastructure. Paths in the reconstructed scripts reflect the original experimental environment and should be updated before running the project on another system.

The source code in this repository has been reorganised from the dissertation implementation into reusable scripts while preserving the original experimental workflow.

The RSNA dataset and trained model weights are not distributed with this repository due to their size.

## Dissertation

The full MSc dissertation is included in the `dissertation/` directory for additional information about the methodology, experiments, results and discussion.