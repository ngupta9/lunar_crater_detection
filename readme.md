# 🌙 Lunar Crater Detection with YOLOv8

A comprehensive lunar crater detection system using YOLOv8, featuring crater-specific metrics and visualizations for analyzing crater detection performance on Lunar Reconnaissance Orbiter (LRO) NAC images.

![Test Results](pics/test_detections.png)
*Sample detection results: Green circles = Ground Truth, Red boxes = Predictions*

## 📋 Overview

This project implements an automated crater detection pipeline for lunar surface images using YOLOv8 object detection. The system includes specialized evaluation metrics for crater-specific analysis, including diameter accuracy, location precision, and size distribution analysis. The dataset is from Yang et al.'s CraterDANet paper published in IEEE Transactions on Geoscience and Remote Sensing (20 images containing over 20,000 manually annotated craters total).

### Key Features
- 🚀 Automated dataset download and preprocessing from LRO NAC images
- 🎯 YOLOv8 training with crater-optimized configurations
- 📊 Comprehensive evaluation with both standard and crater-specific metrics
- 🖼️ Advanced visualization tools for results analysis
- 📈 Performance tracking for diameter accuracy and location precision

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/lunar-crater-detection.git
cd lunar-crater-detection

# Install required packages
pip install ultralytics opencv-python matplotlib pandas numpy tqdm pyyaml pillow
```

## 📁 Project Structure

```
lunar-crater-detection/
├── crater_utils.py     # Shared utilities and crater-specific metrics
├── preprocess.py       # Dataset download and preparation
├── train.py            # Model training script
├── test.py             # Model evaluation script
├── plots/              # Visualization outputs
└── README.md
```

## 🚀 Quick Start

### 1. Data Preprocessing
Download and prepare the lunar crater dataset:

```bash
python preprocess.py --visualize
```

This will:
- Download the LRO NAC crater dataset from GitHub
- Convert annotations to YOLO format
- Create train/val/test splits (60/20/20)
- Generate dataset configuration file

### 2. Training
Train a YOLOv8 model on the crater dataset:

```bash
python train.py --epochs 300 --batch 2 --model-size n --visualize
```

Training configurations optimized for crater detection:
- Lower IoU threshold (0.2) for overlapping craters
- Enhanced augmentation for illumination variations
- Multi-scale training for various crater sizes

### 3. Testing
Evaluate your trained model:

```bash
python test.py --model runs/crater_detect_*/weights/best.pt --visualize
```

This generates:
- Standard metrics (mAP, precision, recall)
- Crater-specific metrics (diameter accuracy, location error)
- Comprehensive visualization plots
- Detection results on test images

## 📊 Performance Metrics

The system evaluates models using two metric sets:

### Standard YOLOv8 Metrics
- **Precision**: 0.186
- **Recall**: 0.080  
- **mAP@50**: 0.107
- **mAP@50-95**: 0.027

### Crater-Specific Metrics
- **Matching Rate**: 8.0%
- **Diameter Error**: 24.6% ± 11.6%
- **Location Error**: 1.8m ± 1.6m
- **Size Distribution**: 90% medium (10-50px), 8% large (>50px), 2% small (<10px)

![Performance Analysis](pics/test_performance.png)

## 🎯 Key Parameters

### Detection Parameters
- `--conf`: Confidence threshold (default: 0.25)
- `--iou`: IoU threshold for NMS (default: 0.2)
- `--max-det`: Maximum detections per image (default: 1000)

### Training Parameters
- `--epochs`: Number of training epochs
- `--batch`: Batch size (adjust based on GPU memory)
- `--imgsz`: Input image size (default: 640)
- `--model-size`: YOLOv8 variant (n/s/m/l)

## 📈 Training Progress

The model shows steady improvement during training:

![Training Curves](pics/training_results.png)

- Consistent loss reduction across 300 epochs
- Gradual improvement in precision and recall
- Best mAP50 achieved around epoch 250

## 🚧 Known Limitations

- Lower performance on very small craters (<10 pixels)
- Challenges with heavily shadowed regions, varied crater sizes, and overlapping craters
- Small training set (12 total images, although 1,000 craters in each)
- Current mAP scores indicate room for improvement

## 🔬 Dataset Details

- **Source**: LRO NAC (Narrow Angle Camera) images
- **Paper**: Huan Yang, Xinchao Xu, Youqing Ma, Yaming Xu, Shaochuang Liu, "CraterDANet: A Convolutional Neural Network for Small-Scale Crater Detection via Synthetic-to-Real Domain Adaptation," *IEEE Transactions on Geoscience and Remote Sensing*.
- **Resolution**: 0.5 meters per pixel
- **Dataset Split**:
  - Train: 60% of images
  - Validation: 20% of images  
  - Test: 20% of images
- **Total Annotations**: ~20,000 craters

## 🙏 Acknowledgments

- Dataset source: [Lunar Crater Detection Data](https://github.com/yizuifangxiuyh/Lunar_Crater_Detection_Data) from Yang et al., "CraterDANet: A Convolutional Neural Network for Small-Scale Crater Detection via Synthetic-to-Real Domain Adaptation"
- Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- LRO NAC images courtesy of NASA/GSFC/Arizona State University

---
*Advancing lunar science through automated crater detection - one crater at a time.*