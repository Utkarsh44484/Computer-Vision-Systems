# Computer Vision Systems

This repository contains implementations of computer vision systems covering video action recognition, Vision Transformer-based image classification, and multi-object tracking. The projects demonstrate deep learning architectures, sequence modeling, custom transformer self-attention mechanisms, and dynamic state estimation algorithms implemented in PyTorch and OpenCV.

---

## Projects

### 1. Temporal Action Recognition with CNN-LSTM

Implement video action recognition on the **UCF11** dataset using a hybrid CNN-LSTM architecture.
- **Feature Extractor**: Pretrained ResNet-18 model producing 512-dimensional spatial representations per frame.
- **Temporal Modeling**: Recurrent LSTM network capturing sequence dynamics across 16 subsampled video frames.
- **Dataset**: UCF11 dataset spanning 11 human action categories (e.g., basketball, biking, diving, golf).

### 2. Vision Transformer from Scratch

Implements a **Vision Transformer (ViT)** built completely from scratch in PyTorch for image classification on **CIFAR-10**.
- **Patch & Positional Embeddings**: Projects 4x4 non-overlapping patches into a 128-dimensional embedding space with learnable 1D positional encodings and a learnable `cls_token`.
- **Multi-Head Self-Attention (MHSA)**: Custom multi-head query-key-value attention mechanism ($h = 8$ heads).
- **Transformer Encoder**: Stack of pre-LayerNorm Transformer blocks with residual connections and GELU MLP layers.

### 3. Tracking-by-Detection with YOLOv8

Implements a multi-object tracking (MOT) pipeline combining deep object detection with classical state estimation and data association.
- **Detection**: Ultralytics YOLOv8 (`yolov8n.pt`) filtering for person detections (`class_id = 0`).
- **State Estimation**: Custom constant-velocity Kalman Filter with 6D state vector $[x, y, w, h, v_x, v_y]^T$.
- **Data Association**: Intersection over Union (IoU) cost matrix matched using the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`).
- **Track Lifecycle**: Finite state machine controlling track states (`tentative` $\rightarrow$ `confirmed` $\rightarrow$ `lost` $\rightarrow$ `deleted`).

#### Tracking Pipeline

```
Video Input
   │
   ▼
YOLOv8 Detection
   │
   ▼
Kalman Prediction
   │
   ▼
IoU Cost Matrix
   │
   ▼
Hungarian Matching
   │
   ▼
Track Management
   │
   ▼
Tracked Output
```

---

## Multi-Object Tracking Output Demos

The rendered output videos displaying bounding box detections, persistent Track IDs, and fading motion trajectories:

### Tracking Result - Training Stream (`train_output.mp4`)
<video src="03_tracking_by_detection/train_output.mp4" controls width="100%"></video>

### Tracking Result - Test Stream (`test_output.mp4`)
<video src="03_tracking_by_detection/test_output.mp4" controls width="100%"></video>

---

## Technologies

- **Language**: Python 3.10+
- **Deep Learning Frameworks**: PyTorch, Torchvision
- **Computer Vision & Video**: OpenCV (`cv2`), ImageIO
- **Object Detection & Tracking**: Ultralytics YOLO (`yolov8n`), SciPy (`scipy.optimize`)
- **Data & Numerical Processing**: NumPy, Pandas, Scikit-Learn
- **Visualization**: Matplotlib, Seaborn, TQDM

---

## Datasets

- **UCF11 Dataset**: Action recognition dataset featuring 11 action classes. Processed via `ucf11_helper.ipynb` into train, validation, and test splits.
- **CIFAR-10**: Benchmark 10-class image dataset (32x32 resolution) downloaded automatically via `torchvision.datasets`.
- **Tracking Video Streams**: Custom video sequences (`tracking_train.avi`, `tracking_test.avi`) evaluated for person tracking.

---

## Results

*The metrics below represent the empirical results recorded directly from notebook execution outputs:*

| System / Task | Model Architecture | Dataset | Performance / Metric |
| :--- | :--- | :--- | :--- |
| **Temporal Action Recognition** | ResNet-18 + LSTM | UCF11 (11 classes) | **45.10% Test Accuracy** (5 epochs) |
| **Vision Transformer** | ViT from Scratch | CIFAR-10 (10 classes) | **69.94% Test Accuracy** (25 epochs) |
| **Multi-Object Tracking** | YOLOv8 + Kalman + Hungarian | Tracking Videos | **Rendered video outputs** (`train_output.mp4`, `test_output.mp4`) |

---

## Repository Structure

```
Computer-Vision-Systems/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── 01_temporal_action_recognition/
│   ├── temporal_action_recognition.ipynb
│   ├── ucf11_helper.ipynb
│   └── README.md
│
├── 02_vision_transformer/
│   ├── vision_transformer_from_scratch.ipynb
│   └── README.md
│
└── 03_tracking_by_detection/
    ├── multi_object_tracking.ipynb
    ├── train_output.mp4
    ├── test_output.mp4
    └── README.md
```

---

## Reproducibility & How to Run

### 1. Environment Setup

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/Utkarsh44484/Computer-Vision-Systems.git
cd Computer-Vision-Systems
pip install -r requirements.txt
```

### 2. Running the Notebooks

Launch Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

Navigate into any project directory to view and run the corresponding notebook:
- **Temporal Action Recognition**: Open `01_temporal_action_recognition/temporal_action_recognition.ipynb`
- **Vision Transformer**: Open `02_vision_transformer/vision_transformer_from_scratch.ipynb`
- **Multi-Object Tracking**: Open `03_tracking_by_detection/multi_object_tracking.ipynb`

> [!NOTE]
> Pre-computed tracking video output demos (`train_output.mp4`, `test_output.mp4`) and visual figures are included directly in the repository for preview. Raw dataset video folders are omitted from Git tracking via `.gitignore`.
