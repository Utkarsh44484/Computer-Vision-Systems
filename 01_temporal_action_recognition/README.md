# Temporal Action Recognition with CNN-LSTM

This module implements a hybrid **CNN-LSTM architecture** for video action recognition on the **UCF11 dataset** (11 human action classes).

## Project Overview

Video action recognition requires capturing both spatial appearance features within individual video frames and temporal dynamics across frame sequences. This project combines:
- **Spatial Feature Extractor**: Pretrained ResNet-18 model with its final classification head replaced by an identity mapping to produce 512-dimensional frame feature embeddings.
- **Temporal Sequence Model**: Single-layer LSTM network with a hidden dimension of 256 processing sequential frame embeddings across time.
- **Classification Head**: Linear layer mapping the final hidden state of the LSTM to the 11 action classes.

## Dataset & Preprocessing

- **Dataset**: UCF11 action dataset comprising 11 action categories: `basketball`, `biking`, `diving`, `golf`, `horse_riding`, `soccer`, `swinging`, `tennis`, `trampoline`, `volleyball`, and `walking`.
- **Helper Utilities**: `ucf11_helper.ipynb` parses group-based video folders and splits the dataset into training (1,164 samples), validation (130 samples), and test (306 samples) CSV split maps (`train_map.csv`, `val_map.csv`, `test_map.csv`).
- **Tensor Extraction**: Video frames are subsampled to 16 frames per video, converted to grayscale, resized to 64x64 pixels, normalized, and saved as tensor files (`.pt`/`.csv`).

## Model Configuration & Training

- **Input Dimension**: `(batch_size, 16_frames, 1_channel, 64_height, 64_width)`
- **Batch Size**: 32
- **Learning Rate**: 0.001 (Adam optimizer)
- **Epochs**: 5
- **Loss Function**: Cross-Entropy Loss

## Results

- **Final Test Accuracy**: **45.10%** on the UCF11 test set.
- **Artifacts Saved**:
  - `ucf11_training_metrics.png` (Training & Validation Loss / Accuracy curves)
  - `ucf11_confusion_matrix.png` (Class-wise confusion matrix)
  - `ucf11_correct_prediction.png` & `ucf11_wrong_prediction.png` (Visualization of sample predictions)

## Execution Notes & Path Requirements

- Running `ucf11_helper.ipynb` generates CSV maps in the `output_csv/` directory.
- `temporal_action_recognition.ipynb` processes video frames into `tensor_data/` and trains/evaluates the CNN-LSTM model.
- Keep the `output_csv/` and `tensor_data/` directories accessible at the root directory level when executing the notebooks.
