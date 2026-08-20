# Vision Transformer from Scratch

This module implements a complete **Vision Transformer (ViT)** architecture from scratch in PyTorch for image classification on the **CIFAR-10** dataset.

## Architecture & Components Implemented

The Vision Transformer model is built without relying on high-level prebuilt ViT libraries. Key components implemented from scratch include:

1. **Patch Embedding Layer**:
   - Divides 32x32 RGB images into 4x4 non-overlapping patches (64 patches per image).
   - Projects each 4x4x3 patch into an embedding space of dimension $D = 128$ using a 2D convolution with stride equal to patch size.
2. **Learnable Class Token (`cls_token`)**:
   - Prepends a trainable token tensor of shape `(1, 1, 128)` to the sequence of patch embeddings.
3. **Learnable Positional Embeddings (`pos_embed`)**:
   - Adds a learnable 1D positional encoding matrix of shape `(1, 65, 128)` to preserve spatial relationships across patches.
4. **Multi-Head Self-Attention (MHSA)**:
   - Projects inputs to Query ($Q$), Key ($K$), and Value ($V$) matrices across $h = 8$ heads.
   - Computes scaled dot-product attention: $\text{Softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$.
   - Concatenates multi-head outputs and applies a linear projection layer.
5. **Transformer Encoder Block**:
   - Pre-LayerNorm architecture with residual connections.
   - Multi-Layer Perceptron (MLP) block with expansion factor of 2, GELU non-linearity, and dropout rate of 0.1.
6. **Classification Head**:
   - LayerNorm followed by a Linear projection layer on the output state of the `cls_token` to output 10 logits.

## Model Configuration & Training

- **Image Size**: 32x32 pixels
- **Patch Size**: 4x4
- **Embedding Dimension**: 128
- **Attention Heads**: 8
- **Transformer Blocks**: 2
- **Batch Size**: 128
- **Learning Rate**: $1 \times 10^{-3}$ (AdamW optimizer, weight decay $1 \times 10^{-4}$)
- **Epochs**: 25
- **Dataset**: CIFAR-10 (10 classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck)

## Results

- **Final Test Accuracy**: **69.94%** on the CIFAR-10 test set.
- **Artifacts Saved**:
  - `vit_training_metrics.png` (Side-by-side training loss and accuracy curves over 25 epochs)
  - `vit_sample_predictions.png` (Visualization of test set sample predictions)
  - `vit_confusion_matrix.png` (Confusion matrix visualization)
  - `vit_patch_filters.png` (Visualization of learned 4x4 patch projection filters)

## Execution Notes

- The notebook uses `torchvision.datasets.CIFAR10` with automatic dataset download configured (`download=True`).
- Standard data augmentations (Random Crop with padding=4, Random Horizontal Flip, and Normalization) are applied during training.
