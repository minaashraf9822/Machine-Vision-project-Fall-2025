# Project Scripts Documentation

This document provides a detailed explanation of the core scripts used in this project for Action Recognition using a Hybrid CNN-LSTM architecture.

## 1. Model Architecture: `src/models/cnn_lstm.py`

This script defines the **CNN-LSTM** model architecture, which combines Convolutional Neural Networks (CNN) for spatial feature extraction and Long Short-Term Memory (LSTM) networks for temporal sequence modeling.

### Key Components:
-   **Spatial Feature Extractor**: Uses **MobileNetV2** (pre-trained on ImageNet) to extract features from each video frame.
    -   `TimeDistributed` wrapper is used to apply the same CNN to every frame in the sequence.
    -   **Global Average Pooling** reduces the spatial dimensions.
-   **Temporal Processor**: Uses **LSTM layers** to learn patterns over time.
    -   First LSTM layer (128 units) returns sequences.
    -   Second LSTM layer (64 units) returns the final hidden state.
-   **Classifier**: Dense layers with Dropout (for regularization) and a Softmax output layer for class probabilities.

### Main Functions:
-   `build_cnn_lstm_model(...)`: Constructs the Keras model.
    -   **Inputs**: `(num_frames, height, width, channels)`
    -   **Outputs**: Class probabilities.
    -   Allows freezing/unfreezing the CNN backbone.
-   `compile_model(...)`: Compiles the model with an optimizer (Adam, SGD, etc.) and Loss function (`categorical_crossentropy`).

---

## 2. Training Script: `src/training/train_memory_efficient.py`

This script is designed to train the model in a **memory-efficient** manner, specifically optimized for environments with limited resources (like Kaggle Free Tier or consumer GPUs).

### Key Optimizations:
-   **Memory Cleanup**: Implements a custom `MemoryCleanupCallback` to force garbage collection and clear the Keras session after every epoch.
-   **Reduced Logging**: TensorBoard histograms and graph writing are disabled to save memory.
-   **Mixed Precision**: Enables FP16 (mixed float16) training for faster computation and lower memory usage.
-   **Adaptive Batch Size**: Supports small batch sizes (default: 4) to fit in VRAM.

### Usage:
```bash
python src/training/train_memory_efficient.py --optimizer adam --epochs 20 --batch-size 4
```

### Arguments:
-   `--optimizer`: Choose between 'adam', 'sgd', or 'adagrad'.
-   `--epochs`: Number of training epochs.
-   `--batch-size`: Batch size (keep low for memory safety).
-   `--test-mode`: Runs a quick test with a tiny subset of data.

---

## 3. Data Preprocessing: `src/data/preprocess_ucf101_batched.py`

This script handles the preprocessing of the UCF-101 video dataset. It converts raw video files into normalized sequences of frames saved as NumPy arrays.

### Key Features:
-   **Batched Processing**: Processes videos in small batches (e.g., 30 at a time) to prevent Out-Of-Memory (OOM) errors during preprocessing.
-   **Frame Extraction**: Extracts a fixed number of frames (default: 16) evenly spaced from each video.
-   **Normalization**: Resizes frames to 224x224 and normalizes pixel values to `[0, 1]`.
-   **Stratified Split**: Splits data into Train (80%), Validation (10%), and Test (10%) sets while maintaining class distribution.

### Output:
The script saves the processed data to `data/processed/`:
-   `X_train.npy`, `y_train.npy`
-   `X_val.npy`, `y_val.npy`
-   `X_test.npy`, `y_test.npy`
-   `metadata.pkl`: Contains class names and dataset statistics.

### Usage:
```bash
python src/data/preprocess_ucf101_batched.py
```
