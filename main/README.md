# CNN-LSTM Action Recognition System

A high-performance video action recognition system using CNN-LSTM architecture with transfer learning on the UCF-101 dataset.

## 🎯 Project Overview

This project implements a deep learning pipeline for recognizing human actions in videos by combining:
- **CNN (MobileNetV2)** for spatial feature extraction
- **LSTM** for temporal sequence modeling
- **Mixed Precision Training** for 2-3x speedup
- **Optimizer Comparison** (SGD, Adam, Adagrad)

## 🚀 Key Features

✅ **Memory-Efficient Preprocessing**: Batch processing to handle large datasets without OOM errors  
✅ **Mixed Precision (FP16)**: 2-3x faster training on GPU  
✅ **Transfer Learning**: Pretrained MobileNetV2 for better accuracy with less data  
✅ **Comprehensive Metrics**: Accuracy, Top-2 Accuracy, Loss tracking  
✅ **TensorBoard Integration**: Real-time training visualization  
✅ **Automated Callbacks**: Early stopping, learning rate reduction, model checkpointing  

## 📊 Dataset

**UCF-101** - 10 diverse action classes:
- **Daily Actions**: BrushingTeeth, ApplyLipstick, Haircut
- **Sports**: JumpingJack, PushUps, Basketball, TennisSwing, Biking
- **Performance**: PlayingGuitar, Drumming

**Dataset Split**:
- Training: 80%
- Validation: 10%
- Testing: 10%

## 🏗️ Architecture

```
Input Video (16 frames, 224x224x3)
    ↓
MobileNetV2 CNN (TimeDistributed, frozen)
    ↓
Global Average Pooling
    ↓
Batch Normalization
    ↓
LSTM Layer 1 (128 units, return sequences)
    ↓
LSTM Layer 2 (64 units)
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dropout (0.6)
    ↓
Output Layer (10 classes, Softmax)
```

**Total Parameters**: 3,040,030  
**Trainable Parameters**: 779,486  
**Non-trainable Parameters**: 2,260,544  

## ⚙️ Performance Optimizations

| Optimization | Speedup | Impact on Accuracy |
|-------------|---------|-------------------|
| Mixed Precision (FP16) | 2-3x | None |
| Batch Size 16 | 1.5-2x | Improved (better gradients) |
| Batched Preprocessing | Prevents OOM | N/A |

**Training Time** (1000 videos, 10 epochs):
- **Before optimizations**: ~60-80 minutes
- **After optimizations**: ~20-30 minutes ⚡

## 📁 Project Structure

```
action-emotion-recognition/
├── config.yaml                 # Configuration file
├── src/
│   ├── data/
│   │   ├── preprocess_ucf101_batched.py  # Memory-efficient preprocessing
│   │   ├── data_generator.py             # TensorFlow data pipeline
│   │   └── download_datasets.py          # Dataset downloader
│   ├── models/
│   │   ├── cnn_lstm.py                   # Model architecture
│   │   └── model_builder.py              # Model utilities
│   ├── training/
│   │   ├── train.py                      # Training script (with FP16)
│   │   └── optimizers_config.py          # Optimizer configurations
│   └── utils/
│       ├── gpu_setup.py                  # GPU configuration
│       ├── metrics.py                    # Custom metrics
│       └── visualization.py              # Result visualization
├── data/
│   ├── raw/                              # Raw UCF-101 videos
│   └── processed/                        # Preprocessed numpy arrays
├── models/                               # Saved model checkpoints
├── results/                              # Training results & plots
└── logs/                                 # TensorBoard logs
```

## 🔧 Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/action-emotion-recognition.git
cd action-emotion-recognition
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

**Requirements**:
- Python 3.8+
- TensorFlow 2.13+
- OpenCV 4.8+
- NumPy, scikit-learn, matplotlib, PyYAML

### 3. Download UCF-101 Dataset
```bash
python src/data/download_datasets.py
```

## 🎬 Usage

### Step 1: Preprocess Videos (Memory-Efficient)
```bash
python src/data/preprocess_ucf101_batched.py
```

This will:
- Extract 16 frames from each video
- Resize to 224x224
- Normalize to [0, 1]
- Split into train/val/test sets
- Save as numpy arrays

**⏱️ Takes**: ~30-40 minutes for 1000 videos

### Step 2: Train with Different Optimizers

**Adam Optimizer** (Recommended):
```bash
python src/training/train.py --optimizer adam --epochs 10 --batch-size 16
```

**SGD with Momentum**:
```bash
python src/training/train.py --optimizer sgd --epochs 10 --batch-size 16
```

**Adagrad**:
```bash
python src/training/train.py --optimizer adagrad --epochs 10 --batch-size 16
```

### Step 3: Visualize Results
```bash
python src/utils/visualization.py
```

Generates comparison plots for all optimizers.

### Step 4: Monitor with TensorBoard
```bash
tensorboard --logdir logs/
```

Navigate to `http://localhost:6006`

## 📈 Expected Results

| Optimizer | Train Acc | Val Acc | Test Acc | Training Time |
|-----------|-----------|---------|----------|---------------|
| Adam      | ~95%      | ~90%    | ~88%     | ~25 min       |
| SGD       | ~92%      | ~87%    | ~85%     | ~27 min       |
| Adagrad   | ~90%      | ~85%    | ~83%     | ~26 min       |

*Results for 1000 videos, 10 epochs, batch size 16, with mixed precision*

## 🎯 Key Configurations

Edit `config.yaml` to customize:

```yaml
data:
  num_classes: 10          # Number of action classes
  frames_per_clip: 16      # Frames per video sequence
  train_split: 0.80
  val_split: 0.10
  test_split: 0.10

model:
  cnn_backbone: "MobileNetV2"
  lstm_units: [128, 64]
  dropout_rate: 0.6        # Increased to reduce overfitting
  dense_units: 64

training:
  batch_size: 16           # Increased for faster training
  epochs: 10               # Reduced for quick experimentation
```

## 🐛 Troubleshooting

### Out of Memory (OOM) Errors

**During Preprocessing**:
```python
# In preprocess_ucf101_batched.py, reduce batch_size:
batch_size=10  # Default is 30
```

**During Training**:
```yaml
# In config.yaml, reduce batch size:
batch_size: 8  # Default is 16
```

### Slow Training

1. ✅ **Mixed precision already enabled** (2-3x speedup)
2. Increase batch size to 32 if GPU memory allows
3. Reduce number of frames from 16 to 8

### Class Imbalance
```python
# Use class weights in training
from sklearn.utils.class_weight import compute_class_weight
class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
```

## 📊 Model Performance Analysis

### Overfitting Prevention
- ✅ Dropout (0.6)
- ✅ Early Stopping (patience=5)
- ✅ Batch Normalization
- ✅ Data Augmentation (horizontal flip, brightness, contrast)
- ✅ Transfer Learning (frozen CNN)

### Speed Optimizations
- ✅ Mixed Precision (FP16)
- ✅ Larger Batch Size (16)
- ✅ Prefetching (`tf.data.AUTOTUNE`)
- ✅ Batched Preprocessing

## 🎓 Academic Context

**Course Assignment**: Deep Learning for Computer Vision  
**Milestone 1**: CNN-LSTM architecture with optimizer comparison  
**Dataset**: UCF-101 (subset of 10 classes)  
**Evaluation Metrics**: Accuracy, Top-2 Accuracy, Training Time  

## 📝 Citation

```bibtex
@article{soomro2012ucf101,
  title={UCF101: A dataset of 101 human actions classes from videos in the wild},
  author={Soomro, Khurram and Zamir, Amir Roshan and Shah, Mubarak},
  journal={arXiv preprint arXiv:1212.0402},
  year={2012}
}
```

## 📄 License

MIT License - see LICENSE file for details

## 🤝 Contributing

Contributions welcome! Please open an issue or submit a pull request.

## 📧 Contact

For questions or issues, please open a GitHub issue.

---

**⭐ If you find this project helpful, please give it a star!**
