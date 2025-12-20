# Action Recognition Model - Line-by-Line Explanation

This document provides a detailed explanation of every line in `action_recognition_fixed.py`.

---

## Table of Contents

1. [Imports and Setup (Lines 1-40)](#imports-and-setup)
2. [Configuration (Lines 41-57)](#configuration)
3. [Data Loading (Lines 58-94)](#data-loading)
4. [Data Augmentation (Lines 95-145)](#data-augmentation)
5. [Model Building (Lines 147-190)](#model-building)
6. [Training Callbacks (Lines 192-302)](#training-callbacks)
7. [Evaluation (Lines 307-378)](#evaluation)
8. [Model Saving (Lines 380-443)](#model-saving)

---

## Imports and Setup

### Lines 1-4: Header Comments
```python
# Action Recognition Training - FIXED OVERFITTING VERSION
# Multi-GPU Training (2x T4 GPUs)
# Classes: PushUps, Jumping Jacks, Brushing Teeth, Hula Hoop, Lunges
# ✅ Anti-Overfitting: L2 Regularization, Stronger Dropout, Label Smoothing, More Augmentation
```
**Explanation**: Comments describing what this script does - it's an action recognition training script with anti-overfitting techniques.

---

### Lines 6-20: Import Libraries
```python
import os
```
**Explanation**: Import the `os` module for file and directory operations (checking paths, listing files).

```python
import gc
```
**Explanation**: Import `gc` (garbage collector) module to manually free memory during training.

```python
import cv2
```
**Explanation**: Import OpenCV library for video/image processing (reading video files, resizing frames).

```python
import numpy as np
```
**Explanation**: Import NumPy for numerical operations and array manipulation.

```python
import matplotlib.pyplot as plt
```
**Explanation**: Import Matplotlib for creating plots (training curves, visualizations).

```python
import tensorflow as tf
```
**Explanation**: Import TensorFlow - the main deep learning framework.

```python
from tensorflow import keras
```
**Explanation**: Import Keras high-level API from TensorFlow for building neural networks.

```python
from tensorflow.keras import layers, regularizers
```
**Explanation**: Import `layers` for neural network layers and `regularizers` for L2 regularization.

```python
from tensorflow.keras.applications import MobileNetV2
```
**Explanation**: Import MobileNetV2 - a pre-trained CNN model used as feature extractor.

```python
from tensorflow.keras.utils import to_categorical
```
**Explanation**: Import `to_categorical` to convert class labels to one-hot encoded format.

```python
from sklearn.model_selection import train_test_split
```
**Explanation**: Import function to split data into training and testing sets.

```python
from sklearn.metrics import classification_report, confusion_matrix
```
**Explanation**: Import evaluation metrics for model performance analysis.

```python
import seaborn as sns
```
**Explanation**: Import Seaborn for creating beautiful confusion matrix heatmaps.

```python
import json
```
**Explanation**: Import JSON module for saving configuration file.

```python
import time
```
**Explanation**: Import time module to measure training duration.

---

### Line 22: Print TensorFlow Version
```python
print(f"TensorFlow: {tf.__version__}")
```
**Explanation**: Print the installed TensorFlow version for debugging/verification.

---

### Lines 24-38: GPU Setup
```python
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs: {len(gpus)}")
```
**Explanation**: Get list of all available GPUs and print how many were found.

```python
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except:
        pass
```
**Explanation**: Enable memory growth for each GPU. This means TensorFlow won't allocate all GPU memory at once, but will grow as needed. Prevents "out of memory" errors.

```python
if len(gpus) > 1:
    strategy = tf.distribute.MirroredStrategy()
else:
    strategy = tf.distribute.get_strategy()
```
**Explanation**: If multiple GPUs exist, use `MirroredStrategy` for parallel training across GPUs. Otherwise, use the default single-device strategy.

```python
print(f"Replicas: {strategy.num_replicas_in_sync}")
```
**Explanation**: Print how many GPU replicas are being used (1 per GPU).

---

## Configuration

### Lines 41-49: Training Parameters
```python
IMG_SIZE = 128
```
**Explanation**: Each video frame will be resized to 128x128 pixels.

```python
SEQUENCE_LENGTH = 16
```
**Explanation**: Each video will use 16 frames as input sequence.

```python
BATCH_SIZE = 8 * strategy.num_replicas_in_sync
```
**Explanation**: Batch size is 8 per GPU. If 2 GPUs, total batch = 16.

```python
EPOCHS = 30
```
**Explanation**: Maximum number of training epochs (iterations over entire dataset).

```python
DATASET_PATH = '/kaggle/input/ucf101/UCF-101'
```
**Explanation**: Path to the UCF-101 dataset on Kaggle.

```python
CLASSES = ['PushUps', 'BrushingTeeth', 'Hammering', 'Typing']
```
**Explanation**: List of 4 action classes the model will learn to recognize.

```python
print(f"Batch Size: {BATCH_SIZE}")
```
**Explanation**: Print the calculated batch size.

---

### Lines 51-56: Dataset Verification
```python
for cls in CLASSES:
    cls_path = os.path.join(DATASET_PATH, cls)
    if os.path.exists(cls_path):
        videos = [f for f in os.listdir(cls_path) if f.endswith('.avi')]
        print(f"✓ {cls:20s} → {len(videos)} videos")
```
**Explanation**: Loop through each class, check if folder exists, count `.avi` video files, and print the count. This verifies the dataset is properly structured.

---

## Data Loading

### Lines 59-75: Frame Extraction Function
```python
def extract_frames(video_path):
```
**Explanation**: Define function to extract frames from a video file.

```python
    cap = cv2.VideoCapture(video_path)
```
**Explanation**: Open the video file using OpenCV's VideoCapture.

```python
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
```
**Explanation**: Get total number of frames in the video.

```python
    indices = np.linspace(0, total-1, SEQUENCE_LENGTH, dtype=int) if total >= SEQUENCE_LENGTH else list(range(total))
```
**Explanation**: Calculate which frames to extract. If video has enough frames, pick 16 evenly-spaced frames. Otherwise, take all available frames.

```python
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
```
**Explanation**: Loop through selected frame indices, seek to each position, and read the frame.

```python
        if ret:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
```
**Explanation**: If frame was read successfully, resize it to 128x128.

```python
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
```
**Explanation**: Convert from BGR (OpenCV default) to RGB color format.

```python
            frame = frame.astype('float32') / 255.0
```
**Explanation**: Convert to float32 and normalize pixel values from 0-255 to 0-1.

```python
            frames.append(frame)
    cap.release()
```
**Explanation**: Add frame to list and release video file when done.

```python
    while len(frames) < SEQUENCE_LENGTH:
        frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype='float32'))
```
**Explanation**: If video had fewer than 16 frames, pad with black frames (zeros).

```python
    return np.array(frames[:SEQUENCE_LENGTH])
```
**Explanation**: Return exactly 16 frames as NumPy array.

---

### Lines 77-94: Load All Videos
```python
X, y = [], []
```
**Explanation**: Initialize empty lists for features (X) and labels (y).

```python
for i, cls in enumerate(CLASSES):
    cls_path = os.path.join(DATASET_PATH, cls)
```
**Explanation**: Loop through each class with its index. Build path to class folder.

```python
    if not os.path.exists(cls_path):
        continue
```
**Explanation**: Skip if class folder doesn't exist.

```python
    videos = [f for f in os.listdir(cls_path) if f.endswith('.avi')]
    print(f"Loading {len(videos)} from {cls}...")
```
**Explanation**: Get list of videos in class folder and print progress.

```python
    for vid in videos:
        try:
            frames = extract_frames(os.path.join(cls_path, vid))
            X.append(frames)
            y.append(i)
        except:
            pass
```
**Explanation**: For each video, extract frames, add to X, and add class index to y. Skip videos that cause errors.

```python
X = np.array(X)
y = np.array(y)
print(f"\nLoaded: {X.shape}")
```
**Explanation**: Convert lists to NumPy arrays and print final data shape.

---

## Data Augmentation

### Lines 97-98: Train/Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```
**Explanation**: Split data into 80% training, 20% testing. `stratify=y` ensures equal class distribution in both sets. `random_state=42` makes splitting reproducible.

---

### Lines 100-112: Augmentation Function
```python
def augment_sequence(seq):
    aug_seq = seq.copy()
```
**Explanation**: Define augmentation function. Create a copy to avoid modifying original.

```python
    # Random brightness (±30%)
    brightness = np.random.uniform(0.7, 1.3)
    aug_seq = np.clip(aug_seq * brightness, 0, 1)
```
**Explanation**: Randomly adjust brightness between 70% and 130%. Clip values to stay in 0-1 range.

```python
    # Random horizontal flip
    if np.random.random() > 0.5:
        aug_seq = np.flip(aug_seq, axis=2)
```
**Explanation**: 50% chance to flip frames horizontally (mirror effect).

```python
    # Random contrast
    contrast = np.random.uniform(0.8, 1.2)
    mean = np.mean(aug_seq, axis=(1, 2), keepdims=True)
    aug_seq = np.clip((aug_seq - mean) * contrast + mean, 0, 1)
```
**Explanation**: Randomly adjust contrast ±20%. Subtract mean, multiply by contrast factor, add mean back.

```python
    return aug_seq.astype('float32')
```
**Explanation**: Return augmented sequence as float32.

---

### Lines 114-139: Create Augmented Dataset
```python
print("Creating augmented dataset (2x)...")
X_aug_list = [X_train]
y_aug_list = [y_train]
```
**Explanation**: Start with original training data in lists.

```python
for aug_round in range(1):
    print(f"  Augmentation round {aug_round + 1}/1...")
    X_aug = np.array([augment_sequence(seq) for seq in X_train])
    X_aug_list.append(X_aug)
    y_aug_list.append(y_train.copy())
    gc.collect()
```
**Explanation**: Create 1 augmented copy of training data. Apply augmentation to each sequence. Free memory after each round.

```python
X_train = np.concatenate(X_aug_list, axis=0)
y_train = np.concatenate(y_aug_list, axis=0)
```
**Explanation**: Combine original + augmented data into single arrays. Now have 2x the training data.

```python
idx = np.random.permutation(len(X_train))
X_train, y_train = X_train[idx], y_train[idx]
```
**Explanation**: Shuffle training data randomly so original and augmented samples are mixed.

```python
n_train = (len(X_train) // BATCH_SIZE) * BATCH_SIZE
X_train, y_train = X_train[:n_train], y_train[:n_train]
```
**Explanation**: Trim training data to be divisible by batch size. Avoids issues with multi-GPU training.

```python
del X_aug_list, y_aug_list, X, y
gc.collect()
```
**Explanation**: Delete temporary variables and force garbage collection to free memory.

```python
print(f"Train (augmented 3x): {X_train.shape}")
print(f"Test: {X_test.shape}")
```
**Explanation**: Print final shapes of training and test data.

---

### Lines 144-145: One-Hot Encoding
```python
y_train_cat = to_categorical(y_train, len(CLASSES))
y_test_cat = to_categorical(y_test, len(CLASSES))
```
**Explanation**: Convert integer labels (0, 1, 2, 3) to one-hot encoded format. Example: 0 → [1,0,0,0], 1 → [0,1,0,0].

---

## Model Building

### Lines 148-178: Build Model Function
```python
def build_model():
    base = MobileNetV2(include_top=False, weights='imagenet',
                       input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling='avg')
```
**Explanation**: Create MobileNetV2 base model. `include_top=False` removes classification head. `weights='imagenet'` uses pre-trained weights. `pooling='avg'` applies global average pooling.

```python
    for layer in base.layers[:-10]:
        layer.trainable = False
```
**Explanation**: Freeze all layers except last 10. Frozen layers won't be updated during training. This prevents overfitting and speeds up training.

```python
    inputs = layers.Input((SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3))
```
**Explanation**: Define input shape: (16 frames, 128 height, 128 width, 3 RGB channels).

```python
    x = layers.TimeDistributed(base)(inputs)
```
**Explanation**: Apply MobileNetV2 to each frame independently. TimeDistributed wrapper handles the sequence.

```python
    x = layers.GRU(128, return_sequences=True, 
                   kernel_regularizer=regularizers.l2(0.01))(x)
```
**Explanation**: First GRU layer with 128 units. `return_sequences=True` outputs sequence for next GRU. L2 regularization (0.01) prevents overfitting.

```python
    x = layers.Dropout(0.4)(x)
```
**Explanation**: Dropout layer randomly drops 40% of neurons during training. Prevents overfitting.

```python
    x = layers.GRU(64, kernel_regularizer=regularizers.l2(0.01))(x)
```
**Explanation**: Second GRU with 64 units. No `return_sequences` so outputs single vector.

```python
    x = layers.Dropout(0.4)(x)
```
**Explanation**: Another 40% dropout after second GRU.

```python
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
```
**Explanation**: Dense layer with 64 neurons, ReLU activation, and L2 regularization.

```python
    x = layers.BatchNormalization()(x)
```
**Explanation**: Batch normalization normalizes activations, improves training stability.

```python
    x = layers.Dropout(0.6)(x)
```
**Explanation**: Higher dropout (60%) for stronger regularization.

```python
    x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.Dropout(0.5)(x)
```
**Explanation**: Another dense layer (32 units) with 50% dropout.

```python
    outputs = layers.Dense(len(CLASSES), activation='softmax')(x)
```
**Explanation**: Output layer with 4 neurons (one per class). Softmax converts to probabilities.

```python
    return keras.Model(inputs, outputs)
```
**Explanation**: Create and return Keras Model connecting inputs to outputs.

---

### Lines 180-190: Compile Model
```python
with strategy.scope():
    model = build_model()
```
**Explanation**: Build model inside strategy scope for multi-GPU support.

```python
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
```
**Explanation**: Use Adam optimizer with small learning rate (0.0001) for fine-tuning.

```python
        loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
```
**Explanation**: Use categorical crossentropy loss. `label_smoothing=0.1` softens labels (prevents overconfidence). Instead of [1,0,0,0], uses [0.925, 0.025, 0.025, 0.025].

```python
        metrics=['accuracy']
    )
```
**Explanation**: Track accuracy during training.

```python
print("✓ Model created (with anti-overfitting regularization)")
model.summary()
```
**Explanation**: Print confirmation and show model architecture summary.

---

## Training Callbacks

### Lines 193-195: Memory Callback
```python
class MemoryCallback(keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        gc.collect()
```
**Explanation**: Custom callback that runs garbage collection after each epoch to free memory.

---

### Lines 197-229: Training Monitor Callback
```python
class TrainingMonitor(keras.callbacks.Callback):
    """Custom callback to monitor training progress and detect issues"""
    def __init__(self):
        super().__init__()
        self.best_val_acc = 0
        self.no_improve_count = 0
```
**Explanation**: Custom callback to monitor training. Tracks best validation accuracy.

```python
    def on_epoch_end(self, epoch, logs=None):
        val_acc = logs.get('val_accuracy', 0)
        train_acc = logs.get('accuracy', 0)
        val_loss = logs.get('val_loss', 0)
        train_loss = logs.get('loss', 0)
```
**Explanation**: Get all metrics from training logs at end of each epoch.

```python
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.no_improve_count = 0
            print(f"\n🎯 New best val_accuracy: {val_acc:.4f}")
        else:
            self.no_improve_count += 1
```
**Explanation**: Track if validation accuracy improved. Print when new best is achieved.

```python
        acc_gap = val_acc - train_acc
        if acc_gap > 0.2:
            print(f"\n⚠️ Large gap: Val Acc ({val_acc:.4f}) >> Train Acc ({train_acc:.4f})")
            print("   This is normal with augmentation - training data is harder!")
```
**Explanation**: Warn if large gap between validation and training accuracy (common with augmentation).

```python
        if train_loss < 0.01 and val_loss > 0.5:
            print(f"\n⚠️ Possible overfitting: Train Loss very low, Val Loss high")
```
**Explanation**: Warn if training loss is very low but validation loss is high (sign of overfitting).

```python
        lr = float(keras.backend.get_value(self.model.optimizer.learning_rate))
        print(f"   📊 LR: {lr:.2e} | Best Val Acc: {self.best_val_acc:.4f}")
```
**Explanation**: Print current learning rate and best validation accuracy.

---

### Lines 231-279: Define All Callbacks
```python
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'best_action_webcam.keras', 
        monitor='val_accuracy', 
        mode='max',
        save_best_only=True, 
        verbose=1
    ),
```
**Explanation**: Save model when validation accuracy reaches new maximum.

```python
    keras.callbacks.ModelCheckpoint(
        'best_loss_action_webcam.keras', 
        monitor='val_loss', 
        mode='min',
        save_best_only=True, 
        verbose=0
    ),
```
**Explanation**: Save model when validation loss reaches new minimum.

```python
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy', 
        mode='max',
        patience=8,
        restore_best_weights=True,
        verbose=1,
        min_delta=0.001
    ),
```
**Explanation**: Stop training if validation accuracy doesn't improve for 8 epochs. Restore best weights. `min_delta=0.001` means improvement must be at least 0.1%.

```python
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5,
        patience=4,
        verbose=1, 
        min_lr=1e-7,
        min_delta=0.001
    ),
```
**Explanation**: Reduce learning rate by 50% if validation loss doesn't improve for 4 epochs. Minimum LR is 1e-7.

```python
    keras.callbacks.TerminateOnNaN(),
```
**Explanation**: Stop training immediately if NaN (Not a Number) values are detected.

```python
    TrainingMonitor(),
    MemoryCallback()
]
```
**Explanation**: Add custom monitoring and memory management callbacks.

---

### Lines 281-302: Training Execution
```python
print("\n📋 Training Callbacks:")
print("   • ModelCheckpoint (best val_accuracy) → best_action_webcam.keras")
# ... more prints
```
**Explanation**: Print summary of all callbacks being used.

```python
print(f"Training on {strategy.num_replicas_in_sync} GPU(s)")
print(f"Train samples: {len(X_train)}, Batch: {BATCH_SIZE}")
```
**Explanation**: Print GPU count and training data size.

```python
t0 = time.time()
history = model.fit(
    X_train, y_train_cat,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_test, y_test_cat),
    callbacks=callbacks,
    verbose=1
)
train_time = time.time() - t0
```
**Explanation**: Record start time, train model, record total training time. `validation_data` uses test set for validation (not validation_split).

```python
print(f"\n✓ Training complete: {train_time/60:.1f} min")
```
**Explanation**: Print total training time in minutes.

---

## Evaluation

### Lines 307-330: Training Summary
```python
print("\n" + "="*50)
print("📊 TRAINING SUMMARY")
print("="*50)
```
**Explanation**: Print header for training summary section.

```python
actual_epochs = len(history.history['loss'])
if actual_epochs < EPOCHS:
    print(f"⏹️  Early stopping triggered at epoch {actual_epochs}/{EPOCHS}")
else:
    print(f"✓ Completed full {EPOCHS} epochs")
```
**Explanation**: Check if early stopping triggered by comparing actual vs planned epochs.

```python
best_val_acc = max(history.history['val_accuracy'])
best_val_loss = min(history.history['val_loss'])
best_val_acc_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
best_val_loss_epoch = history.history['val_loss'].index(best_val_loss) + 1
```
**Explanation**: Find best validation accuracy and loss, and which epochs they occurred on.

```python
print(f"\n🏆 Best Validation Accuracy: {best_val_acc:.4f} (epoch {best_val_acc_epoch})")
print(f"🏆 Best Validation Loss: {best_val_loss:.4f} (epoch {best_val_loss_epoch})")
```
**Explanation**: Print best metrics with their epoch numbers.

```python
final_lr = float(keras.backend.get_value(model.optimizer.learning_rate))
print(f"📉 Final Learning Rate: {final_lr:.2e}")
```
**Explanation**: Print final learning rate (may have been reduced during training).

---

### Lines 332-353: Model Evaluation
```python
loss, acc = model.evaluate(X_test, y_test_cat, batch_size=BATCH_SIZE)
```
**Explanation**: Evaluate model on test set, get loss and accuracy.

```python
preds = np.argmax(model.predict(X_test, batch_size=BATCH_SIZE), axis=1)
```
**Explanation**: Get predictions for test set. `argmax` converts probabilities to class indices.

```python
print(f"\n🎯 Test Accuracy: {acc:.4f}")
print(f"📉 Test Loss: {loss:.4f}\n")
```
**Explanation**: Print test accuracy and loss.

```python
print("Per-Class Accuracy:")
for i, cls in enumerate(CLASSES):
    cls_mask = y_test == i
    cls_correct = np.sum(preds[cls_mask] == i)
    cls_total = np.sum(cls_mask)
    cls_acc = cls_correct / cls_total if cls_total > 0 else 0
    print(f"   {cls:20s}: {cls_acc:.2%} ({cls_correct}/{cls_total})")
```
**Explanation**: Calculate and print accuracy for each class individually.

```python
print("\n" + "-"*50)
print(classification_report(y_test, preds, target_names=CLASSES))
```
**Explanation**: Print detailed classification report with precision, recall, F1-score.

---

### Lines 355-378: Visualization
```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history['accuracy'], label='Train')
ax1.plot(history.history['val_accuracy'], label='Val')
ax1.set_title('Accuracy')
ax1.legend()
ax1.grid(alpha=0.3)
```
**Explanation**: Create accuracy plot showing training vs validation accuracy over epochs.

```python
ax2.plot(history.history['loss'], label='Train')
ax2.plot(history.history['val_loss'], label='Val')
ax2.set_title('Loss')
ax2.legend()
ax2.grid(alpha=0.3)
plt.savefig('training.png', dpi=150)
plt.show()
```
**Explanation**: Create loss plot and save combined figure as 'training.png'.

```python
cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
plt.title('Confusion Matrix')
plt.ylabel('True')
plt.xlabel('Predicted')
plt.savefig('confusion.png', dpi=150)
plt.show()
```
**Explanation**: Create and save confusion matrix heatmap showing prediction errors.

---

## Model Saving

### Lines 380-419: Save Models
```python
print("\n" + "="*50)
print("💾 SAVING MODELS")
print("="*50)
```
**Explanation**: Print header for saving section.

```python
model.save('final_action_webcam.keras')
print("✓ Saved: final_action_webcam.keras")
```
**Explanation**: Save final model in Keras format (recommended).

```python
config = {
    'classes': CLASSES,
    'sequence_length': SEQUENCE_LENGTH,
    'img_size': IMG_SIZE,
    'test_accuracy': float(acc),
    'test_loss': float(loss),
    'best_val_accuracy': float(best_val_acc),
    'best_val_loss': float(best_val_loss),
    'epochs_completed': actual_epochs,
    'epochs_planned': EPOCHS,
    'early_stopped': actual_epochs < EPOCHS,
    'training_time_minutes': round(train_time/60, 2),
    'final_learning_rate': float(final_lr)
}
with open('action_config_webcam.json', 'w') as f:
    json.dump(config, f, indent=2)
```
**Explanation**: Create configuration dictionary with all training details and save as JSON file.

```python
try:
    model.save('action_model_webcam.h5', save_format='h5')
    print(f"✓ Saved: action_model_webcam.h5")
except Exception as e:
    print(f"⚠️ H5 export failed: {e}")
```
**Explanation**: Try to save in H5 format for older TensorFlow compatibility. Catch error if fails.

```python
try:
    model.save_weights('action_weights_webcam.h5')
    print(f"✓ Saved: action_weights_webcam.h5")
except Exception as e:
    print(f"⚠️ Weights failed: {e}")
```
**Explanation**: Try to save only model weights separately.

---

### Lines 421-443: Final Summary
```python
print("\n" + "="*50)
print("🎉 TRAINING COMPLETE!")
print("="*50)
print(f"""
📊 Results:
   • Test Accuracy: {acc:.4f}
   • Test Loss: {loss:.4f}
   • Training Time: {train_time/60:.1f} min
   • Epochs: {actual_epochs}/{EPOCHS}

📁 Files Saved:
   • final_action_webcam.keras (main model)
   • best_action_webcam.keras (best val_accuracy)
   • best_loss_action_webcam.keras (best val_loss)
   • action_model_webcam.h5 (H5 format)
   • action_config_webcam.json (config)
   • training.png (accuracy/loss plot)
   • confusion.png (confusion matrix)

📥 To use: Download action_model_webcam.keras + action_config_webcam.json
""")
```
**Explanation**: Print comprehensive final summary with all results and saved files.

---

## Quick Reference

### Key Components

| Component | Purpose |
|-----------|---------|
| MobileNetV2 | Pre-trained CNN for feature extraction |
| TimeDistributed | Apply CNN to each frame in sequence |
| GRU | Process temporal sequence of features |
| Dropout | Prevent overfitting by randomly dropping neurons |
| L2 Regularization | Penalize large weights to prevent overfitting |
| Label Smoothing | Prevent model overconfidence |

### Anti-Overfitting Techniques Used

1. **L2 Regularization** (0.01) on GRU and Dense layers
2. **Dropout** (40%-60%) throughout the network
3. **Label Smoothing** (0.1) in loss function
4. **Data Augmentation** (2x training data)
5. **Freezing Layers** (only train top 10 layers of MobileNetV2)
6. **Early Stopping** (patience=8)
7. **Learning Rate Reduction** (factor=0.5, patience=4)

### Output Files

| File | Format | Description |
|------|--------|-------------|
| `final_action_webcam.keras` | Keras | Final trained model |
| `best_action_webcam.keras` | Keras | Best validation accuracy model |
| `best_loss_action_webcam.keras` | Keras | Best validation loss model |
| `action_model_webcam.h5` | H5 | Legacy format model |
| `action_weights_webcam.h5` | H5 | Model weights only |
| `action_config_webcam.json` | JSON | Training configuration |
| `training.png` | PNG | Training curves |
| `confusion.png` | PNG | Confusion matrix |
