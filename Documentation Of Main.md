# Combined Recognition System (main.py) - Line-by-Line Explanation

This document provides a detailed explanation of every line in `main.py`.

---

## Table of Contents

1. [Imports and Setup (Lines 1-34)](#imports-and-setup)
2. [Configuration (Lines 36-65)](#configuration)
3. [Emoji Loading (Lines 67-89)](#emoji-loading)
4. [Alpha Overlay Function (Lines 91-126)](#alpha-overlay-function)
5. [Emotion Model Functions (Lines 128-153)](#emotion-model-functions)
6. [Action Model Functions (Lines 155-267)](#action-model-functions)
7. [Drawing Functions (Lines 269-381)](#drawing-functions)
8. [Main Recognition Loop (Lines 383-593)](#main-recognition-loop)

---

## Imports and Setup

### Lines 1-21: Header Comments
```python
"""
COMBINED LIVE EMOTION + ACTION RECOGNITION
==========================================
Combines emotion detection (face-based CNN) and action recognition 
(sequence-based MobileNetV2-GRU) in a single webcam feed.
...
"""
```
**Explanation**: Docstring describing the script's purpose, required models, and keyboard controls.

---

### Lines 23-28: Import Libraries
```python
import os
```
**Explanation**: Import `os` module for file path operations and environment variables.

```python
import cv2
```
**Explanation**: Import OpenCV for webcam capture, image processing, and display.

```python
import numpy as np
```
**Explanation**: Import NumPy for numerical array operations.

```python
import json
```
**Explanation**: Import JSON module for loading configuration files.

```python
import time
```
**Explanation**: Import time module for FPS calculation and prediction intervals.

```python
from collections import deque
```
**Explanation**: Import `deque` (double-ended queue) for efficient frame buffer with fixed size.

---

### Lines 30-31: Suppress TensorFlow Logs
```python
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
```
**Explanation**: Set environment variable to suppress TensorFlow info and warning messages. Level 2 shows only errors.

---

### Lines 33-34: Import TensorFlow
```python
import tensorflow as tf
from tensorflow import keras
```
**Explanation**: Import TensorFlow and Keras for loading and running deep learning models.

---

## Configuration

### Lines 40-43: Emotion Model Configuration
```python
EMOTION_MODEL_PATH = "Emotion Recognition/emotion_model.keras"
```
**Explanation**: Path to the trained emotion detection CNN model.

```python
EMOJI_DIR = "Emotion Recognition/emojis"
```
**Explanation**: Path to folder containing emoji PNG images for each emotion.

```python
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
```
**Explanation**: List of 7 emotion classes in the order the model outputs them. Must match training label order.

---

### Lines 45-49: Action Model Configuration
```python
ACTION_MODEL_PATH = 'Action Recognition/action_model.h5'
```
**Explanation**: Path to the trained action recognition H5 model.

```python
ACTION_CONFIG_PATH = 'Action Recognition/action_config.json'
```
**Explanation**: Path to JSON configuration file containing classes, sequence length, and image size.

```python
ACTION_KERAS_PATH = 'Action Recognition/action_model.keras'
```
**Explanation**: Alternative path for Keras format model.

```python
ACTION_WEIGHTS_PATH = 'Action Recognition/action_weights.h5'
```
**Explanation**: Path to model weights only (most compatible format).

---

### Lines 51-55: Default Action Configuration
```python
DEFAULT_ACTION_CONFIG = {
    'classes': ['PushUps', 'BrushingTeeth', 'Hammering', 'Typing'],
    'sequence_length': 16,
    'img_size': 128
}
```
**Explanation**: Fallback configuration if JSON config file not found. Defines 4 action classes, 16-frame sequences, and 128×128 image size.

---

### Lines 57-61: Display Settings
```python
DISPLAY_WIDTH = 1000
DISPLAY_HEIGHT = 700
```
**Explanation**: Target webcam resolution. Actual resolution depends on camera capabilities.

```python
FONT = cv2.FONT_HERSHEY_SIMPLEX
```
**Explanation**: OpenCV font for drawing text on frames.

```python
EMOJI_SCALE = 0.6
```
**Explanation**: Scale factor for emoji size relative to detected face size.

---

### Lines 63-65: Performance Settings
```python
PREDICTION_INTERVAL = 0.1
```
**Explanation**: Minimum seconds between action predictions. Prevents overloading GPU with too many predictions.

```python
ACTION_CONFIDENCE_THRESHOLD = 0.5
```
**Explanation**: Minimum confidence (50%) to display green color. Below this shows yellow "uncertain" color.

---

## Emoji Loading

### Lines 71-89: load_emojis Function
```python
def load_emojis(dirname):
    """Load emoji images for emotion visualization."""
```
**Explanation**: Function to load emoji PNG images for displaying next to detected emotions.

```python
    names = {
        "Angry": "angry.png",
        "Disgust": "disgust.png",
        ...
    }
```
**Explanation**: Dictionary mapping emotion labels to their PNG filenames.

```python
    emojis = {}
    for label, fname in names.items():
        path = os.path.join(dirname, fname)
        if os.path.isfile(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                emojis[label] = img
    return emojis
```
**Explanation**: Loop through each emotion, load the PNG with alpha channel (`IMREAD_UNCHANGED`), and store in dictionary.

---

## Alpha Overlay Function

### Lines 95-126: overlay_transparent Function
```python
def overlay_transparent(background, overlay, x, y, overlay_size=None):
    """Overlay a transparent image onto a background."""
```
**Explanation**: Function to blend PNG image with transparency onto the video frame.

```python
    if overlay_size is not None:
        overlay = cv2.resize(overlay, overlay_size)
```
**Explanation**: Resize overlay image if size specified.

```python
    h, w = overlay.shape[:2]
    bg_h, bg_w = background.shape[:2]
```
**Explanation**: Get dimensions of overlay and background images.

```python
    if x >= bg_w or y >= bg_h:
        return background
```
**Explanation**: Return unchanged if overlay position is outside frame.

```python
    if x + w > bg_w:
        w = bg_w - x
        overlay = overlay[:, :w]
```
**Explanation**: Clip overlay if it extends past right edge of frame.

```python
    if overlay.shape[2] == 4:
        overlay_img = overlay[..., :3].astype(float)
        mask = overlay[..., 3:] / 255.0
        bg_region = background[y:y+h, x:x+w].astype(float)
        result = bg_region * (1 - mask) + overlay_img * mask
        background[y:y+h, x:x+w] = result.astype(np.uint8)
```
**Explanation**: If overlay has 4 channels (RGBA), extract RGB and alpha. Blend using alpha as mask: `result = background * (1-alpha) + overlay * alpha`.

---

## Emotion Model Functions

### Lines 132-145: load_emotion_model Function
```python
def load_emotion_model():
    """Load the emotion detection model."""
    if not os.path.exists(EMOTION_MODEL_PATH):
        print(f"⚠ Emotion model not found: {EMOTION_MODEL_PATH}")
        return None
```
**Explanation**: Check if model file exists, return None if not found.

```python
    try:
        print(f"Loading emotion model: {EMOTION_MODEL_PATH}")
        model = tf.keras.models.load_model(EMOTION_MODEL_PATH)
        print("✓ Emotion model loaded successfully!")
        return model
    except Exception as e:
        print(f"✗ Failed to load emotion model: {e}")
        return None
```
**Explanation**: Try to load model, handle any errors gracefully.

---

### Lines 147-153: preprocess_face Function
```python
def preprocess_face(gray_roi):
    """Preprocess face ROI for emotion model."""
    resized = cv2.resize(gray_roi, (48, 48))
```
**Explanation**: Resize face region to 48×48 (FER2013 training size).

```python
    arr = resized.astype("float32") / 255.0
```
**Explanation**: Convert to float and normalize to 0-1 range.

```python
    arr = np.expand_dims(arr, -1)   # (48,48,1)
    arr = np.expand_dims(arr, 0)    # (1,48,48,1)
    return arr
```
**Explanation**: Add channel dimension (grayscale) and batch dimension for model input.

---

## Action Model Functions

### Lines 159-174: load_action_config Function
```python
def load_action_config():
    """Load action recognition configuration."""
    config = DEFAULT_ACTION_CONFIG.copy()
```
**Explanation**: Start with default config.

```python
    if os.path.exists(ACTION_CONFIG_PATH):
        try:
            with open(ACTION_CONFIG_PATH, 'r') as f:
                saved_config = json.load(f)
                config.update(saved_config)
```
**Explanation**: If JSON config exists, load and merge with defaults.

---

### Lines 176-216: build_action_model Function
```python
def build_action_model(config):
    """Build the action recognition model architecture."""
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.applications import MobileNetV2
```
**Explanation**: Import Keras components for building the model.

```python
    base = MobileNetV2(
        include_top=False, 
        weights='imagenet',
        input_shape=(img_size, img_size, 3), 
        pooling='avg'
    )
```
**Explanation**: Create MobileNetV2 as feature extractor. Pre-trained on ImageNet, no classification head, global average pooling.

```python
    for layer in base.layers[:-10]:
        layer.trainable = False
```
**Explanation**: Freeze all layers except last 10. Reduces overfitting and speeds up loading.

```python
    inputs = layers.Input((sequence_length, img_size, img_size, 3))
    x = layers.TimeDistributed(base)(inputs)
```
**Explanation**: Input shape for 16 frames. TimeDistributed applies MobileNetV2 to each frame independently.

```python
    x = layers.GRU(128, return_sequences=True, ...)(x)
    x = layers.GRU(64, ...)(x)
```
**Explanation**: Two GRU layers process the sequence of frame features. First returns sequence, second returns single vector.

```python
    x = layers.Dense(64, activation='relu', ...)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.6)(x)
    x = layers.Dense(32, activation='relu', ...)(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
```
**Explanation**: Dense layers with dropout for classification. Softmax output for 4 action classes.

---

### Lines 218-260: load_action_model Function
```python
def load_action_model(config):
    """Load the action recognition model."""
```
**Explanation**: Tries multiple methods to load the model.

```python
    # Try weights first
    if os.path.exists(ACTION_WEIGHTS_PATH):
        model = build_action_model(config)
        model.load_weights(ACTION_WEIGHTS_PATH)
```
**Explanation**: Method 1: Build architecture and load weights (most reliable).

```python
    # Try full model files
    for path, name in model_paths:
        if os.path.exists(path):
            model = build_action_model(config)
            model.load_weights(path)
```
**Explanation**: Method 2: Try H5 or Keras files as weight sources.

```python
            model = keras.models.load_model(path, compile=False)
```
**Explanation**: Method 3: Direct model loading (may fail with TimeDistributed layers).

---

### Lines 262-267: preprocess_action_frame Function
```python
def preprocess_action_frame(frame, img_size):
    """Preprocess a frame for action recognition."""
    frame_resized = cv2.resize(frame, (img_size, img_size))
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_normalized = frame_rgb.astype('float32') / 255.0
    return frame_normalized
```
**Explanation**: Resize to 128×128, convert BGR→RGB (OpenCV uses BGR), normalize to 0-1.

---

## Drawing Functions

### Lines 273-301: draw_emotion_result Function
```python
def draw_emotion_result(frame, x, y, w, h, label, conf, emoji_images):
    """Draw emotion detection result on face."""
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
```
**Explanation**: Draw yellow rectangle around detected face.

```python
    text = f"{label} ({conf:.0%})"
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), (0, 255, 255), -1)
    cv2.putText(frame, text, (x + 5, y - 5), FONT, 0.6, (0, 0, 0), 2)
```
**Explanation**: Draw filled yellow background and black text showing emotion and confidence.

```python
    if label in emoji_images:
        emoji = emoji_images[label]
        ex = x + w + 5
        ey = y
        frame = overlay_transparent(frame, emoji, ex, ey, (ew, eh))
```
**Explanation**: If emoji exists for this emotion, draw it next to the face.

---

### Lines 303-343: draw_action_overlay Function
```python
def draw_action_overlay(frame, class_name, confidence, classes, all_probs, enabled=True):
    """Draw action prediction panel on top-left."""
```
**Explanation**: Draws the action recognition results panel.

```python
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (panel_width, panel_height + 10), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
```
**Explanation**: Create semi-transparent black background (70% opacity).

```python
    cv2.putText(frame, "ACTION RECOGNITION", (20, 35), FONT, 0.6, (255, 165, 0), 2)
```
**Explanation**: Draw orange title.

```python
    for i, (cls, prob) in enumerate(zip(classes, all_probs)):
        bar_width = int(prob * bar_max_width)
        cv2.rectangle(frame, (130, y_offset + i*22 - 12), 
                     (130 + bar_width, y_offset + i*22 - 2), bar_color, -1)
```
**Explanation**: Draw confidence bar for each action class. Width proportional to probability.

---

### Lines 345-381: draw_status_bar Function
```python
def draw_status_bar(frame, buffer_count, sequence_length, fps, emotion_on, action_on):
    """Draw status bar at bottom."""
```
**Explanation**: Draws the bottom status bar with buffer progress, FPS, and toggle states.

```python
    progress = buffer_count / sequence_length
    bar_width = int(progress * 150)
    cv2.rectangle(frame, (10, height - 35), (10 + bar_width, height - 25), (0, 255, 0), -1)
```
**Explanation**: Draw green progress bar showing how full the 16-frame buffer is.

```python
    emotion_status = "ON" if emotion_on else "OFF"
    action_status = "ON" if action_on else "OFF"
    emotion_color = (0, 255, 0) if emotion_on else (0, 0, 255)
```
**Explanation**: Show toggle states with green (ON) or red (OFF) color.

---

## Main Recognition Loop

### Lines 387-432: Initialization
```python
def run_combined_recognition():
    """Main function to run combined emotion + action recognition."""
```
**Explanation**: Main entry point that sets up and runs the recognition system.

```python
    emotion_model = load_emotion_model()
    emotion_enabled = emotion_model is not None
```
**Explanation**: Load emotion model, track if successful.

```python
    emoji_images = {}
    if os.path.isdir(EMOJI_DIR):
        emoji_images = load_emojis(EMOJI_DIR)
```
**Explanation**: Load emoji images if folder exists.

```python
    action_config = load_action_config()
    action_model = load_action_model(action_config)
    action_enabled = action_model is not None
```
**Explanation**: Load action configuration and model.

```python
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
```
**Explanation**: Load Haar Cascade for face detection from OpenCV's built-in data.

---

### Lines 434-466: Webcam and State Setup
```python
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("✗ ERROR: Could not open webcam!")
        return
```
**Explanation**: Open webcam (device 0), exit if failed.

```python
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
```
**Explanation**: Request specific resolution from webcam.

```python
    frame_buffer = deque(maxlen=sequence_length)
```
**Explanation**: Create buffer for 16 frames. `maxlen` automatically removes oldest when full.

```python
    current_action = "Waiting..."
    current_action_conf = 0.0
    current_action_probs = np.zeros(len(action_classes))
```
**Explanation**: Initialize prediction state.

```python
    show_emotion = emotion_enabled
    show_action = action_enabled
```
**Explanation**: Toggle states start as enabled if model loaded.

---

### Lines 468-507: Main Loop - Frame Processing
```python
    while True:
        ret, frame = cap.read()
        if not ret:
            break
```
**Explanation**: Read frame from webcam, exit if failed.

```python
        frame = cv2.flip(frame, 1)
        display_frame = frame.copy()
```
**Explanation**: Mirror flip for natural interaction. Create copy for drawing overlays.

```python
        if show_emotion and emotion_model is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
```
**Explanation**: Convert to grayscale and detect faces using Haar Cascade.

```python
            for (x, y, w, h) in faces:
                pad = int(0.1 * w)
                x1, y1 = max(0, x - pad), max(0, y - pad)
                x2, y2 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
```
**Explanation**: Add 10% padding around face to capture full expression.

```python
                inp = preprocess_face(face_gray)
                preds = emotion_model.predict(inp, verbose=0)[0]
                idx = int(np.argmax(preds))
                emotion_label = EMOTION_LABELS[idx]
                emotion_conf = preds[idx]
```
**Explanation**: Preprocess face, predict emotion, get class with highest probability.

---

### Lines 509-531: Main Loop - Action Recognition
```python
            if action_model is not None:
                processed = preprocess_action_frame(frame, action_img_size)
                frame_buffer.append(processed)
```
**Explanation**: Preprocess current frame and add to buffer.

```python
                if (show_action and 
                    len(frame_buffer) == sequence_length and 
                    current_time - last_action_time >= PREDICTION_INTERVAL):
```
**Explanation**: Only predict when: action is enabled, buffer is full (16 frames), and enough time passed (0.1s).

```python
                    sequence = np.array(list(frame_buffer))
                    sequence = np.expand_dims(sequence, axis=0)
                    predictions = action_model.predict(sequence, verbose=0)
```
**Explanation**: Convert buffer to array, add batch dimension, run prediction.

```python
                    current_action_probs = predictions[0]
                    predicted_idx = np.argmax(current_action_probs)
                    current_action = action_classes[predicted_idx]
                    current_action_conf = current_action_probs[predicted_idx]
```
**Explanation**: Extract probabilities, find best class, update state.

---

### Lines 539-577: Main Loop - Display and Controls
```python
            display_frame = draw_action_overlay(...)
            display_frame = draw_status_bar(...)
            cv2.imshow('Combined Emotion + Action Recognition', display_frame)
```
**Explanation**: Draw all overlays and show the final frame.

```python
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
```
**Explanation**: Wait 1ms for key press. 'q' quits.

```python
            elif key == ord('r'):
                frame_buffer.clear()
                current_action = "Waiting..."
```
**Explanation**: 'r' resets the action frame buffer.

```python
            elif key == ord('e'):
                show_emotion = not show_emotion
```
**Explanation**: 'e' toggles emotion detection.

```python
            elif key == ord('a'):
                show_action = not show_action
```
**Explanation**: 'a' toggles action recognition.

---

### Lines 582-593: Cleanup
```python
    finally:
        cap.release()
        cv2.destroyAllWindows()
```
**Explanation**: Always release webcam and close windows, even if error occurs.

```python
if __name__ == '__main__':
    run_combined_recognition()
```
**Explanation**: Entry point - run main function when script is executed directly.
