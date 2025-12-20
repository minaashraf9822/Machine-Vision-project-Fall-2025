"""
COMBINED LIVE EMOTION + ACTION RECOGNITION
==========================================
Combines emotion detection (face-based CNN) and action recognition 
(sequence-based MobileNetV2-GRU) in a single webcam feed.

Models required:
    - Emotion: best_cnn_fer2013.keras
    - Action:  action_model_webcam.h5 (or action_weights_webcam.h5)

Optional:
    - emojis/ folder with emotion PNG files
    - action_config_webcam.json

Controls:
    - Press 'q' to quit
    - Press 'r' to reset action frame buffer
    - Press 's' to save screenshot
    - Press 'e' to toggle emotion display
    - Press 'a' to toggle action display
"""

import os
import cv2
import numpy as np
import json
import time
from collections import deque

# Suppress TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras

# =============================================================================
# CONFIGURATION
# =============================================================================

# --- Emotion Model ---
EMOTION_MODEL_PATH = "Emotion Recognition/emotion_model.keras"
EMOJI_DIR = "Emotion Recognition/emojis"
EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# --- Action Model ---
ACTION_MODEL_PATH = 'Action Recognition/action_model.h5'
ACTION_CONFIG_PATH = 'Action Recognition/action_config.json'
ACTION_KERAS_PATH = 'Action Recognition/action_model.keras'
ACTION_WEIGHTS_PATH = 'Action Recognition/action_weights.h5'

DEFAULT_ACTION_CONFIG = {
    'classes': ['PushUps', 'BrushingTeeth', 'Hammering', 'Typing'],
    'sequence_length': 16,
    'img_size': 128
}

# --- Display Settings ---
DISPLAY_WIDTH = 1000
DISPLAY_HEIGHT = 700
FONT = cv2.FONT_HERSHEY_SIMPLEX
EMOJI_SCALE = 0.6

# --- Performance Settings ---
PREDICTION_INTERVAL = 0.1  # Seconds between action predictions
ACTION_CONFIDENCE_THRESHOLD = 0.5

# =============================================================================
# EMOJI LOADING
# =============================================================================

def load_emojis(dirname):
    """Load emoji images for emotion visualization."""
    names = {
        "Angry": "angry.png",
        "Disgust": "disgust.png",
        "Fear": "fear.png",
        "Happy": "happy.png",
        "Sad": "sad.png",
        "Surprise": "surprise.png",
        "Neutral": "neutral.png",
    }
    emojis = {}
    for label, fname in names.items():
        path = os.path.join(dirname, fname)
        if os.path.isfile(path):
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if img is not None:
                emojis[label] = img
    return emojis

# =============================================================================
# ALPHA OVERLAY FOR EMOJIS
# =============================================================================

def overlay_transparent(background, overlay, x, y, overlay_size=None):
    """Overlay a transparent image onto a background."""
    if overlay is None:
        return background

    if overlay_size is not None:
        overlay = cv2.resize(overlay, overlay_size)

    h, w = overlay.shape[:2]
    bg_h, bg_w = background.shape[:2]

    if x >= bg_w or y >= bg_h:
        return background

    if x + w > bg_w:
        w = bg_w - x
        overlay = overlay[:, :w]

    if y + h > bg_h:
        h = bg_h - y
        overlay = overlay[:h]

    if overlay.shape[2] == 4:
        overlay_img = overlay[..., :3].astype(float)
        mask = overlay[..., 3:] / 255.0
        bg_region = background[y:y+h, x:x+w].astype(float)
        result = bg_region * (1 - mask) + overlay_img * mask
        background[y:y+h, x:x+w] = result.astype(np.uint8)
    else:
        background[y:y+h, x:x+w] = overlay

    return background

# =============================================================================
# EMOTION MODEL FUNCTIONS
# =============================================================================

def load_emotion_model():
    """Load the emotion detection model."""
    if not os.path.exists(EMOTION_MODEL_PATH):
        print(f"⚠ Emotion model not found: {EMOTION_MODEL_PATH}")
        return None
    
    try:
        print(f"Loading emotion model: {EMOTION_MODEL_PATH}")
        model = tf.keras.models.load_model(EMOTION_MODEL_PATH)
        print("✓ Emotion model loaded successfully!")
        return model
    except Exception as e:
        print(f"✗ Failed to load emotion model: {e}")
        return None

def preprocess_face(gray_roi):
    """Preprocess face ROI for emotion model."""
    resized = cv2.resize(gray_roi, (48, 48))
    arr = resized.astype("float32") / 255.0
    arr = np.expand_dims(arr, -1)   # (48,48,1)
    arr = np.expand_dims(arr, 0)    # (1,48,48,1)
    return arr

# =============================================================================
# ACTION MODEL FUNCTIONS
# =============================================================================

def load_action_config():
    """Load action recognition configuration."""
    config = DEFAULT_ACTION_CONFIG.copy()
    
    if os.path.exists(ACTION_CONFIG_PATH):
        try:
            with open(ACTION_CONFIG_PATH, 'r') as f:
                saved_config = json.load(f)
                config.update(saved_config)
                print(f"✓ Loaded action config from {ACTION_CONFIG_PATH}")
        except Exception as e:
            print(f"⚠ Could not load action config: {e}")
    else:
        print(f"⚠ Action config not found, using defaults")
    
    return config

def build_action_model(config):
    """Build the action recognition model architecture."""
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.applications import MobileNetV2
    
    img_size = config['img_size']
    sequence_length = config['sequence_length']
    num_classes = len(config['classes'])
    
    base = MobileNetV2(
        include_top=False, 
        weights='imagenet',
        input_shape=(img_size, img_size, 3), 
        pooling='avg'
    )
    
    for layer in base.layers[:-10]:
        layer.trainable = False
    
    inputs = layers.Input((sequence_length, img_size, img_size, 3))
    x = layers.TimeDistributed(base)(inputs)
    
    x = layers.GRU(128, return_sequences=True, 
                   dropout=0.4, 
                   recurrent_dropout=0.2,
                   kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.GRU(64, 
                   dropout=0.4, 
                   recurrent_dropout=0.2,
                   kernel_regularizer=regularizers.l2(0.01))(x)
    
    x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.6)(x)
    
    x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return keras.Model(inputs, outputs)

def load_action_model(config):
    """Load the action recognition model."""
    
    # Try weights first
    if os.path.exists(ACTION_WEIGHTS_PATH):
        try:
            print(f"Building action model architecture...")
            model = build_action_model(config)
            print(f"Loading action weights from {ACTION_WEIGHTS_PATH}...")
            model.load_weights(ACTION_WEIGHTS_PATH)
            print(f"✓ Action model loaded (rebuilt + weights)")
            return model
        except Exception as e:
            print(f"✗ Weight loading failed: {e}")
    
    # Try full model files
    model_paths = [
        (ACTION_MODEL_PATH, "H5"),
        (ACTION_KERAS_PATH, "Keras"),
    ]
    
    for path, name in model_paths:
        if os.path.exists(path):
            try:
                print(f"Building action model architecture...")
                model = build_action_model(config)
                print(f"Loading weights from {path}...")
                model.load_weights(path)
                print(f"✓ Action model loaded (rebuilt + {name})")
                return model
            except Exception as e:
                print(f"✗ Rebuilt + {name} failed: {e}")
            
            try:
                print(f"Trying direct load from {path}...")
                model = keras.models.load_model(path, compile=False)
                print(f"✓ Action model loaded ({name})")
                return model
            except Exception as e:
                print(f"✗ Direct {name} load failed: {e}")
    
    print(f"⚠ Action model not found")
    return None

def preprocess_action_frame(frame, img_size):
    """Preprocess a frame for action recognition."""
    frame_resized = cv2.resize(frame, (img_size, img_size))
    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_normalized = frame_rgb.astype('float32') / 255.0
    return frame_normalized

# =============================================================================
# DRAWING FUNCTIONS
# =============================================================================

def draw_emotion_result(frame, x, y, w, h, label, conf, emoji_images):
    """Draw emotion detection result on face."""
    # Draw face rectangle
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
    
    # Draw label above face
    text = f"{label} ({conf:.0%})"
    (text_w, text_h), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    cv2.rectangle(frame, (x, y - text_h - 10), (x + text_w + 10, y), (0, 255, 255), -1)
    cv2.putText(frame, text, (x + 5, y - 5), FONT, 0.6, (0, 0, 0), 2)
    
    # Draw emoji next to face
    if label in emoji_images:
        emoji = emoji_images[label]
        ew = int(w * EMOJI_SCALE)
        aspect = emoji.shape[1] / emoji.shape[0]
        eh = int(ew / aspect)
        ex = x + w + 5
        ey = y
        
        if ex + ew > frame.shape[1]:
            ex = x - ew - 5
        
        try:
            frame = overlay_transparent(frame, emoji, ex, ey, (ew, eh))
        except:
            pass
    
    return frame

def draw_action_overlay(frame, class_name, confidence, classes, all_probs, enabled=True):
    """Draw action prediction panel on top-left."""
    if not enabled:
        return frame
    
    # Background panel
    panel_width = 300
    panel_height = 30 + len(classes) * 25
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (panel_width, panel_height + 10), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Title
    cv2.putText(frame, "ACTION RECOGNITION", (20, 35), FONT, 0.6, (255, 165, 0), 2)
    
    # Main prediction
    if confidence >= ACTION_CONFIDENCE_THRESHOLD:
        color = (0, 255, 0)
    else:
        color = (0, 255, 255)
    
    cv2.putText(frame, f"{class_name}: {confidence:.0%}", (20, 60), FONT, 0.55, color, 2)
    
    # Confidence bars
    y_offset = 85
    bar_max_width = 150
    
    for i, (cls, prob) in enumerate(zip(classes, all_probs)):
        bar_width = int(prob * bar_max_width)
        is_predicted = (cls == class_name)
        
        name_color = (0, 255, 0) if is_predicted else (180, 180, 180)
        cv2.putText(frame, f"{cls[:12]:12s}", (20, y_offset + i*22), FONT, 0.4, name_color, 1)
        
        bar_color = (0, 255, 0) if is_predicted else (80, 80, 80)
        cv2.rectangle(frame, (130, y_offset + i*22 - 12), 
                     (130 + bar_width, y_offset + i*22 - 2), bar_color, -1)
        cv2.rectangle(frame, (130, y_offset + i*22 - 12), 
                     (130 + bar_max_width, y_offset + i*22 - 2), (60, 60, 60), 1)
    
    return frame

def draw_status_bar(frame, buffer_count, sequence_length, fps, emotion_on, action_on):
    """Draw status bar at bottom."""
    height, width = frame.shape[:2]
    
    # Background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, height - 45), (width, height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Action buffer progress
    if action_on:
        progress = buffer_count / sequence_length
        bar_width = int(progress * 150)
        cv2.rectangle(frame, (10, height - 35), (10 + bar_width, height - 25), (0, 255, 0), -1)
        cv2.rectangle(frame, (10, height - 35), (160, height - 25), (255, 255, 255), 1)
        cv2.putText(frame, f"Buffer: {buffer_count}/{sequence_length}", 
                    (170, height - 25), FONT, 0.4, (255, 255, 255), 1)
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (300, height - 25), FONT, 0.45, (255, 255, 255), 1)
    
    # Toggle status
    emotion_status = "ON" if emotion_on else "OFF"
    action_status = "ON" if action_on else "OFF"
    emotion_color = (0, 255, 0) if emotion_on else (0, 0, 255)
    action_color = (0, 255, 0) if action_on else (0, 0, 255)
    
    cv2.putText(frame, f"Emotion(E):", (400, height - 25), FONT, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, emotion_status, (495, height - 25), FONT, 0.45, emotion_color, 2)
    cv2.putText(frame, f"Action(A):", (550, height - 25), FONT, 0.4, (200, 200, 200), 1)
    cv2.putText(frame, action_status, (635, height - 25), FONT, 0.45, action_color, 2)
    
    # Controls
    cv2.putText(frame, "Q:Quit R:Reset S:Screenshot", (width - 250, height - 25), 
                FONT, 0.35, (150, 150, 150), 1)
    
    return frame

# =============================================================================
# MAIN COMBINED RECOGNITION
# =============================================================================

def run_combined_recognition():
    """Main function to run combined emotion + action recognition."""
    
    print("\n" + "="*65)
    print("  COMBINED EMOTION + ACTION RECOGNITION SYSTEM")
    print("="*65)
    
    # --- Load Emotion Model ---
    emotion_model = load_emotion_model()
    emotion_enabled = emotion_model is not None
    
    # --- Load Emojis ---
    emoji_images = {}
    if os.path.isdir(EMOJI_DIR):
        emoji_images = load_emojis(EMOJI_DIR)
        print(f"✓ Loaded emojis: {list(emoji_images.keys())}")
    else:
        print("⚠ Emoji folder not found — continuing without emojis")
    
    # --- Load Action Model ---
    action_config = load_action_config()
    action_model = load_action_model(action_config)
    action_enabled = action_model is not None
    
    action_classes = action_config['classes']
    sequence_length = action_config['sequence_length']
    action_img_size = action_config['img_size']
    
    # --- Face Detector ---
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    
    # --- Summary ---
    print(f"\n" + "-"*40)
    print("Configuration Summary:")
    print(f"  Emotion Detection: {'✓ Enabled' if emotion_enabled else '✗ Disabled'}")
    print(f"  Action Recognition: {'✓ Enabled' if action_enabled else '✗ Disabled'}")
    if action_enabled:
        print(f"    Classes: {action_classes}")
        print(f"    Sequence: {sequence_length} frames @ {action_img_size}x{action_img_size}")
    print("-"*40)
    
    if not emotion_enabled and not action_enabled:
        print("\n✗ ERROR: No models loaded! Please check model files.")
        return
    
    # --- Initialize Webcam ---
    print("\nInitializing webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("✗ ERROR: Could not open webcam!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, DISPLAY_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DISPLAY_HEIGHT)
    print("✓ Webcam initialized")
    
    print(f"\n" + "="*65)
    print("  Starting live prediction... Press 'q' to quit")
    print("="*65 + "\n")
    
    # --- State Variables ---
    frame_buffer = deque(maxlen=sequence_length)
    
    # Timing
    last_action_time = 0
    fps_counter = 0
    fps_start_time = time.time()
    current_fps = 0
    
    # Current predictions
    current_action = "Waiting..."
    current_action_conf = 0.0
    current_action_probs = np.zeros(len(action_classes))
    
    # Toggle states
    show_emotion = emotion_enabled
    show_action = action_enabled
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            display_frame = frame.copy()
            
            # --- Emotion Detection ---
            if show_emotion and emotion_model is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                
                for (x, y, w, h) in faces:
                    # Add padding
                    pad = int(0.1 * w)
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(frame.shape[1], x + w + pad)
                    y2 = min(frame.shape[0], y + h + pad)
                    
                    face_gray = gray[y1:y2, x1:x2]
                    if face_gray.size == 0:
                        continue
                    
                    # Predict emotion
                    inp = preprocess_face(face_gray)
                    preds = emotion_model.predict(inp, verbose=0)[0]
                    idx = int(np.argmax(preds))
                    emotion_label = EMOTION_LABELS[idx]
                    emotion_conf = preds[idx]
                    
                    # Draw result
                    display_frame = draw_emotion_result(
                        display_frame, x1, y1, x2-x1, y2-y1,
                        emotion_label, emotion_conf, emoji_images
                    )
            
            # --- Action Recognition ---
            if action_model is not None:
                processed = preprocess_action_frame(frame, action_img_size)
                frame_buffer.append(processed)
                
                current_time = time.time()
                if (show_action and 
                    len(frame_buffer) == sequence_length and 
                    current_time - last_action_time >= PREDICTION_INTERVAL):
                    
                    sequence = np.array(list(frame_buffer))
                    sequence = np.expand_dims(sequence, axis=0)
                    
                    try:
                        predictions = action_model.predict(sequence, verbose=0)
                        current_action_probs = predictions[0]
                        predicted_idx = np.argmax(current_action_probs)
                        current_action = action_classes[predicted_idx]
                        current_action_conf = current_action_probs[predicted_idx]
                    except Exception as e:
                        print(f"Action prediction error: {e}")
                    
                    last_action_time = current_time
            
            # --- Draw Action Overlay ---
            display_frame = draw_action_overlay(
                display_frame, current_action, current_action_conf,
                action_classes, current_action_probs, show_action
            )
            
            # --- Calculate FPS ---
            fps_counter += 1
            if time.time() - fps_start_time >= 1.0:
                current_fps = fps_counter
                fps_counter = 0
                fps_start_time = time.time()
            
            # --- Draw Status Bar ---
            display_frame = draw_status_bar(
                display_frame, len(frame_buffer), sequence_length,
                current_fps, show_emotion, show_action
            )
            
            # --- Show Frame ---
            cv2.imshow('Combined Emotion + Action Recognition', display_frame)
            
            # --- Handle Key Presses ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q') or key == 27:  # q, Q, or ESC
                print("\nQuitting...")
                break
            elif key == ord('r'):
                frame_buffer.clear()
                current_action = "Waiting..."
                current_action_conf = 0.0
                current_action_probs = np.zeros(len(action_classes))
                print("✓ Frame buffer reset")
            elif key == ord('s'):
                filename = f"combined_screenshot_{int(time.time())}.png"
                cv2.imwrite(filename, display_frame)
                print(f"✓ Screenshot saved: {filename}")
            elif key == ord('e'):
                if emotion_model is not None:
                    show_emotion = not show_emotion
                    print(f"✓ Emotion display: {'ON' if show_emotion else 'OFF'}")
            elif key == ord('a'):
                if action_model is not None:
                    show_action = not show_action
                    print(f"✓ Action display: {'ON' if show_action else 'OFF'}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Webcam released")
        print("="*65)

# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    run_combined_recognition()
