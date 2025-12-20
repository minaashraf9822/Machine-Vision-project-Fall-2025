# Combined Emotion + Action Recognition System

Real-time webcam application that combines **emotion detection** and **action recognition** in a single live feed.

---

## Features

| Feature | Description |
|---------|-------------|
| **Emotion Detection** | CNN model detects 7 emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral) on faces |
| **Action Recognition** | MobileNetV2-GRU model classifies 4 actions (PushUps, BrushingTeeth, Hammering, Typing) |
| **Real-time Display** | Both results shown simultaneously on webcam feed |
| **Toggle Controls** | Enable/disable each model independently |

---

## Project Structure

```
Gzar Milestone 2/
├── main.py                              # Main script (run this)
├── README.md                            # This file
├── Emotion Recognition/
│   ├── emotion_model.keras              # Trained emotion CNN model
│   ├── Emotion Recognition Notebook.ipynb
│   ├── Documentation Of Notebook.md    # Line-by-line explanation
│   └── emojis/                          # Optional emoji images
└── Action Recognition/
    ├── action_model.h5                  # Trained action model
    ├── action_config.json               # Configuration file
    ├── Documentation Of Notebook.md    # Line-by-line explanation
    ├── confusion.png                    # Training results
    └── training.png                     # Training curves
```

---

## Requirements

```bash
pip install tensorflow opencv-python numpy
```

---

## Usage

```bash
python main.py
```

---

## Controls

| Key | Action |
|-----|--------|
| `Q` | Quit application |
| `R` | Reset action frame buffer |
| `S` | Save screenshot |
| `E` | Toggle emotion detection ON/OFF |
| `A` | Toggle action recognition ON/OFF |

---

## How It Works

### Emotion Detection
1. **Face Detection**: Haar Cascade detects faces in each frame
2. **Preprocessing**: Face region converted to 48x48 grayscale
3. **Prediction**: CNN model classifies into 7 emotion categories
4. **Display**: Yellow box around face with emotion label + optional emoji

### Action Recognition
1. **Frame Buffer**: Collects 16 consecutive frames (sliding window)
2. **Preprocessing**: Each frame resized to 128x128 RGB, normalized
3. **Prediction**: MobileNetV2 extracts features, GRU processes sequence
4. **Display**: Top-left panel shows action with confidence bars

---

## Configuration

Edit these variables in `main.py` to customize:

```python
# Display Settings
DISPLAY_WIDTH = 1000
DISPLAY_HEIGHT = 700

# Performance Settings
PREDICTION_INTERVAL = 0.1  # Seconds between action predictions
ACTION_CONFIDENCE_THRESHOLD = 0.5  # Minimum confidence to show green
```

---

## Models

### Emotion Model
- **Architecture**: Custom CNN with 3 conv blocks + dense layers
- **Input**: 48×48 grayscale face image
- **Output**: 7 emotion probabilities
- **Dataset**: FER2013 (28,709 training images)
- **Accuracy**: ~67% validation accuracy

### Action Model
- **Architecture**: MobileNetV2 (feature extractor) + GRU (sequence modeling)
- **Input**: 16 frames × 128×128 RGB
- **Output**: 4 action probabilities
- **Dataset**: UCF-101 subset
- **Accuracy**: See confusion.png for per-class performance

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Webcam not found | Check camera permissions, close other apps using camera |
| Model not loading | Verify model files exist in correct folders |
| Low FPS | Increase `PREDICTION_INTERVAL`, reduce display resolution |
| Action stuck on "Waiting..." | Need 16 frames to fill buffer before first prediction |
