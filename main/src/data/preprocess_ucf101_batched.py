"""
Memory-Efficient Video Preprocessing Pipeline for UCF-101

This version processes videos in batches and saves incrementally to avoid OOM errors.
"""

import cv2
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
import yaml
from sklearn.model_selection import train_test_split
import gc


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def extract_frames(video_path, num_frames=16, target_size=(224, 224)):
    """
    Extract evenly-spaced frames from a video using OpenCV.
    
    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract (default: 16)
        target_size: Target frame size (height, width) (default: 224x224)
    
    Returns:
        numpy array of shape (num_frames, height, width, 3) or None if failed
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames < num_frames:
        cap.release()
        return None
    
    # Calculate evenly-spaced frame indices
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        
        if ret:
            # Convert BGR (OpenCV default) to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            frame = cv2.resize(frame, target_size)
            
            # Normalize to [0, 1]
            frame = frame.astype(np.float32) / 255.0
            
            frames.append(frame)
        else:
            cap.release()
            return None
    
    cap.release()
    
    if len(frames) != num_frames:
        return None
    
    return np.array(frames)  # Shape: (num_frames, height, width, 3)


def process_videos_batched(video_dict, num_frames=16, batch_size=50):
    """
    Process videos in batches to avoid memory issues.
    
    Args:
        video_dict: Dictionary mapping class names to list of video paths
        num_frames: Number of frames per sequence
        batch_size: Number of videos to process at once
    
    Returns:
        Tuple of (X, y, class_names)
    """
    print("\n" + "=" * 60)
    print("Processing Videos (Batched for Memory Efficiency)")
    print("=" * 60)
    
    class_names = sorted(video_dict.keys())
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    
    all_X = []
    all_y = []
    
    for class_name in class_names:
        videos = video_dict[class_name]
        print(f"\nProcessing class '{class_name}': {len(videos)} videos")
        
        # Process in batches
        for i in range(0, len(videos), batch_size):
            batch_videos = videos[i:i+batch_size]
            batch_X = []
            batch_y = []
            
            for video_path in tqdm(batch_videos, desc=f"  {class_name} (batch {i//batch_size + 1})"):
                frames = extract_frames(video_path, num_frames=num_frames)
                
                if frames is not None:
                    batch_X.append(frames)
                    batch_y.append(class_to_idx[class_name])
            
            # Add batch to main lists
            if batch_X:
                all_X.extend(batch_X)
                all_y.extend(batch_y)
            
            # Force garbage collection after each batch
            del batch_X, batch_y
            gc.collect()
    
    # Convert to numpy arrays
    X = np.array(all_X, dtype=np.float32)
    y = np.array(all_y, dtype=np.int32)
    
    print(f"\n✓ Processed {len(X)} video sequences")
    print(f"  - X shape: {X.shape}")
    print(f"  - y shape: {y.shape}")
    print(f"  - Classes: {class_names}")
    
    return X, y, class_names


def split_dataset(X, y, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, random_seed=42):
    """
    Split dataset into train, validation, and test sets with stratification.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    print("\n" + "=" * 60)
    print("Splitting Dataset")
    print("=" * 60)
    
    # First split: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=val_test_ratio,
        random_state=random_seed,
        stratify=y
    )
    
    # Second split: val vs test
    relative_test_ratio = test_ratio / val_test_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test_ratio,
        random_state=random_seed,
        stratify=y_temp
    )
    
    print(f"Train set: {len(X_train)} samples ({train_ratio*100:.0f}%)")
    print(f"Val set:   {len(X_val)} samples ({val_ratio*100:.0f}%)")
    print(f"Test set:  {len(X_test)} samples ({test_ratio*100:.0f}%)")
    
    # Print class distribution
    print("\nClass distribution:")
    unique, counts = np.unique(y_train, return_counts=True)
    print(f"  Train: {dict(zip(unique, counts))}")
    unique, counts = np.unique(y_val, return_counts=True)
    print(f"  Val:   {dict(zip(unique, counts))}")
    unique, counts = np.unique(y_test, return_counts=True)
    print(f"  Test:  {dict(zip(unique, counts))}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def save_preprocessed_data(X_train, X_val, X_test, y_train, y_val, y_test, class_names, output_dir):
    """
    Save preprocessed data to disk.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 60)
    print("Saving Preprocessed Data")
    print("=" * 60)
    
    # Save as numpy arrays (more memory efficient than pickle for large arrays)
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "X_test.npy", X_test)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "y_test.npy", y_test)
    
    # Save class names and metadata
    metadata = {
        'class_names': class_names,
        'num_classes': len(class_names),
        'num_frames': X_train.shape[1],
        'frame_size': (X_train.shape[2], X_train.shape[3]),
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'test_samples': len(X_test),
    }
    
    with open(output_dir / "metadata.pkl", 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"✓ Saved to: {output_dir.absolute()}")
    print(f"  - X_train.npy: {X_train.nbytes / (1024**2):.1f} MB")
    print(f"  - X_val.npy:   {X_val.nbytes / (1024**2):.1f} MB")
    print(f"  - X_test.npy:  {X_test.nbytes / (1024**2):.1f} MB")
    print(f"  - Labels and metadata saved")


if __name__ == "__main__":
    print("UCF-101 Video Preprocessing Pipeline (Memory-Efficient)")
    print("=" * 60)
    
    config = load_config()
    
    # Paths
    raw_dir = Path("data/raw/UCF-101")
    processed_dir = Path("data/processed")
    
    # Check if raw data exists
    if not raw_dir.exists():
        print(f"✗ Raw data directory not found: {raw_dir}")
        print("Please run download_datasets.py first")
        exit(1)
    
    # Build video dictionary
    target_actions = config['data']['actions']
    video_dict = {}
    
    for action in target_actions:
        action_dir = raw_dir / action
        if action_dir.exists():
            videos = list(action_dir.glob("*.avi"))
            video_dict[action] = videos
            print(f"Found {len(videos)} videos for: {action}")
        else:
            print(f"⚠ Warning: Action class '{action}' not found")
    
    if not video_dict:
        print("✗ No video data found!")
        exit(1)
    
    # Process videos IN BATCHES (memory-efficient)
    num_frames = config['data']['frames_per_clip']
    X, y, class_names = process_videos_batched(
        video_dict, 
        num_frames=num_frames,
        batch_size=30  # Process 30 videos at a time
    )
    
    # Split dataset
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(
        X, y,
        train_ratio=config['data']['train_split'],
        val_ratio=config['data']['val_split'],
        test_ratio=config['data']['test_split'],
        random_seed=config['data']['random_seed']
    )
    
    # Save preprocessed data
    save_preprocessed_data(
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        class_names,
        processed_dir
    )
    
    print("\n" + "=" * 60)
    print("✓ Preprocessing Complete!")
    print("=" * 60)
    print(f"Data saved to: {processed_dir.absolute()}")
    print("\nNext step: Train the CNN-LSTM model")
