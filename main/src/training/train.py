"""
Memory-Efficient Training Script for CNN-LSTM Action Recognition
OPTIMIZED FOR KAGGLE FREE TIER

Key Optimizations:
- Reduced TensorBoard logging (no histograms)
- Memory cleanup after each epoch
- Smaller batch sizes
- Gradient clearing
- Optimized data pipeline
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import yaml
import json
import time
import argparse
import gc
from pathlib import Path
from datetime import datetime

# Import custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.cnn_lstm import build_cnn_lstm_model
from models.model_builder  import save_model_summary
from training.optimizers_config import get_optimizer
from data.data_generator import create_datasets_from_files
from utils.gpu_setup import setup_gpu


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class MemoryCleanupCallback(tf.keras.callbacks.Callback):
    """Callback to clean up memory after each epoch"""
    def on_epoch_end(self, epoch, logs=None):
        gc.collect()
        tf.keras.backend.clear_session()
        print(f"✓ Memory cleanup after epoch {epoch + 1}")


def create_callbacks(optimizer_name, model_dir, log_dir):
    """
    Create MEMORY-EFFICIENT training callbacks.
    
    Args:
        optimizer_name: Name of optimizer being used
        model_dir: Directory to save model checkpoints
        log_dir: Directory for TensorBoard logs
    
    Returns:
        List of Keras callbacks
    """
    model_dir = Path(model_dir)
    log_dir = Path(log_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = []
    
    # Model Checkpoint - save best model
    checkpoint_path = model_dir / f"best_model_{optimizer_name}.keras"
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor='val_accuracy',
        mode='max',
        save_best_only=True,
        verbose=1
    )
    callbacks.append(checkpoint_callback)
    print(f"✓ ModelCheckpoint: {checkpoint_path}")
    
    # Early Stopping - stop if no improvement
    early_stop_callback = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        verbose=1,
        restore_best_weights=True
    )
    callbacks.append(early_stop_callback)
    print("✓ EarlyStopping: patience=5 epochs")
    
    # Reduce Learning Rate on Plateau
    reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        verbose=1,
        min_lr=1e-7
    )
    callbacks.append(reduce_lr_callback)
    print("✓ ReduceLROnPlateau: factor=0.5, patience=3")
    
    # TensorBoard - MEMORY EFFICIENT (no histograms)
    tensorboard_dir = log_dir / optimizer_name / datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=str(tensorboard_dir),
        histogram_freq=0,  # DISABLED to save memory
        write_graph=False,  # DISABLED to save memory
        update_freq='epoch'  # Update only per epoch
    )
    callbacks.append(tensorboard_callback)
    print(f"✓ TensorBoard (memory-efficient): {tensorboard_dir}")
    
    # CSV Logger - save training history to CSV
    csv_path = log_dir / f"training_{optimizer_name}.csv"
    csv_callback = tf.keras.callbacks.CSVLogger(
        str(csv_path),
        separator=',',
        append=False
    )
    callbacks.append(csv_callback)
    print(f"✓ CSVLogger: {csv_path}")
    
    # Memory Cleanup Callback
    memory_cleanup_callback = MemoryCleanupCallback()
    callbacks.append(memory_cleanup_callback)
    print("✓ MemoryCleanupCallback: enabled")
    
    return callbacks


def train_model(optimizer_name, epochs=20, batch_size=4, test_mode=False):
    """
    Train CNN-LSTM model with MEMORY OPTIMIZATION.
    
    Args:
        optimizer_name: Optimizer to use ('sgd', 'adam', or 'adagrad')
        epochs: Number of training epochs
        batch_size: Batch size for training (lower = less memory)
        test_mode: If True, use small subset for quick testing
    
    Returns:
        Dictionary containing training history and results
    """
    print("=" * 70)
    print(f"MEMORY-EFFICIENT Training: {optimizer_name.upper()} Optimizer")
    print("=" * 70)
    
    # Clear any existing sessions
    tf.keras.backend.clear_session()
    gc.collect()
    
    # Setup GPU with memory growth
    setup_gpu()
    
    # Enable Mixed Precision for faster training (2-3x speedup)
    print("\n✓ Enabling Mixed Precision Training (FP16)")
    from tensorflow.keras import mixed_precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    print(f"  - Compute dtype: {policy.compute_dtype}")
    print(f"  - Variable dtype: {policy.variable_dtype}")
    
    # Load configuration
    config = load_config()
    
    # Directories
    processed_dir = Path("data/processed")
    models_dir = Path("models")
    results_dir = Path("results")
    log_dir = Path("logs")
    
    # Check if preprocessed data exists
    if not processed_dir.exists() or not (processed_dir / "X_train.npy").exists():
        print(f"\n✗ ERROR: Preprocessed data not found in {processed_dir}")
        print("Please run the following commands first:")
        print("  1. python src/data/create_sample_dataset.py")
        print("  2. python src/data/preprocess_ucf101.py")
        return None
    
    # Load data
    print("\n" + "=" * 70)
    print("Loading Data")
    print("=" * 70)
    
    train_dataset, val_dataset, test_dataset, metadata = create_datasets_from_files(
        processed_dir,
        batch_size=batch_size,
        augment_train=True
    )
    
    if test_mode:
        print("\n⚠ TEST MODE: Using only 2 batches for quick testing")
        train_dataset = train_dataset.take(2)
        val_dataset = val_dataset.take(1)
    
    print(f"\nDataset info:")
    print(f"  - Classes: {metadata['class_names']}")
    print(f"  - Number of classes: {metadata['num_classes']}")
    print(f"  - Frames per sequence: {metadata['num_frames']}")
    print(f"  - Batch size: {batch_size} (Memory optimized)")
    
    # Build model with REDUCED LSTM units for memory efficiency
    print("\n" + "=" * 70)
    print("Building Model (Memory Optimized)")
    print("=" * 70)
    
    # Use smaller LSTM units if batch_size is very small
    lstm_units = config['model']['lstm_units']
    if batch_size <= 4:
        lstm_units = [64, 32]  # Reduced from [128, 64]
        print(f"⚠ Using reduced LSTM units for memory: {lstm_units}")
    
    model = build_cnn_lstm_model(
        input_shape=tuple(config['model']['input_shape']),
        num_classes=metadata['num_classes'],
        lstm_units=lstm_units,
        dropout_rate=config['model']['dropout_rate'],
        dense_units=config['model']['dense_units'],
        freeze_cnn=True  # Freeze CNN for initial training
    )
    
    # Get optimizer
    print("\n" + "=" * 70)
    print("Configuring Optimizer")
    print("=" * 70)
    
    optimizer = get_optimizer(optimizer_name, config)
    
    # Compile model (FP16-compatible metrics only)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']  # Removed TopK metric (not compatible with FP16)
    )
    
    print(f"\n✓ Model compiled with {optimizer_name.upper()} optimizer (FP16 compatible)")
    
    # Save model summary
    summary_path = results_dir / f"model_summary_{optimizer_name}.txt"
    save_model_summary(model, summary_path)
    
    # Create callbacks
    print("\n" + "=" * 70)
    print("Configuring Callbacks (Memory Efficient)")
    print("=" * 70)
    
    callbacks = create_callbacks(optimizer_name, models_dir, log_dir)
    
    # Training
    print("\n" + "=" * 70)
    print(f"Starting Training ({epochs} epochs)")
    print("=" * 70)
    
    start_time = time.time()
    
    try:
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        print(f"\n✗ ERROR during training: {e}")
        print("\nTrying with even smaller batch size...")
        return None
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Total training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
    print(f"Average time per epoch: {training_time/epochs:.2f} seconds")
    
    # Evaluate on test set
    print("\n" + "=" * 70)
    print("Evaluating on Test Set")
    print("=" * 70)
    
    test_results = model.evaluate(test_dataset, verbose=1)
    test_metrics = {
        'test_loss': test_results[0],
        'test_accuracy': test_results[1]
    }
    
    print(f"\nTest Results:")
    print(f"  - Loss: {test_metrics['test_loss']:.4f}")
    print(f"  - Accuracy: {test_metrics['test_accuracy']:.4f}")
    
    # Save training history
    results = {
        'optimizer': optimizer_name,
        'epochs': epochs,
        'batch_size': batch_size,
        'training_time_seconds': training_time,
        'history': {
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']],
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
        },
        'test_metrics': test_metrics,
        'final_train_accuracy': float(history.history['accuracy'][-1]),
        'final_val_accuracy': float(history.history['val_accuracy'][-1]),
        'best_val_accuracy': float(max(history.history['val_accuracy'])),
    }
    
    # Save results to JSON
    results_path = results_dir / f"training_results_{optimizer_name}.json"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_path}")
    
    # Final memory cleanup
    gc.collect()
    tf.keras.backend.clear_session()
    
    return results


def main():
    """Main entry point for memory-efficient training script."""
    parser = argparse.ArgumentParser(description="Train CNN-LSTM model (Memory Optimized)")
    parser.add_argument('--optimizer', type=str, default='adam', 
                        choices=['sgd', 'adam', 'adagrad'],
                        help="Optimizer to use (default: adam)")
    parser.add_argument('--epochs', type=int, default=20,
                        help="Number of training epochs (default: 20)")
    parser.add_argument('--batch-size', type=int, default=4,
                        help="Batch size (default: 4 for memory efficiency)")
    parser.add_argument('--test-mode', action='store_true',
                        help="Run in test mode with reduced data")
    
    args = parser.parse_args()
    
    print(f"\n⚙️  Configuration:")
    print(f"  - Optimizer: {args.optimizer.upper()}")
    print(f"  - Epochs: {args.epochs}")
    print(f"  - Batch Size: {args.batch_size}")
    print(f"  - Test Mode: {args.test_mode}")
    
    # Train model
    results = train_model(
        optimizer_name=args.optimizer,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_mode=args.test_mode
    )
    
    if results:
        print("\n" + "=" * 70)
        print("Training Summary")
        print("=" * 70)
        print(f"Optimizer: {results['optimizer'].upper()}")
        print(f"Epochs trained: {results['epochs']}")
        print(f"Training time: {results['training_time_seconds']/60:.2f} minutes")
        print(f"Final train accuracy: {results['final_train_accuracy']:.4f}")
        print(f"Final val accuracy: {results['final_val_accuracy']:.4f}")
        print(f"Best val accuracy: {results['best_val_accuracy']:.4f}")
        print(f"Test accuracy: {results['test_metrics']['test_accuracy']:.4f}")
        print("=" * 70)


if __name__ == "__main__":
    main()
