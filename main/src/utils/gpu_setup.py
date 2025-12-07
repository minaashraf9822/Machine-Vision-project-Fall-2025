"""GPU configuration utilities for TensorFlow."""
import tensorflow as tf


def setup_gpu():
    """
    Configure TensorFlow GPU to use dynamic memory allocation.
    
    This prevents TensorFlow from allocating all GPU memory at startup,
    allowing for better memory management and multi-process usage.
    """
    gpus = tf.config.list_physical_devices('GPU')
    
    if gpus:
        try:
            # Enable memory growth for all GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"✓ {len(gpus)} Physical GPU(s), {len(logical_gpus)} Logical GPU(s) configured")
            return True
        except RuntimeError as e:
            print(f"✗ GPU configuration error: {e}")
            return False
    else:
        print("⚠ No GPU detected. Training will use CPU (significantly slower).")
        return False


if __name__ == "__main__":
    # Test GPU setup
    print("Testing GPU configuration...")
    setup_gpu()
    
    # Print TensorFlow version
    print(f"\nTensorFlow version: {tf.__version__}")
    
    # List all devices
    print("\nAvailable devices:")
    for device in tf.config.list_physical_devices():
        print(f"  - {device}")
