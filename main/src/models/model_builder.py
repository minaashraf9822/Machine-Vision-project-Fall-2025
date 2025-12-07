"""
Model Builder Utilities

Helper functions for creating, loading, and visualizing models.
"""

import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_model_architecture(model, save_path="results/model_architecture.png"):
    """
    Visualize model architecture and save to file.
    
    Args:
        model: Keras model
        save_path: Path to save the visualization
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    tf.keras.utils.plot_model(
        model,
        to_file=str(save_path),
        show_shapes=True,
        show_layer_names=True,
        rankdir='TB',  # Top to bottom
        expand_nested=True,
        dpi=150
    )
    
    print(f"✓ Model architecture saved to: {save_path}")


def save_model_summary(model, save_path="results/model_summary.txt"):
    """
    Save model summary to text file.
    
    Args:
        model: Keras model
        save_path: Path to save the summary
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        model.summary(print_fn=lambda x: f.write(x + '\n'))
    
    print(f"✓ Model summary saved to: {save_path}")


def load_model_from_checkpoint(checkpoint_path):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
    
    Returns:
        Loaded Keras model
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    model = tf.keras.models.load_model(checkpoint_path)
    print(f"✓ Model loaded from: {checkpoint_path}")
    
    return model


def get_layer_outputs(model, input_data, layer_names=None):
    """
    Get intermediate layer outputs for visualization/debugging.
    
    Args:
        model: Keras model
        input_data: Input data to feed through model
        layer_names: List of layer names to extract outputs from
    
    Returns:
        Dictionary mapping layer names to their outputs
    """
    if layer_names is None:
        layer_names = [layer.name for layer in model.layers]
    
    # Create a model that outputs all intermediate layers
    intermediate_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[model.get_layer(name).output for name in layer_names]
    )
    
    # Get outputs
    outputs = intermediate_model.predict(input_data, verbose=0)
    
    # Create dictionary
    output_dict = {name: output for name, output in zip(layer_names, outputs)}
    
    return output_dict


if __name__ == "__main__":
    print("Model Builder Utilities - Test")
    print("=" * 60)
    
    # Import model building function
    from cnn_lstm import build_cnn_lstm_model, compile_model
    
    # Build model
    model = build_cnn_lstm_model(
        input_shape=(16, 224, 224, 3),
        num_classes=4,
        lstm_units=[128, 64],
        dropout_rate=0.5,
        dense_units=64
    )
    
    # Compile model
    model = compile_model(model, optimizer='adam', learning_rate=0.001)
    
    # Save model summary
    save_model_summary(model)
    
    # Try to visualize (requires graphviz and pydot)
    try:
        plot_model_architecture(model)
    except Exception as e:
        print(f"⚠ Could not plot model architecture: {e}")
        print("  (This requires graphviz and pydot packages)")
    
    print("\n✓ Model builder utilities working!")
