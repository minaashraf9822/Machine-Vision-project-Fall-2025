"""
CNN-LSTM Model Architecture for Action Recognition

This module implements the hybrid CNN-LSTM architecture:
- MobileNetV2 (pre-trained on ImageNet) for spatial feature extraction
- TimeDistributed wrapper to apply CNN to each frame
- LSTM layers for temporal pattern recognition
- Dense layers with dropout for classification
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Input, TimeDistributed, LSTM, Dense, Dropout,
    GlobalAveragePooling2D, BatchNormalization
)
from tensorflow.keras.models import Model
import yaml
from pathlib import Path


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def build_cnn_lstm_model(
    input_shape=(16, 224, 224, 3),
    num_classes=4,
    lstm_units=[128, 64],
    dropout_rate=0.5,
    dense_units=64,
    freeze_cnn=True
):
    """
    Build CNN-LSTM model for action recognition.
    
    Architecture:
    Input (num_frames, height, width, channels)
      ↓
    TimeDistributed(MobileNetV2) - Extract features from each frame
      ↓
    TimeDistributed(GlobalAveragePooling2D) - Pool spatial features
      ↓
    LSTM(units=128, return_sequences=True) - First temporal layer
      ↓
    LSTM(units=64, return_sequences=False) - Second temporal layer
      ↓
    Dense(units=64, activation='relu') - Classification head
      ↓
    Dropout(rate=0.5) - Regularization
      ↓
    Dense(num_classes, activation='softmax') - Output layer
    
    Args:
        input_shape: Input shape (num_frames, height, width, channels)
        num_classes: Number of action classes
        lstm_units: List of LSTM units for each layer
        dropout_rate: Dropout rate for regularization
        dense_units: Units in dense layer before output
        freeze_cnn: Whether to freeze CNN weights initially
    
    Returns:
        Compiled Keras model
    """
    print("=" * 60)
    print("Building CNN-LSTM Model")
    print("=" * 60)
    
    num_frames, height, width, channels = input_shape
    
    # Input layer: sequence of frames
    inputs = Input(shape=input_shape, name='video_input')
    print(f"Input shape: {input_shape}")
    
    # CNN Feature Extractor (MobileNetV2 pre-trained on ImageNet)
    cnn_base = MobileNetV2(
        include_top=False,  # Remove classification layers
        weights='imagenet',  # Use pre-trained weights
        input_shape=(height, width, channels),
        pooling=None  # We'll add our own pooling
    )
    
    # Freeze CNN weights for transfer learning
    cnn_base.trainable = not freeze_cnn
    if freeze_cnn:
        print("✓ CNN weights frozen (transfer learning)")
    else:
        print("⚠ CNN weights trainable (fine-tuning)")
    
    # Apply CNN to each frame using TimeDistributed
    x = TimeDistributed(cnn_base, name='cnn_features')(inputs)
    print(f"After CNN: (batch, {num_frames}, 7, 7, 1280)")
    
    # Global Average Pooling for each frame
    x = TimeDistributed(GlobalAveragePooling2D(), name='pooling')(x)
    print(f"After pooling: (batch, {num_frames}, 1280)")
    
    # Optional: Batch normalization
    x = TimeDistributed(BatchNormalization(), name='batch_norm')(x)
    
    # First LSTM layer (returns sequences for stacking)
    x = LSTM(
        units=lstm_units[0],
        return_sequences=True,
        dropout=0.2,
        recurrent_dropout=0.2,
        name='lstm_1'
    )(x)
    print(f"After LSTM-1: (batch, {num_frames}, {lstm_units[0]})")
    
    # Second LSTM layer (returns final state only)
    x = LSTM(
        units=lstm_units[1],
        return_sequences=False,
        dropout=0.2,
        recurrent_dropout=0.2,
        name='lstm_2'
    )(x)
    print(f"After LSTM-2: (batch, {lstm_units[1]})")
    
    # Dense layer for classification
    x = Dense(dense_units, activation='relu', name='dense')(x)
    print(f"After Dense: (batch, {dense_units})")
    
    # Dropout for regularization
    x = Dropout(dropout_rate, name='dropout')(x)
    
    # Output layer (softmax for multi-class classification)
    outputs = Dense(num_classes, activation='softmax', name='output')(x)
    print(f"Output shape: (batch, {num_classes})")
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_ActionRecognition')
    
    print("\n" + "=" * 60)
    print("✓ Model Architecture Created")
    print("=" * 60)
    
    return model


def compile_model(model, optimizer='adam', learning_rate=0.001):
    """
    Compile the model with optimizer and loss function.
    
    Args:
        model: Keras model to compile
        optimizer: Optimizer name ('sgd', 'adam', 'adagrad')
        learning_rate: Learning rate for optimizer
    
    Returns:
        Compiled model
    """
    # Select optimizer
    if optimizer.lower() == 'sgd':
        opt = tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True
        )
    elif optimizer.lower() == 'adam':
        opt = tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7
        )
    elif optimizer.lower() == 'adagrad':
        opt = tf.keras.optimizers.Adagrad(
            learning_rate=learning_rate,
            initial_accumulator_value=0.1
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer}")
    
    # Compile model
    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')
        ]
    )
    
    print(f"✓ Model compiled with {optimizer.upper()} optimizer (lr={learning_rate})")
    
    return model


def get_model_summary(model):
    """
    Get detailed model summary.
    
    Args:
        model: Keras model
    
    Returns:
        String containing model summary
    """
    from io import StringIO
    import sys
    
    # Capture summary output
    old_stdout = sys.stdout
    sys.stdout = buffer = StringIO()
    
    model.summary()
    
    sys.stdout = old_stdout
    summary_str = buffer.getvalue()
    
    return summary_str


def count_parameters(model):
    """
    Count trainable and non-trainable parameters.
    
    Args:
        model: Keras model
    
    Returns:
        Dictionary with parameter counts
    """
    trainable_count = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_count = sum([tf.keras.backend.count_params(w) for w in model.non_trainable_weights])
    
    return {
        'trainable': trainable_count,
        'non_trainable': non_trainable_count,
        'total': trainable_count + non_trainable_count
    }


if __name__ == "__main__":
    print("CNN-LSTM Model Architecture")
    print("=" * 60)
    
    # Load configuration
    config = load_config()
    
    # Build model
    model = build_cnn_lstm_model(
        input_shape=tuple(config['model']['input_shape']),
        num_classes=config['data']['num_classes'],
        lstm_units=config['model']['lstm_units'],
        dropout_rate=config['model']['dropout_rate'],
        dense_units=config['model']['dense_units'],
        freeze_cnn=True
    )
    
    # Print model summary
    print("\n" + "=" * 60)
    print("Model Summary")
    print("=" * 60)
    model.summary()
    
    # Count parameters
    params = count_parameters(model)
    print("\n" + "=" * 60)
    print("Parameter Count")
    print("=" * 60)
    print(f"Trainable parameters:     {params['trainable']:,}")
    print(f"Non-trainable parameters: {params['non_trainable']:,}")
    print(f"Total parameters:         {params['total']:,}")
    
    # Compile model (for testing)
    model = compile_model(model, optimizer='adam', learning_rate=0.001)
    
    # Test with dummy input
    print("\n" + "=" * 60)
    print("Testing Model with Dummy Input")
    print("=" * 60)
    
    import numpy as np
    # Use actual config shape instead of hardcoded values
    num_frames = config['model']['input_shape'][0]
    dummy_input = np.random.random((1, num_frames, 224, 224, 3)).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output (probabilities): {output[0]}")
    print(f"Sum of probabilities: {output[0].sum():.6f}")
    print(f"Predicted class: {output[0].argmax()}")
    
    print("\n✓ Model is working correctly!")
