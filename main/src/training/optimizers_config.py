"""
Optimizer Configurations for Training

This module defines configurations for different optimizers:
- SGD (Stochastic Gradient Descent) with momentum and Nesterov
- Adam (Adaptive Moment Estimation)
- Adagrad (Adaptive Gradient)
"""

import tensorflow as tf
import yaml
from pathlib import Path


def load_config():
    """Load configuration from config.yaml"""
    config_path = Path(__file__).parent.parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def get_optimizer(optimizer_name, config=None):
    """
    Get optimizer instance based on name and configuration.
    
    Args:
        optimizer_name: Name of optimizer ('sgd', 'adam', or 'adagrad')
        config: Configuration dictionary (if None, loads from config.yaml)
    
    Returns:
        TensorFlow optimizer instance
    """
    if config is None:
        config = load_config()
    
    opt_config = config['optimizers'][optimizer_name.lower()]
    
    if optimizer_name.lower() == 'sgd':
        optimizer = tf.keras.optimizers.SGD(
            learning_rate=opt_config['learning_rate'],
            momentum=opt_config['momentum'],
            nesterov=opt_config['nesterov']
        )
        print(f"✓ SGD Optimizer created:")
        print(f"  - Learning Rate: {opt_config['learning_rate']}")
        print(f"  - Momentum: {opt_config['momentum']}")
        print(f"  - Nesterov: {opt_config['nesterov']}")
        
    elif optimizer_name.lower() == 'adam':
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=opt_config['learning_rate'],
            beta_1=opt_config['beta_1'],
            beta_2=opt_config['beta_2'],
            epsilon=opt_config['epsilon']
        )
        print(f"✓ Adam Optimizer created:")
        print(f"  - Learning Rate: {opt_config['learning_rate']}")
        print(f"  - Beta 1: {opt_config['beta_1']}")
        print(f"  - Beta 2: {opt_config['beta_2']}")
        print(f"  - Epsilon: {opt_config['epsilon']}")
        
    elif optimizer_name.lower() == 'adagrad':
        optimizer = tf.keras.optimizers.Adagrad(
            learning_rate=opt_config['learning_rate'],
            initial_accumulator_value=opt_config['initial_accumulator_value']
        )
        print(f"✓ Adagrad Optimizer created:")
        print(f"  - Learning Rate: {opt_config['learning_rate']}")
        print(f"  - Initial Accumulator: {opt_config['initial_accumulator_value']}")
        
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}. Use 'sgd', 'adam', or 'adagrad'")
    
    return optimizer


# Optimizer configurations as constants (for reference)
OPTIMIZERS = {
    'sgd': {
        'class': tf.keras.optimizers.SGD,
        'params': {
            'learning_rate': 0.01,
            'momentum': 0.9,
            'nesterov': True
        },
        'description': 'Stochastic Gradient Descent with Nesterov momentum'
    },
    'adam': {
        'class': tf.keras.optimizers.Adam,
        'params': {
            'learning_rate': 0.001,
            'beta_1': 0.9,
            'beta_2': 0.999,
            'epsilon': 1e-7
        },
        'description': 'Adaptive Moment Estimation (Adam)'
    },
    'adagrad': {
        'class': tf.keras.optimizers.Adagrad,
        'params': {
            'learning_rate': 0.01,
            'initial_accumulator_value': 0.1
        },
        'description': 'Adaptive Gradient (Adagrad)'
    }
}


if __name__ == "__main__":
    print("Optimizer Configurations Test")
    print("=" * 60)
    
    # Test each optimizer
    for opt_name in ['sgd', 'adam', 'adagrad']:
        print(f"\nTesting {opt_name.upper()}:")
        optimizer = get_optimizer(opt_name)
        print(f"Type: {type(optimizer)}")
        print()
