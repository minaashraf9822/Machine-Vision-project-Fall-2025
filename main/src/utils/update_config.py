"""
Utility to update config.yaml with 30 action classes
Use this in Kaggle notebook before preprocessing
"""

import yaml
from pathlib import Path


def update_config_for_30_classes(config_path='config.yaml'):
    """
    Update config.yaml with 30 diverse action classes and improved settings.
    
    Args:
        config_path: Path to config.yaml file
    
    Returns:
        Updated config dictionary
    """
    print("📝 Updating configuration...")
    
    # Read current config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Update with 30 action classes
    config['data']['actions'] = [
        # Daily/Simple Actions (12 classes)
        'WalkingWithDog',
        'Typing',
        'WritingOnBoard',
        'BrushingTeeth',
        'Haircut',
        'ShavingBeard',
        'ApplyLipstick',
        'ApplyEyeMakeup',
        'BlowDryHair',
        'Mixing',
        'CuttingInKitchen',
        'MoppingFloor',
        
        # Sports/Exercise (13 classes)
        'JumpingJack',
        'PushUps',
        'PullUps',
        'Basketball',
        'BalanceBeam',
        'Biking',
        'Bowling',
        'TennisSwing',
        'TableTennisShot',
        'Rowing',
        'Kayaking',
        'JumpRope',
        'Lunges',
        
        # Performance/Skills (5 classes)
        'PlayingGuitar',
        'PlayingPiano',
        'PlayingViolin',
        'Drumming',
        'JugglingBalls'
    ]
    
    # Update other parameters to reduce overfitting
    config['data']['num_classes'] = 30
    config['data']['train_split'] = 0.80
    config['data']['val_split'] = 0.10
    config['data']['test_split'] = 0.10
    config['model']['dropout_rate'] = 0.6
    
    # Save updated config
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print("✅ Config updated successfully!")
    print(f"\n📊 New configuration:")
    print(f"   - Action classes: {len(config['data']['actions'])}")
    print(f"   - Train/Val/Test split: {config['data']['train_split']:.0%}/{config['data']['val_split']:.0%}/{config['data']['test_split']:.0%}")
    print(f"   - Dropout: {config['model']['dropout_rate']}")
    
    print(f"\n🎬 Action classes ({len(config['data']['actions'])} total):")
    print("\n   Daily/Simple Actions:")
    for action in config['data']['actions'][:12]:
        print(f"      • {action}")
    
    print("\n   Sports/Exercise:")
    for action in config['data']['actions'][12:25]:
        print(f"      • {action}")
    
    print("\n   Performance/Skills:")
    for action in config['data']['actions'][25:]:
        print(f"      • {action}")
    
    return config


if __name__ == "__main__":
    # When run directly
    import os
    
    # Try to find config.yaml
    if Path('config.yaml').exists():
        update_config_for_30_classes('config.yaml')
    elif Path('../../config.yaml').exists():
        update_config_for_30_classes('../../config.yaml')
    else:
        print("❌ config.yaml not found!")
        print("   Please run from project root or specify path")
