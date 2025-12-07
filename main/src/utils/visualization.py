"""
Visualization Utilities using Matplotlib

This module provides functions for visualizing training results:
- Training/validation accuracy and loss curves
- Optimizer comparison charts
- Training time comparison
- Confusion matrices
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def plot_training_history(history_path, optimizer_name, save_dir="results"):
    """
    Plot training and validation accuracy/loss curves.
    
    Args:
        history_path: Path to JSON file containing training history
        optimizer_name: Name of optimizer (for title)
        save_dir: Directory to save plots
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Load history
    with open(history_path, 'r') as f:
        results = json.load(f)
    
    history = results['history']
    epochs = range(1, len(history['accuracy']) + 1)
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy plot
    ax1.plot(epochs, history['accuracy'], 'b-o', label='Training Accuracy', markersize=4)
    ax1.plot(epochs, history['val_accuracy'], 'r-s', label='Validation Accuracy', markersize=4)
    ax1.set_title(f'Model Accuracy - {optimizer_name.upper()}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1])
    
    # Loss plot
    ax2.plot(epochs, history['loss'], 'b-o', label='Training Loss', markersize=4)
    ax2.plot(epochs, history['val_loss'], 'r-s', label='Validation Loss', markersize=4)
    ax2.set_title(f'Model Loss - {optimizer_name.upper()}', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    save_path = save_dir / f"training_curves_{optimizer_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    
    plt.close()


def plot_optimizer_comparison(results_dir="results", save_dir="results"):
    """
    Create comparison plots for all optimizers.
    
    Args:
        results_dir: Directory containing training results JSON files
        save_dir: Directory to save comparison plots
    """
    results_dir = Path(results_dir)
    save_dir = Path(save_dir)
    
    # Load all results
    all_results = []
    for json_file in results_dir.glob("training_results_*.json"):
        with open(json_file, 'r') as f:
            results = json.load(f)
            all_results.append(results)
    
    if not all_results:
        print("⚠ No training results found")
        return
    
    # Create DataFrame for comparison
    comparison_data = []
    for result in all_results:
        comparison_data.append({
            'Optimizer': result['optimizer'].upper(),
            'Final Val Accuracy': result['final_val_accuracy'],
            'Best Val Accuracy': result['best_val_accuracy'],
            'Test Accuracy': result['test_metrics']['test_accuracy'],
            'Training Time (min)': result['training_time_seconds'] / 60
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Create comparison plots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Final Validation Accuracy
    ax1.bar(df['Optimizer'], df['Final Val Accuracy'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax1.set_title('Final Validation Accuracy by Optimizer', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Accuracy', fontsize=10)
    ax1.set_ylim([0, 1])
    ax1.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Final Val Accuracy']):
        ax1.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    # 2. Best Validation Accuracy
    ax2.bar(df['Optimizer'], df['Best Val Accuracy'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax2.set_title('Best Validation Accuracy by Optimizer', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Accuracy', fontsize=10)
    ax2.set_ylim([0, 1])
    ax2.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Best Val Accuracy']):
        ax2.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    # 3. Test Accuracy
    ax3.bar(df['Optimizer'], df['Test Accuracy'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax3.set_title('Test Accuracy by Optimizer', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Accuracy', fontsize=10)
    ax3.set_ylim([0, 1])
    ax3.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Test Accuracy']):
        ax3.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    # 4. Training Time
    ax4.bar(df['Optimizer'], df['Training Time (min)'], color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax4.set_title('Training Time by Optimizer', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Time (minutes)', fontsize=10)
    ax4.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Training Time (min)']):
        ax4.text(i, v + max(df['Training Time (min)']) * 0.02, f'{v:.1f}', ha='center', fontsize=9)
    
    plt.tight_layout()
    
    # Save plot
    save_path = save_dir / "optimizer_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    
    # Save comparison table
    table_path = save_dir / "optimizer_comparison.csv"
    df.to_csv(table_path, index=False)
    print(f"✓ Saved: {table_path}")
    
    plt.close()
    
    return df


def plot_confusion_matrix(y_true, y_pred, class_names, optimizer_name, save_dir="results"):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        optimizer_name: Name of optimizer (for title)
        save_dir: Directory to save plot
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create plot
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title(f'Confusion Matrix - {optimizer_name.upper()}', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Save plot
    save_path = save_dir / f"confusion_matrix_{optimizer_name}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    
    plt.close()


def generate_all_visualizations(results_dir="results"):
    """
    Generate all visualizations from training results.
    
    Args:
        results_dir: Directory containing training results
    """
    print("=" * 60)
    print("Generating Visualizations")
    print("=" * 60)
    
    results_dir = Path(results_dir)
    
    # Plot individual training histories
    for json_file in results_dir.glob("training_results_*.json"):
        optimizer_name = json_file.stem.replace("training_results_", "")
        print(f"\nPlotting {optimizer_name.upper()} training curves...")
        plot_training_history(json_file, optimizer_name, results_dir)
    
    # Plot optimizer comparison
    print(f"\nCreating optimizer comparison...")
    comparison_df = plot_optimizer_comparison(results_dir, results_dir)
    
    print("\n" + "=" * 60)
    print("Visualization Complete!")
    print("=" * 60)
    
    if comparison_df is not None:
        print("\nOptimizer Comparison:")
        print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate visualizations from training results")
    parser.add_argument('--results-dir', type=str, default='results',
                        help="Directory containing training results (default: results)")
    parser.add_argument('--compare-optimizers', action='store_true',
                        help="Generate optimizer comparison plots")
    
    args = parser.parse_args()
    
    if args.compare_optimizers:
        generate_all_visualizations(args.results_dir)
    else:
        print("Use --compare-optimizers flag to generate all visualizations")
