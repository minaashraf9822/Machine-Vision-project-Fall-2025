"""
Custom Metrics and Evaluation Utilities

This module provides utilities for:
- Per-class accuracy calculation
- Confusion matrix computation
- Training time tracking
- Performance analysis
"""

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import time


class TrainingTimeTracker:
    """Track training time per epoch and total time."""
    
    def __init__(self):
        self.epoch_times = []
        self.start_time = None
        self.total_time = 0
    
    def start_epoch(self):
        """Start timing an epoch."""
        self.start_time = time.time()
    
    def end_epoch(self):
        """End timing an epoch and record the time."""
        if self.start_time is not None:
            epoch_time = time.time() - self.start_time
            self.epoch_times.append(epoch_time)
            self.total_time += epoch_time
            return epoch_time
        return None
    
    def get_average_epoch_time(self):
        """Get average time per epoch."""
        if self.epoch_times:
            return np.mean(self.epoch_times)
        return 0
    
    def get_summary(self):
        """Get summary of training times."""
        return {
            'total_time_seconds': self.total_time,
            'total_time_minutes': self.total_time / 60,
            'num_epochs': len(self.epoch_times),
            'average_epoch_time_seconds': self.get_average_epoch_time(),
            'min_epoch_time_seconds': min(self.epoch_times) if self.epoch_times else 0,
            'max_epoch_time_seconds': max(self.epoch_times) if self.epoch_times else 0,
        }


def compute_per_class_accuracy(y_true, y_pred, class_names):
    """
    Compute accuracy for each class.
    
    Args:
        y_true: True labels (1D array)
        y_pred: Predicted labels (1D array)
        class_names: List of class names
    
    Returns:
        Dictionary mapping class names to accuracies
    """
    per_class_acc = {}
    
    for idx, class_name in enumerate(class_names):
        # Get indices where true label is this class
        class_mask = (y_true == idx)
        
        if np.sum(class_mask) > 0:
            # Calculate accuracy for this class
            class_correct = np.sum((y_true == idx) & (y_pred == idx))
            class_total = np.sum(class_mask)
            accuracy = class_correct / class_total
            per_class_acc[class_name] = accuracy
        else:
            per_class_acc[class_name] = 0.0
    
    return per_class_acc


def analyze_confusion_matrix(y_true, y_pred, class_names):
    """
    Analyze confusion matrix and provide insights.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
    
    Returns:
        Dictionary containing analysis
    """
    cm = confusion_matrix(y_true, y_pred)
    
    analysis = {
        'confusion_matrix': cm,
        'most_confused_pairs': [],
        'class_accuracies': {}
    }
    
    # Find most confused pairs (off-diagonal elements)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                analysis['most_confused_pairs'].append({
                    'true_class': class_names[i],
                    'predicted_class': class_names[j],
                    'count': int(cm[i, j])
                })
    
    # Sort by count
    analysis['most_confused_pairs'].sort(key=lambda x: x['count'], reverse=True)
    
    # Per-class accuracy
    for idx, class_name in enumerate(class_names):
        total = np.sum(cm[idx, :])
        correct = cm[idx, idx]
        accuracy = correct / total if total > 0 else 0
        analysis['class_accuracies'][class_name] = float(accuracy)
    
    return analysis


def evaluate_model_performance(model, test_dataset, class_names):
    """
    Comprehensive model evaluation.
    
    Args:
        model: Trained Keras model
        test_dataset: TensorFlow dataset for testing
        class_names: List of class names
    
    Returns:
        Dictionary containing evaluation metrics
    """
    print("Evaluating model...")
    
    # Get predictions
    y_true_list = []
    y_pred_list = []
    
    for batch_X, batch_y in test_dataset:
        predictions = model.predict(batch_X, verbose=0)
        y_true_list.extend(np.argmax(batch_y.numpy(), axis=1))
        y_pred_list.extend(np.argmax(predictions, axis=1))
    
    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    
    # Overall accuracy
    overall_accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class accuracy
    per_class_acc = compute_per_class_accuracy(y_true, y_pred, class_names)
    
    # Confusion matrix analysis
    cm_analysis = analyze_confusion_matrix(y_true, y_pred, class_names)
    
    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    results = {
        'overall_accuracy': overall_accuracy,
        'per_class_accuracy': per_class_acc,
        'confusion_matrix': cm_analysis['confusion_matrix'].tolist(),
        'most_confused_pairs': cm_analysis['most_confused_pairs'][:5],  # Top 5
        'classification_report': report
    }
    
    print(f"✓ Overall Accuracy: {overall_accuracy:.4f}")
    print(f"✓ Per-class accuracies:")
    for class_name, acc in per_class_acc.items():
        print(f"   - {class_name}: {acc:.4f}")
    
    return results


if __name__ == "__main__":
    print("Metrics Utilities - Test")
    print("=" * 60)
    
    # Test time tracker
    tracker = TrainingTimeTracker()
    
    for epoch in range(3):
        tracker.start_epoch()
        time.sleep(0.1)  # Simulate training
        epoch_time = tracker.end_epoch()
        print(f"Epoch {epoch+1} time: {epoch_time:.3f}s")
    
    summary = tracker.get_summary()
    print(f"\nTotal time: {summary['total_time_seconds']:.3f}s")
    print(f"Average epoch time: {summary['average_epoch_time_seconds']:.3f}s")
    
    # Test per-class accuracy
    y_true = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_pred = np.array([0, 1, 2, 2, 0, 1, 3, 3])
    class_names = ['Class A', 'Class B', 'Class C', 'Class D']
    
    per_class_acc = compute_per_class_accuracy(y_true, y_pred, class_names)
    print(f"\nPer-class accuracies:")
    for class_name, acc in per_class_acc.items():
        print(f"  {class_name}: {acc:.3f}")
    
    print("\n✓ Metrics utilities working!")
