# File: generate_report.py
# Description: Automatically generates Word report for Milestone 1

import os
from datetime import datetime
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

def create_milestone_report():
    """
    Creates a complete Word report for Milestone 1
    """
    
    # Create document
    doc = Document()
    
    # Add custom styles
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    
    # Create title style
    title_style = doc.styles.add_style('TitleStyle', WD_STYLE_TYPE.PARAGRAPH)
    title_font = title_style.font
    title_font.name = 'Times New Roman'
    title_font.size = Pt(16)
    title_font.bold = True
    title_font.color.rgb = RGBColor(0, 0, 0)  # Black
    
    # Create heading styles
    for i, size in enumerate([14, 13, 12], start=1):
        heading_style = doc.styles.add_style(f'Heading{i}Style', WD_STYLE_TYPE.PARAGRAPH)
        heading_font = heading_style.font
        heading_font.name = 'Times New Roman'
        heading_font.size = Pt(size)
        heading_font.bold = True
    
    # ============ TITLE PAGE ============
    doc.add_paragraph('MILESTONE 1 REPORT', style='TitleStyle').alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('CNN-LSTM Action Recognition System with Optimizer Comparison', style='Heading1Style').alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()  # Empty line
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('Course: Deep Learning Optimization', style='Normal')
    doc.add_paragraph('Submitted by: [Your Name]', style='Normal')
    doc.add_paragraph('Student ID: [Your ID]', style='Normal')
    doc.add_paragraph(f'Date: {datetime.now().strftime("%B %d, %Y")}', style='Normal')
    
    # Add page break
    doc.add_page_break()
    
    # ============ TABLE OF CONTENTS ============
    doc.add_paragraph('TABLE OF CONTENTS', style='TitleStyle').alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()  # Empty line
    
    toc = [
        ("1. Problem Definition and Importance", 1),
        ("2. Data Cleaning and Preprocessing Steps", 2),
        ("3. Methods and Algorithms", 3),
        ("4. Experimental Results", 5),
        ("5. Discussion on Model Performance with Justification", 8),
        ("6. Conclusion", 10),
        ("7. Appendix", 11),
        ("8. References", 13)
    ]
    
    for item, page in toc:
        p = doc.add_paragraph()
        p.add_run(item).bold = True
        p.add_run(f'\t\t\t{page}')
    
    doc.add_page_break()
    
    # ============ SECTION 1 ============
    doc.add_paragraph('1. Problem Definition and Importance', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    content_1 = """
Action recognition in video sequences is a fundamental task in computer vision with applications in surveillance, human-computer interaction, healthcare monitoring, and sports analytics. Unlike image classification, action recognition requires understanding temporal dynamics across frames, making it a more complex spatiotemporal problem.

This project develops a deep learning model capable of recognizing human actions from video clips using a hybrid CNN-LSTM architecture. The CNN extracts spatial features from individual frames, while the LSTM captures temporal dependencies across frames. A key focus is comparing the performance of three optimization algorithms—SGD, Adam, and Adagrad—to determine which optimizer yields the best balance of accuracy, convergence speed, and generalization for this task.

Importance:
• Real-world relevance: Action recognition is used in smart surveillance, fall detection for elderly care, and gesture-based interfaces.
• Optimization insight: Understanding how different optimizers affect training dynamics helps in designing efficient deep learning pipelines.
• Educational value: Combines spatial (CNN) and temporal (LSTM) modeling, offering a practical case study in video understanding.
    """
    
    for line in content_1.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_page_break()
    
    # ============ SECTION 2 ============
    doc.add_paragraph('2. Data Cleaning and Preprocessing Steps', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    content_2 = """
Dataset: UCF-101
• Description: A widely-used action recognition dataset with 101 action categories.
• Subset used: 4 action classes for focused experimentation:
  1. WalkingWithDog
  2. Typing
  3. WritingOnBoard
  4. BrushingTeeth

Preprocessing Pipeline:

1. Frame Extraction:
   • Each video is sampled at a fixed rate to extract 8 frames per clip.
   • Frames are resized to 224×224 pixels to match MobileNetV2 input requirements.

2. Sequence Formation:
   • Consecutive frames are grouped into sequences of length 8.
   • Overlapping sequences are created to augment temporal coverage.

3. Normalization:
   • Pixel values are scaled to [0,1] by dividing by 255.
   • Mean subtraction and standard deviation scaling applied per channel.

4. Data Splitting:
   • Train/Validation/Test split: 80%/10%/10%.
   • Stratified sampling ensures class balance across splits.

5. Data Augmentation (during training):
   • Random horizontal flipping.
   • Small rotations (±10 degrees).
   • Brightness and contrast adjustments.

Code Implementation:
See src/data/preprocess_ucf101.py in the project repository.
    """
    
    for line in content_2.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_page_break()
    
    # ============ SECTION 3 ============
    doc.add_paragraph('3. Methods and Algorithms', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    # Subsection 3.1
    doc.add_paragraph('3.1 Model Architecture: CNN-LSTM Hybrid', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    content_3_1 = """
The model combines spatial feature extraction with temporal modeling:

• Input: 8 frames × 224×224×3 (RGB)
• CNN Backbone: MobileNetV2 (pretrained on ImageNet)
  • Output: 8×7×7×1280 feature maps per sequence
  • Global Average Pooling reduces to 8×1280
• Temporal Modeling:
  • LSTM Layer 1: 64 units, returns sequences (8×64)
  • LSTM Layer 2: 32 units, returns final output only (32)
• Classifier:
  • Dense(32) + Dropout(0.5)
  • Dense(4) with softmax activation

Total Parameters: 2,621,160
Trainable Parameters: 360,616 (CNN backbone frozen)
    """
    
    for line in content_3_1.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    # Image placeholder
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('[INSERT IMAGE 1 HERE: Model Architecture Diagram]', style='Normal')
    doc.add_paragraph('To insert: Create a diagram showing the flow from Input → MobileNetV2 → LSTM layers → Output', style='Normal')
    doc.add_paragraph()  # Empty line
    
    # Subsection 3.2
    doc.add_paragraph('3.2 Optimization Algorithms Compared', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    content_3_2 = """
1. Stochastic Gradient Descent (SGD):
   • Learning rate: 0.01
   • Momentum: 0.9
   • Nesterov: True

2. Adam:
   • Learning rate: 0.001
   • β₁: 0.9, β₂: 0.999
   • ε: 1e-7

3. Adagrad:
   • Learning rate: 0.01
   • ε: 1e-7
    """
    
    for line in content_3_2.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    # Subsection 3.3
    doc.add_paragraph('3.3 Training Configuration', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    content_3_3 = """
• Epochs: 30
• Batch Size: 2 (due to memory constraints)
• Loss Function: Categorical Crossentropy
• Metrics: Accuracy, Top-2 Accuracy
• Early Stopping: Patience=10 (monitoring val_loss)
• Learning Rate Reduction: Factor=0.5, patience=5
    """
    
    for line in content_3_3.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_page_break()
    
    # ============ SECTION 4 ============
    doc.add_paragraph('4. Experimental Results', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    # Subsection 4.1
    doc.add_paragraph('4.1 Model Summary', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    model_summary = """
Model: "CNN_LSTM_ActionRecognition"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ video_input (InputLayer)        │ (None, 8, 224, 224, 3) │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ cnn_features (TimeDistributed)  │ (None, 8, 7, 7, 1280)  │     2,257,984 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ pooling (TimeDistributed)       │ (None, 8, 1280)        │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_norm (TimeDistributed)    │ (None, 8, 1280)        │         5,120 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ lstm_1 (LSTM)                   │ (None, 8, 64)          │       344,320 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ lstm_2 (LSTM)                   │ (None, 32)             │        12,416 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 32)             │         1,056 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (Dropout)               │ (None, 32)             │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ output (Dense)                  │ (None, 8)              │           264 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
Total params: 2,621,160 (10.00 MB)
Trainable params: 360,616 (1.38 MB)
Non-trainable params: 2,260,544 (8.62 MB)
    """
    
    for line in model_summary.strip().split('\n'):
        doc.add_paragraph(line, style='Normal')
    
    # Subsection 4.2
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('4.2 Performance Comparison', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('Table 1: Optimizer Performance Summary', style='Normal')
    
    # Create table
    table = doc.add_table(rows=4, cols=5)
    table.style = 'Table Grid'
    
    # Header row
    header_cells = table.rows[0].cells
    headers = ['Optimizer', 'Final Val Accuracy', 'Best Val Accuracy', 'Test Accuracy', 'Training Time (min)']
    for i, header in enumerate(headers):
        header_cells[i].text = header
        header_cells[i].paragraphs[0].runs[0].bold = True
    
    # Data rows
    data = [
        ['ADAGRAD', '0.9907', '1.0000', '0.9907', '30.99'],
        ['ADAM', '0.9444', '0.9537', '0.9815', '33.86'],
        ['SGD', '0.7778', '0.8241', '0.8519', '32.98']
    ]
    
    for row_idx, row_data in enumerate(data, start=1):
        row_cells = table.rows[row_idx].cells
        for col_idx, cell_data in enumerate(row_data):
            row_cells[col_idx].text = cell_data
    
    # Image placeholders
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('[INSERT IMAGE 2 HERE: results/optimizer_comparison.png]', style='Normal')
    doc.add_paragraph('Caption: Direct comparison of validation accuracy across all three optimizers.', style='Normal')
    doc.add_paragraph()  # Empty line
    
    # Subsection 4.3
    doc.add_paragraph('4.3 Training Curves Analysis', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('[INSERT IMAGE 3 HERE: results/training_curves_adam.png]', style='Normal')
    doc.add_paragraph('Caption: Adam optimizer shows smooth convergence but slower validation improvement.', style='Normal')
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('[INSERT IMAGE 4 HERE: results/training_curves_sgd.png]', style='Normal')
    doc.add_paragraph('Caption: SGD exhibits more oscillation and slower convergence compared to adaptive methods.', style='Normal')
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('[INSERT IMAGE 5 HERE: results/training_curves_adagrad.png]', style='Normal')
    doc.add_paragraph('Caption: Adagrad demonstrates the most stable training and highest validation accuracy.', style='Normal')
    doc.add_paragraph()  # Empty line
    
    # Subsection 4.4
    doc.add_paragraph('4.4 Detailed Results', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    content_4_4 = """
Adam Optimizer:
• Final Training Accuracy: 0.7851
• Final Validation Accuracy: 0.9444
• Test Accuracy: 0.9815
• Training Time: 33.86 minutes

SGD Optimizer:
• Final Training Accuracy: 0.6597
• Final Validation Accuracy: 0.7778
• Test Accuracy: 0.8519
• Training Time: 32.98 minutes

Adagrad Optimizer:
• Final Training Accuracy: 0.7677
• Final Validation Accuracy: 0.9907
• Test Accuracy: 0.9907
• Training Time: 30.99 minutes
    """
    
    for line in content_4_4.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('[INSERT IMAGE 6 HERE: Confusion Matrix for Adagrad]', style='Normal')
    doc.add_paragraph('Caption: Confusion matrix showing excellent class-wise performance with Adagrad optimizer.', style='Normal')
    
    doc.add_page_break()
    
    # ============ SECTION 5 ============
    doc.add_paragraph('5. Discussion on Model Performance with Justification', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    content_5 = """
5.1 Optimizer Performance Ranking
1. Adagrad (Best): Achieved near-perfect validation accuracy (99.07%) and test accuracy (99.07%). Its adaptive learning rate per parameter works well for the sparse gradients typical in video sequences.
2. Adam (Good): Solid performance (94.44% val accuracy) with faster initial convergence but slightly lower final accuracy than Adagrad.
3. SGD (Worst): Struggled with convergence (77.78% val accuracy), showing the need for adaptive learning rates in this complex spatiotemporal task.

5.2 Why Adagrad Performed Best
• Sparse Gradient Adaptation: Video data often produces sparse activation patterns; Adagrad's parameter-specific learning rates handle this well.
• Stable Convergence: The monotonically decreasing learning rate prevents overshooting in later epochs.
• Effective for Frozen Backbone: With MobileNetV2 features fixed, the LSTM layers benefit from Adagrad's conservative updates.

5.3 Training Time Analysis
• Adagrad: Fastest (30.99 min) due to efficient convergence.
• SGD: Moderate (32.98 min) but with poor accuracy.
• Adam: Slowest (33.86 min) due to momentum and second-moment calculations.

5.4 Overfitting Observations
All models showed some training-validation gap:
• Adam: ~16% gap (0.7851 vs 0.9444)
• SGD: ~15% gap (0.6597 vs 0.7778)
• Adagrad: ~23% gap (0.7677 vs 0.9907)

The larger gap for Adagrad suggests it might benefit from stronger regularization, though its test accuracy remains excellent.

5.5 Practical Implications
For action recognition tasks:
• Use Adagrad when accuracy is paramount and training data is limited.
• Use Adam for faster initial prototyping or when training from scratch.
• Avoid plain SGD for video tasks without careful learning rate scheduling.
    """
    
    for line in content_5.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_page_break()
    
    # ============ SECTION 6 ============
    doc.add_paragraph('6. Conclusion', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    content_6 = """
This project successfully implemented a CNN-LSTM action recognition system and compared three optimization algorithms. Key findings:

1. The hybrid CNN-LSTM architecture effectively captures both spatial and temporal features for action recognition.
2. Adagrad outperformed both Adam and SGD for this specific task, achieving 99.07% test accuracy.
3. Adaptive optimizers (Adagrad, Adam) significantly outperform non-adaptive SGD for video sequence learning.
4. The model achieves excellent performance on UCF-101 subset, demonstrating practical viability for real-world applications.

Future Work:
• Extend to all 101 UCF-101 classes
• Experiment with Transformer-based temporal modeling
• Deploy to edge devices with quantization
• Test on real-time video streams
    """
    
    for line in content_6.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    doc.add_page_break()
    
    # ============ SECTION 7 ============
    doc.add_paragraph('7. Appendix', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    # Subsection 7.1
    doc.add_paragraph('7.1 Code Structure', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    code_structure = """
gzar/
├── config.yaml                 # Configuration file
├── src/
│   ├── data/
│   │   └── preprocess_ucf101.py  # Data preprocessing
│   ├── models/
│   │   └── cnn_lstm.py           # Model architecture
│   ├── training/
│   │   └── train.py              # Training pipeline
│   └── utils/
│       └── visualization.py      # Plot generation
├── notebooks/
│   └── milestone1.ipynb          # Main experiment notebook
└── results/                     # Generated results
    ├── training_curves_*.png
    ├── training_results_*.json
    └── optimizer_comparison.png
    """
    
    doc.add_paragraph(code_structure, style='Normal')
    
    # Subsection 7.2
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('7.2 Key Code Snippets', style='Heading1Style')
    doc.add_paragraph()  # Empty line
    
    doc.add_paragraph('Model Definition (cnn_lstm.py):', style='Normal')
    
    code_snippet_1 = """def create_cnn_lstm_model(seq_length=8, img_size=224, num_classes=4):
    # Input layer
    video_input = Input(shape=(seq_length, img_size, img_size, 3))
    
    # CNN Backbone (MobileNetV2)
    cnn_backbone = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
    cnn_backbone.trainable = False  # Freeze backbone
    
    # TimeDistributed CNN
    cnn_features = TimeDistributed(cnn_backbone)(video_input)
    
    # Batch Normalization
    normalized = TimeDistributed(BatchNormalization())(cnn_features)
    
    # LSTM layers
    lstm_out = LSTM(64, return_sequences=True)(normalized)
    lstm_out = LSTM(32, return_sequences=False)(lstm_out)
    
    # Classifier
    dense_out = Dense(32, activation='relu')(lstm_out)
    dropout_out = Dropout(0.5)(dense_out)
    output = Dense(num_classes, activation='softmax')(dropout_out)
    
    return Model(inputs=video_input, outputs=output)"""
    
    doc.add_paragraph(code_snippet_1, style='Normal')
    
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('Training Loop (train.py):', style='Normal')
    
    code_snippet_2 = """def train_model(optimizer_name='adam', epochs=30):
    # Load data
    train_seq, train_labels, val_seq, val_labels = load_preprocessed_data()
    
    # Create model
    model = create_cnn_lstm_model()
    
    # Select optimizer
    if optimizer_name == 'adam':
        optimizer = Adam(learning_rate=0.001)
    elif optimizer_name == 'sgd':
        optimizer = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    elif optimizer_name == 'adagrad':
        optimizer = Adagrad(learning_rate=0.01)
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.TopKCategoricalAccuracy(k=2)]
    )
    
    # Train
    history = model.fit(
        train_seq, train_labels,
        validation_data=(val_seq, val_labels),
        epochs=epochs,
        batch_size=2,
        callbacks=[early_stopping, lr_scheduler]
    )
    
    return model, history"""
    
    doc.add_paragraph(code_snippet_2, style='Normal')
    
    doc.add_page_break()
    
    # ============ SECTION 8 ============
    doc.add_paragraph('8. References', style='TitleStyle')
    doc.add_paragraph()  # Empty line
    
    references = """
1. Soomro, K., Zamir, A. R., & Shah, M. (2012). UCF101: A Dataset of 101 Human Actions Classes From Videos in The Wild.
2. Howard, A. G., et al. (2017). MobileNetV2: Inverted Residuals and Linear Bottlenecks.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory.
4. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization.
5. Duchi, J., Hazan, E., & Singer, Y. (2011). Adaptive Subgradient Methods for Online Learning and Stochastic Optimization.
    """
    
    for line in references.strip().split('\n'):
        if line.strip():
            doc.add_paragraph(line.strip(), style='Normal')
        else:
            doc.add_paragraph()  # Empty line
    
    # ============ FINAL SECTION ============
    doc.add_paragraph()  # Empty line
    doc.add_paragraph()  # Empty line
    doc.add_paragraph('END OF REPORT', style='TitleStyle').alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    # Save document
    filename = f'Milestone1_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.docx'
    doc.save(filename)
    print(f"✓ Report generated successfully: {filename}")
    print(f"✓ File size: {os.path.getsize(filename) / 1024:.2f} KB")
    
    return filename

def main():
    """
    Main function to generate the report
    """
    print("=" * 60)
    print("Milestone 1 Report Generator")
    print("=" * 60)
    print("\nThis script will generate a complete Word document report.")
    print("\nFeatures:")
    print("• Title page with course information")
    print("• Table of contents")
    print("• All 8 required sections")
    print("• Image placeholders with instructions")
    print("• Tables with results")
    print("• Proper formatting and styles")
    
    input("\nPress Enter to generate the report...")
    
    try:
        report_file = create_milestone_report()
        
        print("\n" + "=" * 60)
        print("NEXT STEPS:")
        print("=" * 60)
        print("\n1. Open the generated Word document")
        print("2. Insert your personal information on the title page")
        print("3. Insert the following images at the marked locations:")
        print("   a. Model architecture diagram (create or screenshot)")
        print("   b. results/optimizer_comparison.png")
        print("   c. results/training_curves_adam.png")
        print("   d. results/training_curves_sgd.png")
        print("   e. results/training_curves_adagrad.png")
        print("   f. Confusion matrix (generate using provided code)")
        print("\n4. Generate a Table of Contents in Word:")
        print("   • Go to References → Table of Contents")
        print("   • Select 'Automatic Table 2'")
        print("\n5. Add page numbers:")
        print("   • Go to Insert → Page Number")
        print("   • Choose 'Bottom of Page' → 'Plain Number 2'")
        print("\n6. Save final version as PDF for submission")
        
        print(f"\n✓ Your report is ready: {report_file}")
        
    except Exception as e:
        print(f"\n✗ Error generating report: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure python-docx is installed: pip install python-docx")
        print("2. Run in a directory where you have write permissions")
        print("3. Check Python version (requires Python 3.6+)")

if __name__ == "__main__":
    main()