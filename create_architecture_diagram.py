# create_architecture_diagram_fixed.py
import matplotlib.pyplot as plt
import os

def create_model_diagram():
    try:
        # Create figure
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111)
        
        # Define layers with positions and colors
        layers = [
            ("Input\n8×224×224×3", 0.5, 0.9, '#4CAF50'),
            ("MobileNetV2\n(Frozen, Pretrained)", 0.5, 0.75, '#2196F3'),
            ("Global Avg Pool\n8×1280 features", 0.5, 0.6, '#9C27B0'),
            ("LSTM\n64 units", 0.5, 0.45, '#FF9800'),
            ("LSTM\n32 units", 0.5, 0.3, '#FF9800'),
            ("Dense(32)\n+ Dropout(0.5)", 0.5, 0.15, '#F44336'),
            ("Output\n4 classes", 0.5, 0.0, '#E91E63')
        ]
        
        # Draw each layer
        for i, (text, x, y, color) in enumerate(layers):
            # Draw text box
            ax.text(x, y, text, 
                    ha='center', va='center', 
                    bbox=dict(
                        boxstyle='round,pad=0.5', 
                        facecolor=color, 
                        edgecolor='black', 
                        linewidth=2,
                        alpha=0.8
                    ),
                    fontsize=11, 
                    fontweight='bold', 
                    color='white',
                    fontfamily='sans-serif')
            
            # Draw connecting arrows
            if i < len(layers) - 1:
                ax.arrow(
                    x, y-0.05, 0, -0.08, 
                    head_width=0.02, 
                    head_length=0.02,
                    fc='black', 
                    ec='black', 
                    linewidth=2,
                    length_includes_head=True
                )
        
        # Add section labels
        ax.text(0.15, 0.82, "Spatial\nFeature\nExtraction", 
                fontsize=10, style='italic', color='blue', fontweight='bold')
        ax.text(0.15, 0.4, "Temporal\nSequence\nModeling", 
                fontsize=10, style='italic', color='orange', fontweight='bold')
        ax.text(0.15, 0.12, "Classification", 
                fontsize=10, style='italic', color='red', fontweight='bold')
        
        # Format the plot
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.1, 1)
        ax.axis('off')
        ax.set_title('CNN-LSTM Hybrid Architecture for Action Recognition', 
                     fontsize=16, fontweight='bold', pad=25)
        
        # Save the figure
        output_file = 'model_architecture_diagram.png'
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        
        # Show the figure (comment out if running on server)
        plt.show()
        
        # Print success message
        file_path = os.path.abspath(output_file)
        print("=" * 60)
        print("SUCCESS: Model Architecture Diagram Generated!")
        print("=" * 60)
        print(f"✓ File saved as: {output_file}")
        print(f"✓ File location: {file_path}")
        print(f"✓ File size: {os.path.getsize(output_file) / 1024:.1f} KB")
        print("\n✓ Now insert this image into your Word report:")
        print("  1. Open your Word document")
        print("  2. Go to Insert → Pictures → This Device")
        print("  3. Select 'model_architecture_diagram.png'")
        print("  4. Center align and add caption: 'Figure 1: Model Architecture'")
        print("=" * 60)
        
        return file_path
        
    except Exception as e:
        print(f"✗ Error: {e}")
        print("\nTroubleshooting steps:")
        print("1. Install matplotlib: pip install matplotlib")
        print("2. Make sure you're in the correct directory")
        print("3. Check Python version (3.6+)")
        return None

if __name__ == "__main__":
    # Check if matplotlib is installed
    try:
        import matplotlib
        print("Matplotlib is installed. Generating diagram...")
        create_model_diagram()
    except ImportError:
        print("Matplotlib not found. Installing...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "matplotlib"])
        print("Installation complete. Running script...")
        create_model_diagram()