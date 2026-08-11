import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

def generate_architecture():
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    ax.set_facecolor('white')
    
    stages = [
        "1. Optical Feed\n(Turbulence)",
        "2. SH-WFS Frame\nCapture",
        "3. Background/Noise\nSubtraction",
        "4. Vectorized\nCentroiding",
        "5. Reference Grid\nCalibration",
        "6. Fried-Geometry\nZonal Recon.",
        "7. Zernike Modal\nDecomposition",
        "8. r0 / τ0\nAtmospheric Est.",
        "9. GRU Time-Series\nPredictor",
        "10. Adaptive α\nBlend Controller",
        "11. Coupling-Aware\nDM Fit",
        "12. Deformable\nMirror Actuation"
    ]
    
    # 3 rows, 4 columns
    cols = 4
    rows = 3
    
    # Centers of the boxes
    x_spacing = 4
    y_spacing = 3
    
    box_w = 2.8
    box_h = 1.3
    
    centers = []
    # Row 0: left to right
    for c in range(cols):
        centers.append((c * x_spacing, 2 * y_spacing))
    # Row 1: right to left
    for c in range(cols-1, -1, -1):
        centers.append((c * x_spacing, 1 * y_spacing))
    # Row 2: left to right
    for c in range(cols):
        centers.append((c * x_spacing, 0 * y_spacing))
        
    for i, (text, center) in enumerate(zip(stages, centers)):
        x, y = center
        # Draw box
        box = FancyBboxPatch((x - box_w/2, y - box_h/2), box_w, box_h, 
                             boxstyle="round,pad=0.2", 
                             ec="#0366d6", fc="#f1f8ff", lw=2)
        ax.add_patch(box)
        # Add text
        ax.text(x, y, text, ha='center', va='center', fontsize=12, fontweight='bold', color='#24292e')
        
        # Draw arrow to next
        if i < len(centers) - 1:
            next_x, next_y = centers[i+1]
            if next_y == y: # Same row
                if next_x > x:
                    arrow = FancyArrowPatch((x + box_w/2, y), (next_x - box_w/2, y),
                                            arrowstyle='-|>', mutation_scale=20, color='#0366d6', lw=2)
                else:
                    arrow = FancyArrowPatch((x - box_w/2, y), (next_x + box_w/2, y),
                                            arrowstyle='-|>', mutation_scale=20, color='#0366d6', lw=2)
            else: # Go down
                arrow = FancyArrowPatch((x, y - box_h/2), (x, next_y + box_h/2),
                                        arrowstyle='-|>', mutation_scale=20, color='#0366d6', lw=2)
            ax.add_patch(arrow)
            
    # Feedback loop arrow from 12 back to 1
    arrow_fb1 = FancyArrowPatch((centers[-1][0], centers[-1][1] - box_h/2 - 0.2), 
                                (centers[-1][0], centers[-1][1] - box_h),
                                arrowstyle='-', color='crimson', lw=2, linestyle='--')
    
    arrow_fb2 = FancyArrowPatch((centers[-1][0], centers[-1][1] - box_h),
                                (centers[0][0] - box_w*1.2, centers[-1][1] - box_h),
                                arrowstyle='-', color='crimson', lw=2, linestyle='--')
                                
    arrow_fb3 = FancyArrowPatch((centers[0][0] - box_w*1.2, centers[-1][1] - box_h),
                                (centers[0][0] - box_w*1.2, centers[0][1]),
                                arrowstyle='-', color='crimson', lw=2, linestyle='--')
                                
    arrow_fb4 = FancyArrowPatch((centers[0][0] - box_w*1.2, centers[0][1]),
                                (centers[0][0] - box_w/2 - 0.2, centers[0][1]),
                                arrowstyle='-|>', mutation_scale=20, color='crimson', lw=2, linestyle='--')
    ax.add_patch(arrow_fb1)
    ax.add_patch(arrow_fb2)
    ax.add_patch(arrow_fb3)
    ax.add_patch(arrow_fb4)
    
    ax.text(centers[-1][0]/2, centers[-1][1] - box_h + 0.2, "Optical Feedback Loop", 
            ha='center', va='bottom', color='crimson', fontsize=14, fontweight='bold', style='italic')
            
    ax.set_xlim(-box_w*2, (cols-1)*x_spacing + box_w*1.5)
    ax.set_ylim(-box_h*1.8, 2*y_spacing + box_h*1.5)
    ax.axis('off')
    
    plt.title("Full 12-Stage Adaptive Optics Pipeline Architecture", fontsize=20, fontweight='bold', pad=30)
    plt.tight_layout()
    
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/slide7_architecture.png', bbox_inches='tight')
    print("Generated Slide 7 Architecture: outputs/slide7_architecture.png")

if __name__ == '__main__':
    generate_architecture()
