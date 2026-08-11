import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def draw_wireframe():
    fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
    ax.set_facecolor('#f5f5f5')
    
    # Main Window Box
    window = patches.Rectangle((0, 0), 100, 100, linewidth=2, edgecolor='#333333', facecolor='#ffffff')
    ax.add_patch(window)
    
    # Header
    header = patches.Rectangle((0, 92), 100, 8, linewidth=2, edgecolor='#333333', facecolor='#e0e0e0')
    ax.add_patch(header)
    ax.text(50, 96, "Adaptive Optics Console", ha='center', va='center', fontsize=16, fontweight='bold', color='#333333')
    
    def draw_placeholder(x, y, w, h, label):
        rect = patches.Rectangle((x, y), w, h, linewidth=1.5, edgecolor='#888888', facecolor='#f9f9f9')
        ax.add_patch(rect)
        # Draw the "X" for image placeholder
        ax.plot([x, x+w], [y, y+h], color='#cccccc', linewidth=1)
        ax.plot([x, x+w], [y+h, y], color='#cccccc', linewidth=1)
        # Background for text so it's readable
        ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=12, fontweight='bold',
                color='#555555', bbox=dict(facecolor='#f9f9f9', edgecolor='none', pad=2))

    # Top Row: 4 image placeholders
    pad = 2
    y_top = 62
    h_top = 26
    w_top = (100 - 5 * pad) / 4
    
    x_curr = pad
    for label in ["SH-WFS Camera", "Phase Heatmap", "Corrected Wavefront", "Residual Error"]:
        draw_placeholder(x_curr, y_top, w_top, h_top, label)
        x_curr += w_top + pad

    # Second Row: Metrics
    y_metrics = 50
    h_metrics = 10
    rect_m = patches.Rectangle((pad, y_metrics), 100-2*pad, h_metrics, linewidth=1.5, edgecolor='#888888', facecolor='#ffffff')
    ax.add_patch(rect_m)
    
    metrics = ["r₀", "τ₀", "Prediction Confidence", "FPS", "Latency"]
    spacing = (100 - 2*pad) / len(metrics)
    for i, m in enumerate(metrics):
        x_m = pad + (i + 0.5) * spacing
        ax.text(x_m, y_metrics + h_metrics*0.65, m, ha='center', va='center', fontsize=11, color='#666666')
        ax.text(x_m, y_metrics + h_metrics*0.3, "[ Value ]", ha='center', va='center', fontsize=12, fontweight='bold', color='#333333')
        if i < len(metrics) - 1:
            ax.plot([pad + (i+1)*spacing, pad + (i+1)*spacing], [y_metrics+2, y_metrics+h_metrics-2], color='#dddddd', linewidth=1)

    # Third Row: Pipeline Status
    y_status = 38
    h_status = 10
    rect_s = patches.Rectangle((pad, y_status), 100-2*pad, h_status, linewidth=1.5, edgecolor='#888888', facecolor='#ffffff')
    ax.add_patch(rect_s)
    ax.text(pad+2, y_status + h_status/2, "Pipeline Status:", ha='left', va='center', fontsize=12, fontweight='bold', color='#555555')
    
    # Draw simple progress/status blocks
    for i in range(5):
        block = patches.Rectangle((30 + i*13, y_status+2), 11, h_status-4, linewidth=1, edgecolor='#aaaaaa', facecolor='#e6e6e6')
        ax.add_patch(block)
        ax.text(30 + i*13 + 5.5, y_status+h_status/2, f"Stage {i+1}", ha='center', va='center', fontsize=9, color='#777777')

    # Fourth Row: Live Error Graph
    y_graph = 4
    h_graph = 32
    rect_g = patches.Rectangle((pad, y_graph), 100-2*pad, h_graph, linewidth=1.5, edgecolor='#888888', facecolor='#ffffff')
    ax.add_patch(rect_g)
    
    # Draw mock graph axes and line
    ax.text(50, y_graph + h_graph - 4, "Live Error Graph", ha='center', va='center', fontsize=12, fontweight='bold', color='#555555')
    
    ax.plot([pad+5, pad+5], [y_graph+5, y_graph+h_graph-8], color='#999999', linewidth=1.5) # Y axis
    ax.plot([pad+5, 100-pad-5], [y_graph+5, y_graph+5], color='#999999', linewidth=1.5)     # X axis
    
    # Zig-zag line for graph
    import numpy as np
    x_line = np.linspace(pad+5, 100-pad-5, 20)
    y_line = y_graph+5 + (h_graph-15) * (0.5 + 0.3 * np.sin(x_line*0.5) + np.random.uniform(-0.1, 0.1, len(x_line)))
    ax.plot(x_line, y_line, color='#666666', linewidth=2, marker='o', markersize=4)

    # Clean up axes
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.axis('off')
    
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/slide6_wireframe.png', bbox_inches='tight', facecolor='#f5f5f5')
    print("Generated Slide 6 Wireframe: outputs/slide6_wireframe.png")

if __name__ == '__main__':
    draw_wireframe()
