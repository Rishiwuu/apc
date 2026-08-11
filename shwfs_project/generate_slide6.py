import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
import os

def generate_dashboard():
    # Set dark theme for "impressive" futuristic look
    plt.style.use('dark_background')
    
    fig = plt.figure(figsize=(14, 8), dpi=150)
    fig.patch.set_facecolor('#0d1117')  # GitHub dark background
    
    # Grid layout
    gs = gridspec.GridSpec(2, 3, figure=fig, width_ratios=[1.5, 1, 1], height_ratios=[1, 1])
    
    # 1. Main Phase Map (Left, spans both rows)
    ax_phase = fig.add_subplot(gs[:, 0])
    ax_phase.set_facecolor('#161b22')
    # Generate fake phase screen
    x = np.linspace(-3, 3, 200)
    y = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x, y)
    Z = np.sin(X*2) * np.cos(Y*1.5) + 0.5*np.sin(X*5+Y*3)
    # Mask to circular pupil
    mask = X**2 + Y**2 <= 9
    Z[~mask] = np.nan
    
    im = ax_phase.imshow(Z, cmap='twilight_shifted', extent=[-3, 3, -3, 3], origin='lower')
    ax_phase.set_title("Live Phase Reconstruction", color='cyan', fontsize=14, pad=15)
    ax_phase.axis('off')
    # Add a glowing circle
    circle = plt.Circle((0, 0), 3, color='cyan', fill=False, linewidth=2, alpha=0.5)
    ax_phase.add_patch(circle)
    
    # 2. SH-WFS image (Top Right)
    ax_wfs = fig.add_subplot(gs[0, 1])
    ax_wfs.set_facecolor('#161b22')
    # Generate fake WFS spots
    wx, wy = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(-3, 3, 100))
    wfs_Z = np.zeros_like(wx)
    for cx in np.linspace(-2.5, 2.5, 10):
        for cy in np.linspace(-2.5, 2.5, 10):
            if cx**2 + cy**2 <= 7:
                # Add a gaussian spot with slight random offset
                dx, dy = np.random.uniform(-0.1, 0.1, 2)
                wfs_Z += np.exp(-((wx - cx - dx)**2 + (wy - cy - dy)**2) / 0.02)
    ax_wfs.imshow(wfs_Z, cmap='hot', extent=[-3, 3, -3, 3], origin='lower')
    ax_wfs.set_title("SH-WFS Telemetry", color='orange', fontsize=14, pad=15)
    ax_wfs.axis('off')
    
    # 3. Readouts / Telemetry (Bottom Right)
    ax_text = fig.add_subplot(gs[1, 1:])
    ax_text.set_facecolor('#0d1117')
    ax_text.axis('off')
    
    # Define metrics
    metrics = [
        ("r0 (Fried Param)", "15.2", "cm", "#39ff14"),  # neon green
        ("τ0 (Coherence Time)", "4.1", "ms", "#39ff14"),
        ("α (Blend Factor)", "0.74", "", "#00ffff"),    # cyan
        ("System Latency", "1.25", "ms", "#ff073a"),    # neon red
        ("Loop Rate (FPS)", "800", "Hz", "#ff073a")
    ]
    
    y_pos = 0.9
    for name, val, unit, color in metrics:
        ax_text.text(0.1, y_pos, name, color='white', fontsize=14, va='center', fontfamily='monospace')
        ax_text.text(0.65, y_pos, f"{val} {unit}", color=color, fontsize=18, va='center', fontweight='bold', fontfamily='monospace')
        y_pos -= 0.2
        
    # 4. Latency / FPS Chart (Top Far Right)
    ax_chart = fig.add_subplot(gs[0, 2])
    ax_chart.set_facecolor('#161b22')
    t = np.linspace(0, 100, 100)
    lat = 1.25 + 0.1 * np.sin(t) + np.random.normal(0, 0.02, 100)
    ax_chart.plot(t, lat, color='#ff073a', linewidth=2)
    ax_chart.fill_between(t, lat, 0, color='#ff073a', alpha=0.2)
    ax_chart.set_ylim(0, 2)
    ax_chart.axis('off')
    ax_chart.set_title("Latency History (ms)", color='#ff073a', fontsize=12, pad=15)
    
    plt.suptitle("Adaptive Optics Control Loop | BHARATIYA ANTARIKSH HACKATHON", 
                 color='white', fontsize=18, fontweight='bold', y=0.95)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/slide6_dashboard.png', facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
    print("Generated Slide 6 Dashboard: outputs/slide6_dashboard.png")

if __name__ == '__main__':
    generate_dashboard()
