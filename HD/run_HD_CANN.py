from HD_CANN import HD_CANN

import numpy as np
from matplotlib import pyplot as plt
import os

# Set the path to save figures
save_dir = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(save_dir, exist_ok=True)

# Create figure with 3 rows: activity evolution, final profiles, and ring plots
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

# Parameters
numT=100
k_values = [0.7, 0.7, 0.7]
HD_angles = [np.pi/2, np.pi, 3*np.pi/2]  # Head direction angles in radians, equivalent to 90°, 180°, and 270°
HD_series = [np.ones(numT)*angle for angle in HD_angles]  # Series of head direction angles
# HD_series = [np.random.uniform(-np.pi, np.pi, numT) for _ in HD_angles]
colors = ['blue', 'green', 'red']


# Run simulations for different k values
for i, k in enumerate(k_values):
    print(f"Running simulation with k = {k}")
    HD_array = HD_series[i]  # Use the corresponding head direction series for this k
    
    # Convert array to function
    def HD_func(t):
        time_index = int(t)
        if time_index < len(HD_array):
            return HD_array[time_index]
        else:
            return HD_array[-1]

    # Create network
    can = HD_CANN(n_cells=100, k=k, tau=100.0)
    
    # Initialize with a bump at different angles
    initial_activity = can.create_bump_activity(HD_array[0], width=0.5, amplitude=1.0) #currently this sets the initial activity to a bump at the first HD angle

    #     # Create two bumps at different locations
    # bump1 = can.create_bump_activity(np.pi/4, width=0.3, amplitude=1.0)    # 45°
    # bump2 = can.create_bump_activity(3*np.pi/4, width=0.3, amplitude=0.8)  # 135°
    
    # initial_activity = bump1 + bump2
    can.reset_network(initial_activity)
    
    # Simulate without angular velocity
    t, activity_history = can.simulate(duration=numT, HD = HD_func, dt=1)
    
    # Plot activity over time (top row)
    im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                        extent=[0, t[-1], 0, 360], cmap='hot')
    axes[0, i].set_title(f'Activity Evolution (k={k})')
    axes[0, i].set_xlabel('Time (ms)')
    axes[0, i].set_ylabel('Cells ~ preferred direction (degrees)')
    plt.colorbar(im, ax=axes[0, i])
    
    # Plot final activity profile (middle row)
    axes[1, i].plot(np.degrees(can.theta), activity_history[-1], 
                color=colors[i], linewidth=2, label=f'k={k}')
    axes[1, i].set_title(f'Final Activity Profile (k={k})')
    axes[1, i].set_xlabel('Preferred Direction (degrees)')
    axes[1, i].set_ylabel('Activity')
    axes[1, i].grid(True, alpha=0.3)
    
    # Create ring plot (bottom row)
    ax_ring = axes[2, i]
    
    # Convert to polar coordinates for ring visualization
    # Use the final activity state
    final_activity = activity_history[-1]
    
    # Create polar plot
    ax_ring.remove()  # Remove the cartesian axes
    ax_ring = fig.add_subplot(3, 3, 7+i, projection='polar')
    
    # Convert angles to [0, 2π] range for polar plot
    theta_polar = can.theta #+ np.pi  # Shift from [-π, π] to [0, 2π]
    
    # Plot activity as radial bars
    bars = ax_ring.bar(theta_polar, final_activity, width=2*np.pi/can.n_cells, 
                      bottom=0.0, alpha=0.7, color=colors[i])
    
    # Plot average activity over time as a line
    avg_activity = np.mean(activity_history, axis=1)
    time_normalized = t / t[-1] * np.max(final_activity) * 0.5  # Scale for visualization
    
    # Add a circle showing average activity level
    circle_radius = np.mean(final_activity)
    circle = plt.Circle((0, 0), circle_radius, fill=False, color='black', 
                       linestyle='--', linewidth=2, transform=ax_ring.transData._b)
    
    # Customize ring plot
    ax_ring.set_title(f'Final Activity Ring (k={k})', pad=20)
    ax_ring.set_ylim(0, np.max(final_activity) * 1.2)
    ax_ring.set_theta_zero_location('N')  # 0 degrees at top
    ax_ring.set_theta_direction(-1)  # Clockwise
    
    # Add radial grid
    ax_ring.grid(True, alpha=0.3)
    
    # Mark the HD input direction
    hd_polar = HD_angles[i] + np.pi  # Convert to polar coordinates
    ax_ring.arrow(hd_polar, 0, 0, np.max(final_activity) * 1.1, 
                 head_width=0.1, head_length=np.max(final_activity) * 0.05, 
                 fc='red', ec='red', linewidth=3, alpha=0.8)
    
    # Calculate population vector
    pop_angle, pop_mag = can.get_population_vector(activity_history[-1])
    print(f"k={k}: Population vector angle = {np.degrees(pop_angle):.1f}°, "
        f"magnitude = {pop_mag:.2f}")
    
    # Mark population vector direction
    pop_polar = pop_angle + np.pi
    ax_ring.arrow(pop_polar, 0, 0, pop_mag * 0.8, 
                 head_width=0.1, head_length=pop_mag * 0.05, 
                 fc='yellow', ec='orange', linewidth=2, alpha=0.9)

# Add legend for arrows
legend_elements = [
    plt.Line2D([0], [0], color='red', lw=3, label='HD Input Direction'),
    plt.Line2D([0], [0], color='orange', lw=2, label='Population Vector')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "hd_cann_simulation_with_rings_many_HDs.png"), 
           bbox_inches='tight', dpi=300)
# plt.show()



# def create_ring_animation(can, activity_history, t, HD_angle, save_path):
#     """Create an animated ring plot showing activity evolution - SSH compatible"""
#     import matplotlib
#     matplotlib.use('Agg')  # Ensure non-interactive backend
#     import matplotlib.animation as animation
#     import matplotlib.pyplot as plt
    
#     fig, ax = plt.subplots(subplot_kw=dict(projection='polar'), figsize=(8, 8))
    
#     theta_polar = can.theta + np.pi
#     bars = ax.bar(theta_polar, activity_history[0], width=2*np.pi/can.n_cells, 
#                  bottom=0.0, alpha=0.7)
    
#     ax.set_ylim(0, np.max(activity_history) * 1.2)
#     ax.set_title('HD Ring Activity Evolution')
#     ax.set_theta_zero_location('N')
#     ax.set_theta_direction(-1)
    
#     # Mark HD input direction
#     hd_polar = HD_angle + np.pi
#     arrow = ax.arrow(hd_polar, 0, 0, np.max(activity_history) * 1.1, 
#                     head_width=0.1, head_length=np.max(activity_history) * 0.05, 
#                     fc='red', ec='red', linewidth=3, alpha=0.8)
    
#     def animate(frame):
#         for bar, height in zip(bars, activity_history[frame]):
#             bar.set_height(height)
#         ax.set_title(f'HD Ring Activity (t = {t[frame]:.1f} ms)')
#         return bars
    
#     # Create animation with explicit writer
#     Writer = animation.writers['pillow']
#     writer = Writer(fps=20, metadata=dict(artist='HD_CANN'), bitrate=1800)
    
#     anim = animation.FuncAnimation(fig, animate, frames=len(t), 
#                                   interval=50, blit=False, repeat=True)
    
#     try:
#         anim.save(save_path, writer=writer)
#         print(f"Animation saved successfully to {save_path}")
#     except Exception as e:
#         print(f"Failed to save animation: {e}")
#         # Fallback: save static frames instead
#         for i in range(0, len(t), 10):  # Every 10th frame
#             animate(i)
#             plt.savefig(save_path.replace('.gif', f'_frame_{i:03d}.png'), dpi=150)
    
#     plt.close(fig)

# create_ring_animation(can, activity_history, t, HD_angles[i], 
#                      os.path.join(save_dir, f"ring_animation_k{k}.gif"))
