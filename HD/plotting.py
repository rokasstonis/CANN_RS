import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy import stats
import numpy as np
import os
from IPython.display import HTML
# from numba import jit
plt.rcParams['animation.embed_limit'] = 200.0  # value in MB

def plot_hd_cann_results(
    t, activity_histories, can_list, 
    colors, save_dir = None, filename="hd_cann_plot.png"
):
    """
    Plots activity evolution, averaged activity profile, and ring plots for multiple CANN simulations.

    Parameters
    ----------
    t : array
        Time points array.
    activity_histories : list of np.ndarray
        List of activity histories for each simulation (shape: [n_time, n_cells]).
    adaptation_histories : list of np.ndarray
        List of adaptation histories for each simulation (shape: [n_time, n_cells]).
    can_list : list of HD_CANN
        List of HD_CANN objects used in the simulations.
    HD_angles : list
        List of HD angles (in radians) for each simulation.
    onsets : list
        List of onset times for each simulation.
    colors : list
        List of colors for each simulation.
    save_dir : str
        Directory to save the figure.
    filename : str
        Name of the output file.
    """


    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    for i, (activity_history, can) in enumerate(zip(activity_histories, can_list)):
        # Activity evolution (top row)
        im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                               extent=[0, t[-1], 0, 360], cmap='hot')
        axes[0, i].set_title('Activity Evolution')
        axes[0, i].set_xlabel('Time (ms)')
        axes[0, i].set_ylabel('Cells ~ preferred direction (degrees)')
        plt.colorbar(im, ax=axes[0, i])

        # Averaged activity profile (middle row)
        avg_profile = stats.circmean(activity_history, axis=0)
        axes[1, i].plot(np.degrees(can.theta), avg_profile, 
                        color=colors[i], linewidth=2)
        axes[1, i].set_title('Averaged Activity Profile')
        axes[1, i].set_xlabel('Preferred Direction (degrees)')
        axes[1, i].set_ylabel('Activity')
        axes[1, i].grid(True, alpha=0.3)

        # Ring plot (bottom row)
        ax_ring = axes[2, i]
        ax_ring.remove()
        ax_ring = fig.add_subplot(3, 3, 7+i, projection='polar')
        theta_polar = can.theta
        bars = ax_ring.bar(theta_polar, avg_profile, width=2*np.pi/can.n_cells, 
                           bottom=0.0, alpha=0.7, color=colors[i])

        # # Add a circle showing average activity level
        # circle_radius = stats.circmean(avg_profile, axis=0)
        # circle = plt.Circle((0, 0), circle_radius, fill=False, color='black', 
        #                     linestyle='--', linewidth=2, transform=ax_ring.transData._b)
        # ax_ring.add_patch(circle)

        ax_ring.set_title('Final Activity distribution', pad=20)
        ax_ring.set_ylim(0, np.max(avg_profile) * 1.2)
        ax_ring.set_theta_zero_location('N')
        ax_ring.set_theta_direction(-1)
        ax_ring.grid(True, alpha=0.3)

        # Population vector
        pop_angle, pop_mag = can.get_population_vector(avg_profile)
        ax_ring.arrow(pop_angle, 0, 0, pop_mag * 0.8, 
                      head_width=0.1, head_length=pop_mag * 0.05, 
                      fc='yellow', ec='orange', linewidth=2, alpha=0.9)

    legend_elements = [
        plt.Line2D([0], [0], color='orange', lw=2, label='Population Vector')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, filename), bbox_inches='tight', dpi=300)
        plt.close(fig)
    else:
        plt.show()



def animate_ring_activity(activity_history, theta, save_path=None, fps=30):
    """
    Create an animation of activity on a ring of cells.

    Parameters
    ----------
    activity_history : np.ndarray
        Shape (n_time, n_cells), activity of each cell over time.
    theta : np.ndarray
        Shape (n_cells,), preferred direction of each cell in radians.
    save_path : str
        Output video file path.
    fps : int
        Frames per second for the video.
    """
    n_time, n_cells = activity_history.shape
    max_activity = np.max(activity_history)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
    scat = ax.scatter(theta, np.ones_like(theta), s=100, c='blue', cmap='hot', vmin=0, vmax=max_activity)
    ax.set_ylim(0, 1.2)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.set_title("Ring Attractor Activity")

    def update(frame):
        activities = activity_history[frame]
        scat.set_array(activities)
        scat.set_sizes(50 + 200 * activities / max_activity)  # Size reflects activity
        ax.set_title(f"t = {frame}")
        return scat,

    ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=True)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer='ffmpeg', fps=fps)
        plt.close(fig)
        print(f"Saved animation to {save_path}")#
    else:
        ani.show()

def animate_ring_activity_notebook(activity_history, theta, fps=30):
    """
    Display an animation of activity on a ring of cells inline in a Jupyter notebook.
    """
    n_time, _ = activity_history.shape
    print(f"Animating {n_time} time steps with {len(theta)} cells at {fps} FPS")
    max_activity = np.max(activity_history)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
    scat = ax.scatter(theta, np.ones_like(theta), s=100, c='blue', cmap='hot', vmin=0, vmax=max_activity)
    ax.set_ylim(0, 1.2)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.set_title("Ring Attractor Activity")

    def update(frame):
        activities = activity_history[frame]
        scat.set_array(activities)
        scat.set_sizes(50 + 200 * activities / max_activity)
        ax.set_title(f"t = {frame}")
        return scat,

    ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=True)
    plt.close(fig)  # Prevent duplicate static plot
    return HTML(ani.to_jshtml())

def animate_ring_activity_notebook_point(activity_history, theta, hd_values, fps=30, save_path=None):
    """
    Display an animation of activity on a ring of cells inline in a Jupyter notebook.
    Includes an arrow showing the current head direction.
    
    Parameters:
    - activity_history: numpy array of shape (n_time, n_cells) with activity values
    - theta: numpy array of shape (n_cells,) with angle positions of cells
    - hd_values: numpy array of shape (n_time,) with head direction angles at each time step
    - fps: frames per second for animation
    """
    n_time, _ = activity_history.shape
    print(f"Animating {n_time} time steps with {len(theta)} cells at {fps} FPS")
    
    if len(hd_values) != n_time:
        raise ValueError("hd_values length must match activity_history time dimension")
    
    max_activity = np.max(activity_history)
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
    
    # Plot the cell activities
    scat = ax.scatter(theta, np.ones_like(theta), s=100, c = 'red', cmap='hot', vmin=0, vmax=max_activity)
    
    # Add a fixed-length arrow for head direction (length = 1)
    arrow = ax.arrow(0, 0, 0, 1, width=0.02, color='grey', alpha=0.7, 
                     head_width=0.1, head_length=0.1, zorder=10)
    
    ax.set_ylim(0, 1.2)
    ax.set_yticklabels([])
    ax.set_xticklabels([])
    ax.set_title("Ring Attractor Activity")

    # Container to hold the current arrow artist
    current_arrow = [arrow]

    def update(frame):
        # Update cell activities
        activities = activity_history[frame]
        scat.set_array(activities)
        scat.set_sizes(50 + 200 * activities / max_activity)
        
        # Update head direction arrow
        current_hd = hd_values[frame]
        
        # Remove previous arrow
        current_arrow[0].remove()
        
        # Create new arrow at current HD (fixed length = 1)
        new_arrow = ax.arrow(current_hd, 0, 0, 1, width=0.02, color='grey', alpha=0.7,
                             head_width=0.1, head_length=0.1, zorder=10)
        current_arrow[0] = new_arrow
        
        ax.set_title(f"t = {frame}")
        return scat, new_arrow
        
    ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=False)
    
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        ani.save(save_path, writer='ffmpeg', fps=fps)
        plt.close(fig)
        print(f"Saved animation to {save_path}")
        return None
    else:
        plt.close(fig)
        return HTML(ani.to_jshtml())
    

from scipy.interpolate import interp1d

def interpolate_to_common_grid(curve, original_angles, common_angles):
    f = interp1d(original_angles, curve, kind='cubic', fill_value='extrapolate')
    return f(common_angles)


# @jit
def find_best_shift_interp(curve1, angles1, curve2, angles2, n_cells = 100, steps=360, period = 2 * np.pi):
    """
    Interpolates both curves to a common grid and finds the shift that maximizes
    Pearson correlation by circularly shifting one of them.
    
    Parameters:
    - curve1, curve2: arrays of activity values
    - angles1, angles2: corresponding angles (in radians), must be 1D arrays
    - n_cells: number of cells in the ring (for common grid, default is 100),
    - steps: number of shift steps (higher = finer resolution)
    - period: period of the circular shift (default is 2 * pi for radians)
    
    Returns:
    - best_shift_angle: angle (in radians) for best alignment
    - max_corr: maximum Pearson correlation
    """
    # Ensure unique angles for curve1
    unique_angles1, unique_indices1 = np.unique(angles1, return_index=True)
    curve1_unique = curve1[unique_indices1]

    # Ensure unique angles for curve2
    unique_angles2, unique_indices2 = np.unique(angles2, return_index=True)
    curve2_unique = curve2[unique_indices2]

    # Define common grid
    common_angles = np.linspace(0, 2*np.pi, n_cells, endpoint=False)
    
    # Interpolate both curves
    curve1_interp = interpolate_to_common_grid(curve1_unique, unique_angles1, common_angles)
    curve2_interp = interpolate_to_common_grid(curve2_unique, unique_angles2, common_angles)
    
    # Search for best shift
    n = len(common_angles)
    max_corr = -np.inf
    best_shift = 0

    for i in range(steps):
        shift_idx = int(round(i * n / steps))
        shifted = np.roll(curve2_interp, shift_idx)
        corr, _ = stats.pearsonr(curve1_interp, shifted)
        if corr > max_corr:
            max_corr = corr
            best_shift = shift_idx

    best_shift_angle = (2 * np.pi * best_shift) / n
    best_shift_angle = (best_shift_angle + np.pi) % (period) - np.pi

    return best_shift_angle, max_corr
    
    # # Use blit=False since we're modifying artists
    # ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=False)
    # plt.close(fig)  # Prevent duplicate static plot
    # return HTML(ani.to_jshtml())

# def animate_ring_activity_notebook(activity_history, theta, hd_values, fps=30):
#     """
#     Display an animation of activity on a ring of cells inline in a Jupyter notebook.
#     Includes an arrow showing the current head direction.
    
#     Parameters:
#     - activity_history: numpy array of shape (n_time, n_cells) with activity values
#     - theta: numpy array of shape (n_cells,) with angle positions of cells
#     - hd_values: numpy array of shape (n_time,) with head direction angles at each time step
#     - fps: frames per second for animation
#     """
#     n_time, _ = activity_history.shape
#     print(f"Animating {n_time} time steps with {len(theta)} cells at {fps} FPS")
    
#     if len(hd_values) != n_time:
#         raise ValueError("hd_values length must match activity_history time dimension")
    
#     max_activity = np.max(activity_history)
#     fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
    
#     # Plot the cell activities
#     scat = ax.scatter(theta, np.ones_like(theta), s=100, c='blue', cmap='hot', vmin=0, vmax=max_activity)
    
#     # Add an arrow for head direction (initially pointing at 0)
#     arrow = ax.arrow(0, 0, 0, 1, width=0.05, color='green', alpha=0.7, 
#                      head_width=0.1, head_length=0.1, zorder=10)
    
#     ax.set_ylim(0, 1.2)
#     ax.set_yticklabels([])
#     ax.set_xticklabels([])
#     ax.set_title("Ring Attractor Activity")

#     def update(frame):
#         # Update cell activities
#         activities = activity_history[frame]
#         scat.set_array(activities)
#         scat.set_sizes(50 + 200 * activities / max_activity)
        
#         # Update head direction arrow
#         current_hd = hd_values[frame]
#         arrow.remove()  # Remove old arrow
#         new_arrow = ax.arrow(current_hd, 0, 0, 1, width=0.05, color='green', alpha=0.7,
#                             head_width=0.1, head_length=0.1, zorder=10)
        
#         ax.set_title(f"t = {frame}")
#         return scat, new_arrow,

#     ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=True)
#     plt.close(fig)  # Prevent duplicate static plot
#     return HTML(ani.to_jshtml())

# def animate_ring_activity_notebook(activity_history, theta, HD_input, fps=30):
#     """
#     Display an animation of activity on a ring of cells inline in a Jupyter notebook,
#     with an arrow showing the HD input direction at each frame.

#     Parameters
#     ----------
#     activity_history : np.ndarray
#         Shape (n_time, n_cells), activity of each cell over time.
#     theta : np.ndarray
#         Shape (n_cells,), preferred direction of each cell in radians.
#     HD_input : np.ndarray or callable
#         Head direction input at each time step (shape: n_time,) or a function of t.
#     fps : int
#         Frames per second for the animation.
#     """
#     import matplotlib.pyplot as plt
#     import matplotlib.animation as animation
#     n_time, _ = activity_history.shape
#     max_activity = np.max(activity_history)
#     fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(6, 6))
#     scat = ax.scatter(theta, np.ones_like(theta), s=100, c='blue', cmap='hot', vmin=0, vmax=max_activity)
#     ax.set_ylim(0, 1.2)
#     ax.set_yticklabels([])
#     ax.set_xticklabels([])
#     ax.set_title("Ring Attractor Activity")

#     # Draw initial arrow
#     arrow = ax.arrow(0, 0, 0, 0, color='red', linewidth=3, alpha=0.8, length_includes_head=True, head_width=0.15)

#     def update(frame):
#         activities = activity_history[frame]
#         scat.set_array(activities)
#         scat.set_sizes(50 + 200 * activities / max_activity)
#         ax.set_title(f"t = {frame}")

#         # Remove previous arrow
#         for artist in ax.artists:
#             artist.remove()
#         ax.artists.clear()

#         # Get HD direction for this frame
#         if callable(HD_input):
#             hd_angle = HD_input(frame)
#         else:
#             hd_angle = HD_input[frame] if frame < len(HD_input) else HD_input[-1]

#         # Draw new arrow
#         arrow_len = 1.0
#         arrow_artist = ax.arrow(hd_angle, 0, 0, arrow_len, color='red', linewidth=3, alpha=0.8, 
#                                 length_includes_head=True, head_width=0.15)
#         ax.artists.append(arrow_artist)
#         return scat, arrow_artist

#     ani = animation.FuncAnimation(fig, update, frames=n_time, interval=1000/fps, blit=False)
#     plt.close(fig)  # Prevent duplicate static plot
#     return HTML(ani.to_jshtml())

# Example usage after your simulation loop:
# animate_ring_activity(activity_history, can.theta, save_path=os.path.join(save_dir, "ring_activity.mp4"))