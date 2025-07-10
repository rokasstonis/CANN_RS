# from HD_CANN import HD_CANN

import numpy as np
from scipy import stats as stats
from matplotlib import pyplot as plt
import os

# Set the path to save figures
save_dir = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(save_dir, exist_ok=True)

# Create figure with 3 rows: activity evolution, final profiles, and ring plots
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

# Parameters
numT=500
k_values = [0.5, 0.5, 0.5]
HD_angles = [np.pi/2, np.pi, 3*np.pi/2]  # Head direction angles in radians, equivalent to 90°, 180°, and 270°
noise_std = 0.3

# onsets = [0, 50, 80]  # Onsets for each head direction angle
# HD_series = []
# noise_std = 0.3

# for angle in HD_angles:
#     # Create a series that starts at 'angle' and goes around the whole circle (2π) in numT steps
#     arr = (angle + np.linspace(0, 2 * np.pi, numT)) % (2 * np.pi)
#     HD_series.append(arr)
# for angle, onset in zip(HD_angles, onsets):
#     arr = np.ones(numT) * angle
#     arr[onset:] = angle + np.random.normal(0, noise_std, numT - onset)
#     arr = (arr + np.pi) % (2 * np.pi)  # Wrap to [-π, π]
#     HD_series.append(arr)

onsets = [0, 50, 80]  # Onsets for each head direction angle
HD_series = []
for angle, onset in zip(HD_angles, onsets):
    # Create a series with a constant angle and noise
    arr = np.random.normal(0, 2*np.pi, numT)  # Additive white noise
    arr[onset:][1::50] = angle #+ np.random.normal(0, noise_std, numT[onset:])  # Keep initial part constant until onset
    HD_series.append(arr)


# HD_series = [np.ones(numT)*angle + np.random.normal(0, noise_std, numT) for angle in HD_angles]


# HD_series = [np.random.uniform(-np.pi, np.pi, numT) for _ in HD_angles]
# arr = np.random.uniform(0, 2*np.pi, numT)
# HD_series = [arr.copy() for _ in HD_angles]
colors = ['blue', 'green', 'red']


# Run simulations for different k values
for i, k in enumerate(k_values):
    print(f"Running simulation with k = {k}")
    HD_array = HD_series[i]  # Use the corresponding head direction series for this k
    #make animations of the HD activity + network and first of continuous tracking 
    # Convert array to function
    def HD_func(t):
        time_index = int(t)
        if time_index < len(HD_array):
            return HD_array[time_index]
        else:
            return HD_array[-1]

    # Create network
    can = HD_CANN(n_cells=100, k=k, tau=50.0, tau_v=100)
    
    # Initialize with a bump at different angles
    initial_activity = None #can.create_bump_activity(0, width=0.5, amplitude=1.0) #currently this sets the initial activity to a bump at the first HD angle
    initial_adaptation = None #can.create_bump_activity(0, width=0.5, amplitude=1.0) #currently this sets the initial adaptation to a bump at the first HD angle

    #     # Create two bumps at different locations
    # bump1 = can.create_bump_activity(np.pi/4, width=0.3, amplitude=1.0)    # 45°
    # bump2 = can.create_bump_activity(3*np.pi/4, width=0.3, amplitude=0.8)  # 135°
    
    # initial_activity = bump1 + bump2
    can.reset_network(initial_activity, initial_adaptation)
    
    t, activity_history, adaptation_history = can.simulate(duration=numT, HD = HD_func, dt=1)
    
    # Plot activity over time (top row)
    im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                        extent=[0, t[-1], 0, 360], cmap='hot')
    axes[0, i].set_title(f'Activity Evolution (k={k})')
    axes[0, i].set_xlabel('Time (ms)')
    axes[0, i].set_ylabel('Cells ~ preferred direction (degrees)')
    plt.colorbar(im, ax=axes[0, i])
    # Plot vertical line at onset time
    # axes[0, i].axvline(onsets[i], color='cyan', linestyle='--', linewidth=2, label='Onset')
    
    # Plot final activity profile (middle row)
    axes[1, i].plot(np.degrees(can.theta), stats.circmean(activity_history, axis = 0), 
                color=colors[i], linewidth=2, label=f'k={k}')
    axes[1, i].set_title(f'Averaged Activity Profile (k={k})')
    axes[1, i].set_xlabel('Preferred Direction (degrees)')
    axes[1, i].set_ylabel('Activity')
    axes[1, i].grid(True, alpha=0.3)
    
    # Create ring plot (bottom row)
    ax_ring = axes[2, i]
    
    # Convert to polar coordinates for ring visualization
    # Use the final activity state
    final_activity = stats.circmean(activity_history, axis = 0)
    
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
    circle_radius = stats.circmean(final_activity, axis =0) 
    circle = plt.Circle((0, 0), circle_radius, fill=False, color='black', 
                       linestyle='--', linewidth=2, transform=ax_ring.transData._b)
    
    # Customize ring plot
    ax_ring.set_title(f'Final Activity Ring (k={k})', pad=20)
    ax_ring.set_ylim(0, np.max(final_activity) * 1.2)
    ax_ring.set_theta_zero_location('N')  # 0 degrees at top
    ax_ring.set_theta_direction(-1)  # Clockwise
    
    # Add radial grid
    ax_ring.grid(True, alpha=0.3)
    
    # # Mark the HD input direction
    # hd_polar = HD_angles[i] + np.pi  # Convert to polar coordinates
    # ax_ring.arrow(hd_polar, 0, 0, np.max(final_activity) * 1.1, 
    #              head_width=0.1, head_length=np.max(final_activity) * 0.05, 
    #              fc='red', ec='red', linewidth=3, alpha=0.8)
    
    # Calculate population vector
    pop_angle, pop_mag = can.get_population_vector(stats.circmean(activity_history, axis =0))
    print(f"k={k}: Population vector angle = {np.degrees(pop_angle):.1f}°, "
        f"magnitude = {pop_mag:.2f}")
    
    # Mark population vector direction
    pop_polar = pop_angle # + np.pi
    ax_ring.arrow(pop_polar, 0, 0, pop_mag * 0.8, 
                 head_width=0.1, head_length=pop_mag * 0.05, 
                 fc='yellow', ec='orange', linewidth=2, alpha=0.9)

# Add legend for arrows
legend_elements = [
    # plt.Line2D([0], [0], color='red', lw=3, label='HD Input Direction'),
    plt.Line2D([0], [0], color='orange', lw=2, label='Population Vector')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "hd_cann_simulation_different_angle_onsets_w_adaptation.png"), 
           bbox_inches='tight', dpi=300)
# plt.show()

#Plotting function to visualize results

def plot_hd_cann_results(
    t, activity_histories, adaptation_histories, can_list, 
    k_values, HD_angles, onsets, colors, save_dir = None, filename="hd_cann_plot.png"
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
    k_values : list
        List of k values for each simulation.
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
    import matplotlib.pyplot as plt
    from scipy import stats
    import numpy as np
    import os

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))

    for i, (activity_history, can, k) in enumerate(zip(activity_histories, can_list, k_values)):
        # Activity evolution (top row)
        im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                               extent=[0, t[-1], 0, 360], cmap='hot')
        axes[0, i].set_title(f'Activity Evolution (k={k})')
        axes[0, i].set_xlabel('Time (ms)')
        axes[0, i].set_ylabel('Cells ~ preferred direction (degrees)')
        plt.colorbar(im, ax=axes[0, i])

        # Averaged activity profile (middle row)
        avg_profile = stats.circmean(activity_history, axis=0)
        axes[1, i].plot(np.degrees(can.theta), avg_profile, 
                        color=colors[i], linewidth=2, label=f'k={k}')
        axes[1, i].set_title(f'Averaged Activity Profile (k={k})')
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

        # Add a circle showing average activity level
        circle_radius = stats.circmean(avg_profile, axis=0)
        circle = plt.Circle((0, 0), circle_radius, fill=False, color='black', 
                            linestyle='--', linewidth=2, transform=ax_ring.transData._b)
        ax_ring.add_patch(circle)

        ax_ring.set_title(f'Final Activity Ring (k={k})', pad=20)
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