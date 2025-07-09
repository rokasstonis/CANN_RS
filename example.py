import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.linalg import circulant

class HeadDirectionCAN:
    """
    Continuous Attractor Network for Head Direction Cells
    
    This model simulates a ring of head direction cells with:
    - Excitatory connections between nearby cells
    - Inhibitory connections across the network
    - Rescaled inhibition parameter k (shunt inhibition)
    - External angular velocity input
    """
    
    def __init__(self, n_cells=60, k=0.5, tau=10.0, alpha=1.0, beta=0.8, 
                 sigma_exc=0.25, sigma_inh=1.0, I_ext=0.0):
        """
        Initialize the head direction continuous attractor network
        
        Parameters:
        -----------
        n_cells : int
            Number of head direction cells (default: 60)
        k : float
            Degree of rescaled inhibition (shunt inhibition parameter)
            k=0: no shunt inhibition, k=1: full shunt inhibition
        tau : float
            Membrane time constant (ms)
        alpha : float
            Excitatory connection strength
        beta : float
            Inhibitory connection strength
        sigma_exc : float
            Width of excitatory connections (fraction of 2π)
        sigma_inh : float
            Width of inhibitory connections (fraction of 2π)
        I_ext : float
            External input current
        """
        self.n_cells = n_cells
        self.k = k
        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.sigma_exc = sigma_exc
        self.sigma_inh = sigma_inh
        self.I_ext = I_ext
        
        # Preferred directions for each cell (evenly spaced around circle)
        self.theta = np.linspace(0, 2*np.pi, n_cells, endpoint=False)
        
        # Initialize connection matrices
        self._setup_connections()
        
        # Initialize state
        self.reset_state()
    
    def _setup_connections(self):
        """Setup excitatory and inhibitory connection matrices"""
        # Angular differences between all pairs of cells
        theta_diff = np.abs(np.subtract.outer(self.theta, self.theta))
        # Handle circular boundary (minimum angular distance)
        theta_diff = np.minimum(theta_diff, 2*np.pi - theta_diff)
        
        # Excitatory connections (local, Gaussian-shaped)
        self.W_exc = self.alpha * np.exp(-theta_diff**2 / (2 * self.sigma_exc**2))
        
        # Inhibitory connections (broader, Gaussian-shaped)
        self.W_inh = self.beta * np.exp(-theta_diff**2 / (2 * self.sigma_inh**2))
        
        # Remove self-connections
        np.fill_diagonal(self.W_exc, 0)
        np.fill_diagonal(self.W_inh, 0)
    
    def reset_state(self, initial_activity=None):
        """Reset network state"""
        if initial_activity is None:
            # Initialize with small random activity
            self.activity = np.random.uniform(0.01, 0.1, self.n_cells)
        else:
            self.activity = initial_activity.copy()
    
    def activation_function(self, x):
        """Rectified linear activation function"""
        return np.maximum(0, x)
    
    def network_dynamics(self, activity, t, angular_velocity=0.0):
        """
        Network dynamics with rescaled inhibition
        
        Parameters:
        -----------
        activity : array
            Current activity of all cells
        t : float
            Current time
        angular_velocity : float
            External angular velocity input (rad/s)
        """
        # Apply activation function
        r = self.activation_function(activity)
        
        # Excitatory input
        I_exc = np.dot(self.W_exc, r)
        
        # Inhibitory input
        I_inh = np.dot(self.W_inh, r)
        
        # External input (can be used for angular velocity drive)
        I_ext = self.I_ext + angular_velocity * np.cos(self.theta - t * angular_velocity)
        
        # Network dynamics with rescaled inhibition
        # k=0: standard subtraction, k=1: full shunt inhibition
        dadt = (-activity + I_exc - I_inh * (1 - self.k * activity) + I_ext) / self.tau
        
        return dadt
    
    def simulate(self, duration=1000, dt=1.0, angular_velocity=0.0):
        """
        Simulate the network dynamics
        
        Parameters:
        -----------
        duration : float
            Simulation duration (ms)
        dt : float
            Time step (ms)
        angular_velocity : float
            Constant angular velocity (rad/s)
        
        Returns:
        --------
        t : array
            Time points
        activity_history : array
            Activity of all cells over time
        """
        t = np.arange(0, duration, dt)
        
        # Simulate using ODE solver
        activity_history = odeint(
            self.network_dynamics, 
            self.activity, 
            t, 
            args=(angular_velocity,)
        )
        
        self.activity = activity_history[-1]  # Update current state
        
        return t, activity_history
    
    def get_population_vector(self, activity):
        """Calculate population vector angle from activity"""
        # Compute population vector
        cos_sum = np.sum(activity * np.cos(self.theta))
        sin_sum = np.sum(activity * np.sin(self.theta))
        
        # Population vector angle
        pop_angle = np.arctan2(sin_sum, cos_sum)
        
        # Population vector magnitude
        pop_magnitude = np.sqrt(cos_sum**2 + sin_sum**2)
        
        return pop_angle, pop_magnitude
    
    def create_bump_activity(self, center_angle, width=0.5, amplitude=1.0):
        """Create a Gaussian bump of activity centered at given angle"""
        # Angular distance from center
        angle_diff = np.abs(self.theta - center_angle)
        angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
        
        # Gaussian bump
        activity = amplitude * np.exp(-angle_diff**2 / (2 * width**2))
        
        return activity

def run_simulation_example():
    """Run example simulations with different k values"""
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Parameters
    k_values = [0.0, 0.5, 1.0]
    colors = ['blue', 'green', 'red']
    
    # Run simulations for different k values
    for i, k in enumerate(k_values):
        print(f"Running simulation with k = {k}")
        
        # Create network
        can = HeadDirectionCAN(n_cells=60, k=k, tau=10.0)
        
        # Initialize with a bump at 90 degrees
        initial_activity = can.create_bump_activity(np.pi/2, width=0.3, amplitude=1.0)
        can.reset_state(initial_activity)
        
        # Simulate without angular velocity
        t, activity_history = can.simulate(duration=200, dt=0.5, angular_velocity=0.0)
        
        # Plot activity over time
        im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                              extent=[0, t[-1], 0, 360], cmap='hot')
        axes[0, i].set_title(f'Activity Evolution (k={k})')
        axes[0, i].set_xlabel('Time (ms)')
        axes[0, i].set_ylabel('Preferred Direction (degrees)')
        plt.colorbar(im, ax=axes[0, i])
        
        # Plot final activity profile
        axes[1, i].plot(np.degrees(can.theta), activity_history[-1], 
                       color=colors[i], linewidth=2, label=f'k={k}')
        axes[1, i].set_title(f'Final Activity Profile (k={k})')
        axes[1, i].set_xlabel('Preferred Direction (degrees)')
        axes[1, i].set_ylabel('Activity')
        axes[1, i].grid(True, alpha=0.3)
        
        # Calculate population vector
        pop_angle, pop_mag = can.get_population_vector(activity_history[-1])
        print(f"k={k}: Population vector angle = {np.degrees(pop_angle):.1f}°, "
              f"magnitude = {pop_mag:.2f}")
    
    plt.tight_layout()
    plt.show()

def run_angular_velocity_simulation():
    """Simulate network response to angular velocity input"""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Parameters
    k_values = [0.0, 0.8]
    angular_velocity = 0.02  # rad/s
    
    for i, k in enumerate(k_values):
        print(f"Running angular velocity simulation with k = {k}")
        
        # Create network
        can = HeadDirectionCAN(n_cells=60, k=k, tau=20.0)
        
        # Initialize with a bump at 0 degrees
        initial_activity = can.create_bump_activity(0, width=0.3, amplitude=1.0)
        can.reset_state(initial_activity)
        
        # Simulate with angular velocity
        t, activity_history = can.simulate(duration=500, dt=0.5, 
                                         angular_velocity=angular_velocity)
        
        # Calculate population vector over time
        pop_angles = []
        pop_magnitudes = []
        for activity in activity_history:
            angle, magnitude = can.get_population_vector(activity)
            pop_angles.append(angle)
            pop_magnitudes.append(magnitude)
        
        pop_angles = np.array(pop_angles)
        pop_magnitudes = np.array(pop_magnitudes)
        
        # Plot activity evolution
        im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                              extent=[0, t[-1], 0, 360], cmap='hot')
        axes[0, i].set_title(f'Activity with Angular Velocity (k={k})')
        axes[0, i].set_xlabel('Time (ms)')
        axes[0, i].set_ylabel('Preferred Direction (degrees)')
        plt.colorbar(im, ax=axes[0, i])
        
        # Plot population vector angle
        axes[1, i].plot(t, np.degrees(pop_angles), 'b-', linewidth=2, 
                       label='Population Vector')
        axes[1, i].plot(t, np.degrees(angular_velocity * t / 1000), 'r--', 
                       linewidth=2, label='Expected Angle')
        axes[1, i].set_title(f'Population Vector Tracking (k={k})')
        axes[1, i].set_xlabel('Time (ms)')
        axes[1, i].set_ylabel('Angle (degrees)')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Head Direction Cell Continuous Attractor Network Simulation")
    print("=" * 60)
    
    # Run basic simulation
    print("\n1. Basic simulation with different k values:")
    run_simulation_example()
    
    # Run angular velocity simulation
    print("\n2. Angular velocity tracking simulation:")
    run_angular_velocity_simulation()
    
    print("\nSimulation complete!")
    print("\nKey effects of the k parameter (rescaled inhibition):")
    print("- k=0: Standard subtractive inhibition")
    print("- k>0: Increasing shunt inhibition")
    print("- k=1: Full shunt inhibition (divisive normalization)")
    print("- Higher k values lead to more stable, localized activity bumps")