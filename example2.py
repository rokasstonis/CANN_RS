import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

class SimpleHeadDirectionCAN:
    """
    Simplified Continuous Attractor Network for Head Direction Cells
    
    This model uses only excitatory connections in a "Mexican hat" profile
    (local excitation, distant inhibition) without separate inhibitory terms.
    """
    
    def __init__(self, n_cells=60, tau=10.0, A0=0.5, A2=1.0):
        """
        Initialize the simplified head direction network
        
        Parameters:
        -----------
        n_cells : int
            Number of head direction cells (default: 60)
        tau : float
            Membrane time constant (ms)
        A0 : float
            Uniform background connection strength
        A2 : float
            Strength of cos(2θ) component (creates Mexican hat)
        """
        self.n_cells = n_cells
        self.tau = tau
        self.A0 = A0
        self.A2 = A2
        
        # Preferred directions for each cell (evenly spaced around circle)
        self.theta = np.linspace(0, 2*np.pi, n_cells, endpoint=False)
        
        # Initialize connection matrix
        self._setup_connections()
        
        # Initialize state
        self.reset_state()
    
    def _setup_connections(self):
        """
        Setup connection matrix using standard CAN formula:
        W(θ) = A0 + A2 * cos(2θ)
        
        This creates a "Mexican hat" profile:
        - Local excitation (positive weights for nearby cells)
        - Distant inhibition (negative weights for distant cells)
        """
        # Angular differences between all pairs of cells
        theta_diff = np.subtract.outer(self.theta, self.theta)
        
        # Standard CAN weight profile: W(θ) = A0 + A2*cos(2θ)
        self.W = self.A0 + self.A2 * np.cos(2 * theta_diff)
        
        # Remove self-connections
        np.fill_diagonal(self.W, 0)
    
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
    
    def network_dynamics(self, activity, t, sensory_input=None):
        """
        Standard continuous attractor network dynamics with sensory input:
        τ * du/dt = -u + Σ W(θ_i - θ_j) * f(u_j) + I_sensory(t)
        
        Parameters:
        -----------
        activity : array
            Current activity of all cells
        t : float
            Current time
        sensory_input : function or None
            Function that takes time t and returns sensory input array
        """
        # Apply activation function
        r = self.activation_function(activity)
        
        # Network input: weighted sum of all activities
        network_input = np.dot(self.W, r)
        
        # Add sensory input if provided
        if sensory_input is not None:
            I_sensory = sensory_input(t)
        else:
            I_sensory = 0
        
        # Standard CAN dynamics with sensory input
        dadt = (-activity + network_input + I_sensory) / self.tau
        
        return dadt
    
    def simulate(self, duration=500, dt=0.5, sensory_input=None):
        """
        Simulate the network dynamics with optional sensory input
        
        Parameters:
        -----------
        duration : float
            Simulation duration (ms)
        dt : float
            Time step (ms)
        sensory_input : function or None
            Function that takes time t and returns sensory input array
        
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
            args=(sensory_input,)
        )
        
        self.activity = activity_history[-1]  # Update current state
        
        return t, activity_history
    
    def create_bump_activity(self, center_angle, width=0.3, amplitude=1.0):
        """Create a Gaussian bump of activity centered at given angle"""
        # Angular distance from center
        angle_diff = np.abs(self.theta - center_angle)
        angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
        
        # Gaussian bump
        activity = amplitude * np.exp(-angle_diff**2 / (2 * width**2))
        
        return activity
    
    def get_population_vector(self, activity):
        """Calculate population vector angle from activity"""
        # Compute population vector
        cos_sum = np.sum(activity * np.cos(self.theta))
        sin_sum = np.sum(activity * np.sin(self.theta))
        
        # Population vector angle
        pop_angle = np.arctan2(sin_sum, cos_sum)
        
        return pop_angle

def create_landmark_input(can, landmark_angles, landmark_strengths, width=0.4):
    """Create a function that provides landmark-based sensory input"""
    def landmark_input_func(t):
        total_input = np.zeros(can.n_cells)
        for angle, strength in zip(landmark_angles, landmark_strengths):
            total_input += can.create_sensory_input(angle, strength, width)
        return total_input
    return landmark_input_func

def create_rotation_input(can, rotation_speed, strength=0.5, width=0.4):
    """Create a function that provides rotating sensory input (like rotating visual scene)"""
    def rotation_input_func(t):
        # Convert time from ms to seconds, then to angle
        current_angle = (rotation_speed * t / 1000) % (2 * np.pi)
        return can.create_sensory_input(current_angle, strength, width)
    return rotation_input_func

def create_step_input(can, step_times, step_angles, strength=1.0, width=0.4):
    """Create a function that provides step changes in sensory input"""
    def step_input_func(t):
        # Find which step we're in
        step_idx = np.searchsorted(step_times, t) - 1
        if step_idx < 0:
            return np.zeros(can.n_cells)
        if step_idx >= len(step_angles):
            step_idx = len(step_angles) - 1
        
        target_angle = step_angles[step_idx]
        return can.create_sensory_input(target_angle, strength, width)
    return step_input_func

def plot_connection_profile():
    """Plot the connection weight profile"""
    # Create a simple network to get the weights
    can = SimpleHeadDirectionCAN(n_cells=60, A0=0.5, A2=1.0)
    
    # Plot connection weights from neuron 0 to all others
    plt.figure(figsize=(10, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(np.degrees(can.theta), can.W[0, :], 'b-', linewidth=2)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    plt.title('Connection Profile (Mexican Hat)')
    plt.xlabel('Preferred Direction (degrees)')
    plt.ylabel('Connection Weight')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.imshow(can.W, aspect='auto', cmap='RdBu_r', vmin=-1, vmax=1)
    plt.colorbar(label='Connection Weight')
    plt.title('Full Connection Matrix')
    plt.xlabel('Presynaptic Neuron')
    plt.ylabel('Postsynaptic Neuron')
    
    plt.tight_layout()
    plt.show()

def run_stability_test():
    """Test stability of activity bumps with different parameters"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    # Test different A2 values (strength of Mexican hat)
    A2_values = [0.5, 1.0, 2.0]
    
    for i, A2 in enumerate(A2_values):
        print(f"Testing stability with A2 = {A2}")
        
        # Create network
        can = SimpleHeadDirectionCAN(n_cells=60, A0=0.5, A2=A2, tau=10.0)
        
        # Initialize with a bump at 90 degrees
        initial_activity = can.create_bump_activity(np.pi/2, width=0.3, amplitude=1.0)
        can.reset_state(initial_activity)
        
        # Simulate
        t, activity_history = can.simulate(duration=300, dt=0.5)
        
        # Plot activity evolution
        im = axes[0, i].imshow(activity_history.T, aspect='auto', origin='lower',
                              extent=[0, t[-1], 0, 360], cmap='hot')
        axes[0, i].set_title(f'Activity Evolution (A2={A2})')
        axes[0, i].set_xlabel('Time (ms)')
        axes[0, i].set_ylabel('Preferred Direction (degrees)')
        
        # Plot initial vs final activity
        axes[1, i].plot(np.degrees(can.theta), initial_activity, 'b--', 
                       linewidth=2, label='Initial', alpha=0.7)
        axes[1, i].plot(np.degrees(can.theta), activity_history[-1], 'r-', 
                       linewidth=2, label='Final')
        axes[1, i].set_title(f'Activity Profiles (A2={A2})')
        axes[1, i].set_xlabel('Preferred Direction (degrees)')
        axes[1, i].set_ylabel('Activity')
        axes[1, i].legend()
        axes[1, i].grid(True, alpha=0.3)
        
        # Check if bump is stable
        initial_angle = can.get_population_vector(initial_activity)
        final_angle = can.get_population_vector(activity_history[-1])
        drift = np.abs(final_angle - initial_angle)
        if drift > np.pi:
            drift = 2*np.pi - drift
        
        print(f"  Bump drift: {np.degrees(drift):.1f} degrees")
    
    plt.tight_layout()
    plt.show()

def run_multiple_bumps_test():
    """Test what happens with multiple activity bumps"""
    
    print("Testing multiple bumps competition...")
    
    # Create network
    can = SimpleHeadDirectionCAN(n_cells=60, A0=0.5, A2=1.0, tau=10.0)
    
    # Create two bumps at different locations
    bump1 = can.create_bump_activity(np.pi/4, width=0.3, amplitude=1.0)    # 45°
    bump2 = can.create_bump_activity(3*np.pi/4, width=0.3, amplitude=0.8)  # 135°
    
    initial_activity = bump1 + bump2
    can.reset_state(initial_activity)
    
    # Simulate
    t, activity_history = can.simulate(duration=400, dt=0.5)
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Activity evolution
    im = axes[0].imshow(activity_history.T, aspect='auto', origin='lower',
                       extent=[0, t[-1], 0, 360], cmap='hot')
    axes[0].set_title('Two Bumps Competition')
    axes[0].set_xlabel('Time (ms)')
    axes[0].set_ylabel('Preferred Direction (degrees)')
    plt.colorbar(im, ax=axes[0])
    
    # Activity profiles at different times
    time_points = [0, 50, 100, 200, -1]
    time_indices = [int(tp * len(t) / t[-1]) if tp >= 0 else -1 for tp in time_points]
    
    for i, (tp, ti) in enumerate(zip(time_points, time_indices)):
        label = f't={tp}ms' if tp >= 0 else 'Final'
        axes[1].plot(np.degrees(can.theta), activity_history[ti], 
                    linewidth=2, label=label, alpha=0.7)
    
    axes[1].set_title('Activity Profiles Over Time')
    axes[1].set_xlabel('Preferred Direction (degrees)')
    axes[1].set_ylabel('Activity')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Simple Head Direction Continuous Attractor Network")
    print("=" * 50)
    
    # Show connection profile
    print("\n1. Connection weight profile:")
    plot_connection_profile()
    
    # Test stability with different parameters
    print("\n2. Stability test with different A2 values:")
    run_stability_test()
    
    # Test multiple bumps
    print("\n3. Multiple bumps competition:")
    run_multiple_bumps_test()
    
    print("\nKey insights:")
    print("- A2 controls the strength of the Mexican hat profile")
    print("- Higher A2 creates more stable, localized bumps")
    print("- Lower A2 may cause bumps to spread or become unstable")
    print("- Multiple bumps compete, with the stronger one typically winning")
