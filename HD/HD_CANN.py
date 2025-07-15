# import brainpy as bp
# import brainpy.math as bm
import numpy as np
from scipy.integrate import odeint


class HD_CANN:
    def __init__(
        self,
        n_cells=100,
        tau=10.0,
        tau_v=100.0,
        k=1,
        alpha=4.0,
        sigma=0.8,
        mbar = 75.0,
        I_ext_mag=3.0,
        adaptation=True  # Whether to use adaptation variable
    ):
        """
        Initialize the Head Direction Cell model with specified parameters.

        Parameters
        ----------
        n_neurons - number of head direction cells (default: 100)
        tau - synaptic time constant, similar to the decay of synaptic conductance
        tau_v - time constant for firing rate adaptation term
        k - degree of rescaled inhibition, i.e., strength of global divisive inhibition
        alpha - strength of excitatory connections
        sigma - spatial spread of excitatory connections on the ring attractor (fraction of 2π), i.e., the width of the Gaussian bell curve
        I_ext_mag - external input magnitude

        """
        # Store parameters as instance variables
        self.n_cells = n_cells
        self.tau = tau
        self.tau_v = tau_v
        self.k = k
        self.alpha = alpha / n_cells * 20 
        self.sigma = sigma
        self.m = mbar * tau / tau_v #scaled by the ratio of the time constants to adapt the firing rate adaptation term to the baseline activity of the network
        self.I_ext_mag = I_ext_mag
        self.adaptation = adaptation  
        # self.J0 = J0  # maximum connection value

        #define the feature space
        self.theta = np.linspace(0, 2*np.pi, n_cells, endpoint=False)  # Head direction angles

        #initialize connectivity matrix
        self.make_connections()
        
        self.reset_network()

    def make_connections(self):
        """
        Create the connectivity matrix for the head direction cells.
        The connectivity is based on Gaussian functions for excitatory connections only.
        """
        self.W_exc = np.zeros((self.n_cells, self.n_cells))

        for i in range(self.n_cells):
            for j in range(self.n_cells):
                if i != j: # to avoid self-connections
                    distance = np.abs(self.theta[i] - self.theta[j]) #linear since looking at absolute values
                    if distance > np.pi: #take the shortest distance on the circle by approaching the other side of the circle
                        distance = 2 * np.pi - distance
                    self.W_exc[i, j] = self.alpha * np.exp(-distance**2 / (2 * self.sigma**2))
                    

    def reset_network(self, initial_activity=None, initial_adaptation=None):
        """
        Reset the network state variables.
        This method can be used to reinitialize the state of the network.

        Parameters
        ----------
        initial_activity : np.ndarray, optional
            Initial activity of the head direction cells. If None, random small values are used.
            Alternatively, a specific initial activity can be provided as a numpy array of shape (n_cells,).
            Default is None.
        """
        # Initialize with small white noise
        if initial_activity is None:
            self.u = np.random.uniform(0.01, 0.1, self.n_cells) 
        else:
            self.u = initial_activity.copy()

        # Initialize adaptation variable
        if initial_adaptation is None:
            self.v = np.random.uniform(0.01, 0.1, self.n_cells) #np.zeros(self.n_cells)  # Start with no adaptation
        else:
            self.v = initial_adaptation.copy()
        
    def activation_function(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def derivative(self, state, t, HD): #replace actiivty with a concatenated or 2D array of activity -> u  and v
        """
        Compute the dynamics of the head direction cells at time t.

        LATER ADD THE ANGULAR VELOCITY TERM!!!

        Parameters
        ----------
        activity : np.ndarray
            Current activity of the head direction cells.
        t : float
            Current time step.

        Returns
        -------
        np.ndarray
            Updated activity of the head direction cells.
        """
        u = state[:self.n_cells] #not self. since the most recent is extracted in the simulate function
        v = state[self.n_cells:]
        
        #apply activation function to the current activity
        r_1 = u**2 #self.activation_function(u) 
        r_2 = 1.0 + self.k * sum(r_1)  # Rescaled inhibition term
        r = r_1 / r_2  # Normalized activity with rescaled inhibition

        # enforce non-negativity!!!!!!!!!!!!!!!

        #calculate the excitatory input
        I_excite = self.W_exc @ r 

        if HD is not None:
            HD_t = HD(t)
            angle_diff = np.abs(self.theta - HD_t)
            angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
            I_ext = self.I_ext_mag * np.exp(-angle_diff**2 / (2 * self.sigma ** 2))
        else:
            I_ext = np.zeros(self.n_cells)
        

        # if HD is not None:
        #     HD_t = HD(t) 
        # else:
        #     HD_t = 0

        # #get the external input
        # I_ext = self.I_ext_mag * np.exp(-(np.minimum(np.abs(self.theta - HD_t), 2 * np.pi - np.abs(self.theta - HD_t)) ** 2) / (2 * self.sigma ** 2))  # Gaussian external input
        # I_ext += np.random.normal(0, 0.01, self.n_cells)  # Additive white noise

        # Additive white noise
        # noise = np.random.normal(0, 0.01, self.n_cells)  # Adjust stddev as needed + noise
        if self.adaptation:
            du = (-u + I_excite + I_ext - v) / self.tau # - v
            dv = (-v + self.m * u) / self.tau_v 
        else:
            du = (-u + I_excite + I_ext) / self.tau # - v
            dv = (-v + self.m * u) / self.tau_v 
        derivatives = np.concatenate((du, dv))
        
        return derivatives
    
    def simulate(self, duration=1000, HD=None, dt=1):
        """
        Simulate the network dynamics

        ADD ANGULAR VELOCITY ARG LATER!
        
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
            Time points array
        activity_history : array
            Activity of all cells over time, shape: (n_cells, n_time_points)
        """
        t = np.arange(0, duration, dt)
        state = np.concatenate((np.maximum(self.u, 0), self.v))  # Concatenate activity and adaptation variables
        
        # Simulate using ODE solver
        state_history = odeint(
            self.derivative, 
            state, 
            t,
            args=(HD, )
        )
        activity_history = state_history[:, :self.n_cells]
        adaptation_history = state_history[:, self.n_cells:]

        self.u = np.maximum(activity_history[-1], 0)  # Update current state, set negative values to zero
        self.v = adaptation_history[-1]  # Update current adaptation state
        
        return t, np.maximum(activity_history, 0), adaptation_history
    
    # def simulate_euler(self, duration=1000, dt=1.0, HD=None):
    #     """
    #     Simulate the network dynamics using Euler integration.

    #     Parameters
    #     ----------
    #     duration : float
    #         Simulation duration in ms
    #     dt : float
    #         Time step in ms
    #     HD : callable
    #         A function HD(t) that returns the current head direction angle (in radians)

    #     Returns
    #     -------
    #     t : np.ndarray
    #         Array of time points
    #     activity_history : np.ndarray
    #         History of membrane potentials u, shape (n_timepoints, n_cells)
    #     adaptation_history : np.ndarray
    #         History of adaptation variables v, shape (n_timepoints, n_cells)
    #     """
    #     t = np.arange(0, duration, dt)
    #     n_steps = len(t)

    #     # Initialize history arrays
    #     activity_history = np.zeros((n_steps, self.n_cells))
    #     adaptation_history = np.zeros((n_steps, self.n_cells))

    #     # Initial state
    #     u = self.u.copy()
    #     v = self.v.copy()

    #     for i, time in enumerate(t):
    #         # Calculate firing rates (ReLU^2 form, normalized)
    #         r_1 = u**2
    #         r_2 = 1.0 + self.k * np.sum(r_1)
    #         r = r_1 / r_2

    #         # Excitatory input from other neurons
    #         I_excite = self.W_exc @ r

    #         # External input (from HD signal)
    #         if HD is not None:
    #             HD_t = HD(time)
    #             angle_diff = np.abs(self.theta - HD_t)
    #             angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
    #             I_ext = self.I_ext_mag * np.exp(-angle_diff**2 / (2 * self.sigma ** 2))
    #         else:
    #             I_ext = np.zeros(self.n_cells)

    #         # Update equations
    #         du = (-u + I_excite + I_ext - v) / self.tau
    #         dv = (-v + self.m * u) / self.tau_v

    #         # Euler step
    #         u += dt * du
    #         v += dt * dv

            
    #         # Enforce non-negativity
    #         u = np.maximum(u, 0)

            
    #         # Store
    #         activity_history[i] = u
    #         adaptation_history[i] = v

    #     # Update internal state
    #     self.u = u
    #     self.v = v

    #     return t, activity_history, adaptation_history

    
    def create_bump_activity(self, center_angle, width=0.5, amplitude=1.0):
        """Create a Gaussian bump of activity centered at given angle"""
        # Angular distance from center
        angle_diff = np.abs(self.theta - center_angle)
        angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
        
        # Gaussian bump
        activity = amplitude * np.exp(-angle_diff**2 / (2 * width**2))
        
        return activity
    
    def get_population_vector(self, activity):
        """
        Calculate population vector from activity.
        
        Parameters:
        -----------
        activity : np.ndarray
            Either 1D array (n_cells,) for single time point
            or 2D array (n_time, n_cells) for time series
            
        Returns:
        --------
        pop_angle : float or np.ndarray
            Population vector angle(s) in radians [0, 2π]
        pop_magnitude : float or np.ndarray  
            Population vector magnitude(s)
        """
        if activity.ndim == 1:
            # Single time point
            cos_sum = np.sum(activity * np.cos(self.theta))
            sin_sum = np.sum(activity * np.sin(self.theta))
            pop_angle = np.arctan2(sin_sum, cos_sum)
            pop_magnitude = np.sqrt(cos_sum**2 + sin_sum**2)
        else:
            # Time series (2D array)
            cos_sum = np.sum(activity * np.cos(self.theta), axis=1)
            sin_sum = np.sum(activity * np.sin(self.theta), axis=1)
            pop_angle = np.arctan2(sin_sum, cos_sum)
            pop_magnitude = np.sqrt(cos_sum**2 + sin_sum**2)
        
        # Wrap angle to [0, 2π] range
        pop_angle = (pop_angle + 2*np.pi) % (2*np.pi)
        
        return pop_angle, pop_magnitude
    
    def circular_distance(angle1, angle2, period=2*np.pi):
        """
        Calculate the circular distance between two angles.
        
        Parameters:
        -----------
        angle1 : float or np.ndarray
            First angle(s) in radians
        angle2 : float or np.ndarray  
            Second angle(s) in radians
        period : float
            Period of the circular variable (default: 2π for radians)
            
        Returns:
        --------
        distance : float or np.ndarray
            Circular distance(s) between the angles (always positive, ≤ π)
        """
        # Calculate absolute difference
        diff = np.abs(angle1 - angle2)
        
        # Take the shorter path around the circle
        distance = np.minimum(diff, period - diff)
        
        return distance

