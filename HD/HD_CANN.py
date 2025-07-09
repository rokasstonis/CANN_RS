# import brainpy as bp
# import brainpy.math as bm
import numpy as np
from scipy.integrate import odeint


class HD_CANN:
    def __init__(
        self,
        n_cells=100,
        tau=10.0,
        k=0.5,
        alpha=0.1,
        sigma=0.01,
        I_ext_mag=1.0
    ):
        """
        Initialize the Head Direction Cell model with specified parameters.

        Parameters
        ----------
        n_neurons - number of head direction cells (default: 100)
        tau - synaptic time constant, similar to the decay of synaptic conductance
        k - degree of rescaled inhibition, i.e., strength of global divisive inhibition
        alpha - strength of excitatory connections
        sigma - spatial spread of excitatory connections on the ring attractor (fraction of 2π), i.e., the width of the Gaussian bell curve
        I_ext_mag - external input magnitude (default: 1.0)

        """
        # Store parameters as instance variables
        self.n_cells = n_cells
        self.tau = tau
        self.k = k
        self.alpha = alpha
        self.sigma = sigma
        self.I_ext_mag = I_ext_mag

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

    def reset_network(self, initial_activity=None):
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
            self.activity = np.random.uniform(0.01, 0.1, self.n_cells) 
        else:
            self.activity = initial_activity.copy()
        
    def activation_function(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)
    
    def derivative(self, activity, t, HD):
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
        #apply activation function to the current activity
        r = self.activation_function(activity)

        #calculate the excitatory input
        I_excite = self.W_exc @ r 

        if HD is not None:
            HD_t = HD(t)
        else:
            HD_t = 0

        #get the external input
        I_ext = self.I_ext_mag * np.exp(-((self.theta - HD_t) ** 2) / (2 * self.sigma ** 2))  ######### Gaussian external input
        #LATER SET THE ANGULAR VELOCITY TERM

        du = (-activity + I_excite + I_ext) / self.tau  # Update rule for the activity like in Ji et al. 2024 w/o firing rate adaptation term
        
        return du
    
    def simulate(self, duration=1000, HD=None, dt=1.0):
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
        
        # Simulate using ODE solver
        activity_history = odeint(
            self.derivative, 
            self.activity, 
            t,
            args=(HD, )
        )
        
        self.activity = activity_history[-1]  # Update current state
        
        return t, activity_history
    
    def create_bump_activity(self, center_angle, width=0.5, amplitude=1.0):
        """Create a Gaussian bump of activity centered at given angle"""
        # Angular distance from center
        angle_diff = np.abs(self.theta - center_angle)
        angle_diff = np.minimum(angle_diff, 2*np.pi - angle_diff)
        
        # Gaussian bump
        activity = amplitude * np.exp(-angle_diff**2 / (2 * width**2))
        
        return activity
    
    def get_population_vector(self, activity):
        """Calculate mean angle from activity"""
        # Compute population vector
        cos_sum = np.sum(activity * np.cos(self.theta))
        sin_sum = np.sum(activity * np.sin(self.theta))
        
        # Population vector angle
        pop_angle = np.arctan2(sin_sum, cos_sum)
        
        # Population vector magnitude
        pop_magnitude = np.sqrt(cos_sum**2 + sin_sum**2)
        
        return pop_angle, pop_magnitude







#        n_cells : int
#             Number of head direction cells (default: 60)
#         k : float
#             Degree of rescaled inhibition (shunt inhibition parameter)
#             k=0: no shunt inhibition, k=1: full shunt inhibition
#         tau : float
#             Membrane time constant (ms)
#         alpha : float
#             Excitatory connection strength
#         beta : float
#             Inhibitory connection strength
#         sigma_exc : float
#             Width of excitatory connections (fraction of 2π)
#         sigma_inh : float
#             Width of inhibitory connections (fraction of 2π)
#         I_ext : float
#             External input current
#         """
#         self.n_cells = n_cells
#         self.k = k
#         self.tau = tau
#         self.alpha = alpha
#         self.beta = beta
#         self.sigma_exc = sigma_exc
#         self.sigma_inh = sigma_inh
#         self.I_ext = I_ext

# # class HD_CANN(bp.DynamicalSystem):
# #     self.__init__(self, 
# #                   n_neurons,
# #                   tau, #synaptic time constant, describes the decay of synaptic conductance
# #                   #   tau_v, #time constant for firing rate adaptation variable, first modelled without,
# #                   k, #degree of rescaled inhibition, i.e., strength of global divisive inhibition
# #                 #   v_rest, #resting potential
                
                
# #                   dt=1.0, **kwargs)
