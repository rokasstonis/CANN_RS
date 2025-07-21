import jax
import brainpy as bp
import brainpy.math as bm
import numpy as np
import os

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
        range_min = -bm.pi,
        range_max = bm.pi,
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
        self.sigma = sigma # CAUTION: this is a fraction of 2π, not the standard deviation of the Gaussian, see make_connections method
        self.m = mbar * tau / tau_v #scaled by the ratio of the time constants to adapt the firing rate adaptation term to the baseline activity of the network
        self.I_ext_mag = I_ext_mag
        self.adaptation = adaptation
        self.range_max = range_max  # Maximum value of the feature space
        self.range_min = range_min  # Maximum value of the feature space
        self.feature_range = range_max - range_min  # Range of the feature space  
        # self.J0 = J0  # maximum connection value

        #define the feature space
        self.theta = bm.linspace(self.range_min, self.range_max, self.n_cells+1)[0:-1]   # Head direction angles

        #initialize connectivity matrix
        W_exc = self.make_connections()
        self.conn_fft = bm.fft.fft(W_exc)  # FFT of the connectivity matrix for efficient computation

        self.reset_network()#################

    def make_connections(self):
        """
        Create the connectivity matrix for the head direction cells.
        The connectivity is based on Gaussian functions for excitatory connections only.
        """
        # W_exc = np.zeros((self.n_cells, self.n_cells))
        ###################
        distance = self.dist(bm.abs(self.theta[0] - self.theta))  # Distance from the first cell to itself

        # distance = bm.abs(self.theta - self.theta) #need to rewrite as it is a vectorized operation now
        # if distance > bm.pi: #take the shortest distance on the circle by approaching the other side of the circle
        #     distance = 2 * bm.pi - distance
        W_exc = self.alpha * bm.exp(-0.5 * bm.square(distance / self.sigma)) / (2 * bm.pi * self.sigma ** 2)

        #set the diagonal to 0 - avoiding self-connectivity
        bm.fill_diagonal(W_exc, 0)

        return W_exc
    
    def reset_network(self, initial_activity=None, initial_adaptation=None):
        # """
        # Reset the network state variables.
        # This method can be used to reinitialize the state of the network.

        # Parameters
        # ----------
        # initial_activity : np.ndarray, optional
        #     Initial activity of the head direction cells. If None, random small values are used.
        #     Alternatively, a specific initial activity can be provided as a numpy array of shape (n_cells,).
        #     Default is None.
        # """
        # # Initialize with small white noise
        # if initial_activity is None:
        #     self.u = bm.random.uniform(0.01, 0.1, self.n_cells) 
        # else:
        #     self.u = initial_activity.copy()

        # # Initialize adaptation variable
        # if initial_adaptation is None:
        #     self.v = bm.random.uniform(0.01, 0.1, self.n_cells) #np.zeros(self.n_cells)  # Start with no adaptation
        # else:
        #     self.v = initial_adaptation.copy()

        self.r = bm.Variable(bm.zeros(self.n_cells))
        self.u = bm.Variable(bm.zeros(self.n_cells))  # head direction cell
        self.v = bm.Variable(bm.zeros(self.n_cells))


    @property
    def derivative(self):
        du = lambda u, t, input: (-u + input - self.v )/ self.tau #input is TOTAL, it includes the external input and the excitatory input from other cells + noise ######
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v  
        return bp.JointEq([du, dv])
    
    def circle_period(self, A): #suitable for matrix operations
        B = bm.where(A > bm.pi, A - 2 * bm.pi, A)
        B = bm.where(B < -bm.pi, B + 2 * bm.pi, B)
        return B

    def dist(self, d):
        d = self.circle_period(d)
        d = bm.where(d > 0.5 * self.feature_range, d - self.feature_range, d)
        return d
    
    def map_I_ext(self, HD):
        angle_diff = bm.abs(self.theta - HD) 
        angle_diff = bm.minimum(angle_diff, 2 * bm.pi - angle_diff)
        return self.I_ext_mag * bm.exp(-angle_diff**2 / (2 * self.sigma ** 2))
    
    def simulate(self, HD, ThetaInput):

        #Calculating the synaptic input for each cell in the matrix
        I_ext = ThetaInput * self.map_I_ext(HD) #####add the ThetaInput to the external input
        r_fft = bm.fft.fft(self.r)
        I_recurrent = bm.real(bm.fft.ifft(r_fft * self.conn_fft))  # Recurrent input from other cells
        I_total = I_ext + I_recurrent + bm.random.randn(self.n_cells)*0.01

        # Simulate the dynamics
        u, v = self.integral(self.u, self.v, bp.share.load("t"), I_total, bm.dt)
        self.u.value = bm.where(u > 0, u, 0)  # Enforce non-negativity
        self.v.value = v
        self.r.value = bm.square(self.u) / (1.0 + self.k * bm.sum(bm.square(self.u)))  # Normalized activity with rescaled inhibition

    # def derivative(self, state, t, HD): #replace actiivty with a concatenated or 2D array of activity -> u  and v
    #     """
    #     Compute the dynamics of the head direction cells at time t.

    #     LATER ADD THE ANGULAR VELOCITY TERM!!!

    #     Parameters
    #     ----------
    #     activity : np.ndarray
    #         Current activity of the head direction cells.
    #     t : float
    #         Current time step.

    #     Returns
    #     -------
    #     np.ndarray
    #         Updated activity of the head direction cells.
    #     """
    #     u = state[:self.n_cells] #not self. since the most recent is extracted in the simulate function
    #     v = state[self.n_cells:]
        
    #     #apply activation function to the current activity
    #     r_1 = u**2 #self.activation_function(u) 
    #     r_2 = 1.0 + self.k * sum(r_1)  # Rescaled inhibition term
    #     r = r_1 / r_2  # Normalized activity with rescaled inhibition

    #     # enforce non-negativity!!!!!!!!!!!!!!!

    #     #calculate the excitatory input
    #     I_excite = self.W_exc @ r 

    #     if HD is not None:
    #         HD_t = HD(t)
    #         angle_diff = np.abs(self.theta - HD_t)
    #         angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)
    #         I_ext = self.I_ext_mag * np.exp(-angle_diff**2 / (2 * self.sigma ** 2))
    #     else:
    #         I_ext = np.zeros(self.n_cells)