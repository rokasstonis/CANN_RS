import jax
import brainpy as bp
import brainpy.math as bm
import numpy as np
import os

class HD_CANN(bp.DynamicalSystem):
    def __init__(
        self,
        n_cells=100,
        tau=10.0,
        tau_v=100.0,
        k=1,
        alpha=4.0,
        sigma=0.4,
        mbar = 75.0,
        I_ext_mag=3.0,
        range_min = -bm.pi,
        range_max = bm.pi,
        adaptation=True,  # Whether to use adaptation variable
        noise_strength=0.01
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
        super(HD_CANN, self).__init__()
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
        self.noise_strength = noise_strength
        self.feature_range = range_max - range_min  # Range of the feature space  
        # self.J0 = J0  # maximum connection value

        #define the feature space
        theta1 = bm.linspace(range_min, range_max, n_cells+1)
        self.theta = theta1[0:-1]   # Head direction angles, sliced for removing duplicates @ the boundaries

        #initialize connectivity matrix
        W_exc = self.make_connections()
        self.conn_fft = bm.fft.fft(W_exc)  # FFT of the connectivity matrix for efficient computation

        # self.reset_network()
        self.r = bm.Variable(bm.zeros(n_cells))
        self.u = bm.Variable(bm.zeros(n_cells))  # head direction cell
        self.v = bm.Variable(bm.zeros(n_cells))
        self.input = bm.Variable(bm.zeros(n_cells))
        self.centre = bm.Variable(bm.zeros(1))

        self.integral = bp.odeint(method="exp_euler", f=self.derivative)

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
        # W_exc = bm.where(bm.eye(self.n_cells, dtype=bool), 0, W_exc)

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
        self.input = bm.Variable(bm.zeros(self.n_cells))
        self.centre = bm.Variable(bm.zeros(1))  # Center of the activity bump


    @property
    def derivative(self):
        du = lambda u, t, input: (-u + input - self.v) / self.tau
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
    
    def input_HD(self, HD):######################## check theta
        angle_diff = bm.abs(self.theta - HD) 
        angle_diff = bm.minimum(angle_diff, 2 * bm.pi - angle_diff)
        return self.I_ext_mag * bm.exp(-angle_diff**2 / (2 * self.sigma ** 2))
    
    def get_centre(self, r, x):
        ''' 
        Calculates population vector centre (dominant head direction)
        
        Parameters:
        -----------
        r : array-like
            Firing rates of the HD cells.
        x : array-like
            Preferred directions of the HD cells.

        Returns:
        --------
        float
            Dominant head direction of the population.
        '''

        exppos = bm.exp(1j * x)                              # Convert HD angles to complex numbers on unit circle (exp(i*theta) or exp(i*x))
        center = bm.angle(bm.sum(exppos * r))                # Compute pop vec centre using complex sum of firing rates. Weights preferred directions by firing rates
        return center.reshape(-1,)                           # Return the pop vec centre
    
    def reset_state(self):
        self.r.value = bm.Variable(bm.zeros(self.n_cells))
        self.u.value = bm.Variable(bm.zeros(self.n_cells))
        self.v.value = bm.Variable(bm.zeros(self.n_cells))
        self.centre.value = bm.Variable(bm.zeros(1,))

    def update(self, HD, ThetaInput):
        self.centre = self.get_centre(r=self.r, x=self.theta)
        #Calculating the synaptic input for each cell in the matrix
        I_ext = ThetaInput * self.input_HD(HD) #####add the ThetaInput to the external input
        r_fft = bm.fft.fft(self.r)
        I_recurrent = bm.real(bm.fft.ifft(r_fft * self.conn_fft))  # Recurrent input from other cells
        I_total = I_ext + I_recurrent + bm.random.randn(self.n_cells)*self.noise_strength  

        # Simulate the dynamics
        u, v = self.integral(self.u, self.v, bp.share.load("t"), I_total, bm.dt)
        self.u.value = bm.where(u > 0, u, 0)  # Enforce non-negativity
        self.v.value = v
        self.r.value = bm.square(self.u) / (1.0 + self.k * bm.sum(bm.square(self.u)))  # Normalized activity with rescaled inhibition


class GC_CANN(bp.DynamicalSystem):
    def __init__(
        self,
        n_cells=30, #runs veery slow with n_cells > 10, but can be increased to 100 or more
        tau=10.0,
        tau_v=100.0,
        k=1,
        alpha=5.0,
        sigma=0.25,
        mbar = 75.0,
        I_ext_mag=3.0,
        num_hd=100,
        g = 1000,
        adaptation=True,  # Whether to use adaptation variable
        noise_strength=0.01,
        range_min = -bm.pi,
        range_max = bm.pi
    ):

        super(GC_CANN, self).__init__()

        self.n_cells_x = n_cells
        self.n_cells_y = n_cells
        self.n_cells = self.n_cells_x * self.n_cells_y #number of neurons in TWO DIMENSION
        self.tau = tau
        self.tau_v = tau_v
        self.k = k # global inhibition variable like in HD CANN
        self.alpha = alpha #equivalent to J0 in ZJ code
        self.sigma = sigma #half-width of the connection, CAUTION: this is a fraction of 2π, not the standard deviation of the Gaussian, see make_connections method
        self.mbar = mbar
        self.I_ext_mag = I_ext_mag
        self.num_hd = num_hd
        self.g = g
        self.alpha = alpha / g # max synaptic strength
        self.m = mbar * tau / tau_v
        self.adaptation = adaptation
        self.noise_strength = noise_strength
        self.Lambda = (bm.pi*2)/1
        self.range_max = range_max  # Maximum value of the feature space
        self.range_min = range_min  # Minimum value of the feature space
        self.feature_range = range_max - range_min

        #defining the feature space
        phi_x = bm.linspace(self.range_min, self.range_max, self.n_cells_x + 1)
        self.theta_x = phi_x[0:-1]
        phi_y = phi_x #in this version, the grid cell model is only for a square grid, so y is the same as x
        self.theta_y = phi_y[0:-1]
        x_grid, y_grid = bm.meshgrid(self.theta_x, self.theta_y) #2D grid with each dimension spanning 0 to 2pi
        self.x_grid = x_grid.flatten()
        self.y_grid = y_grid.flatten()
        self.value_grid = bm.stack([self.x_grid, self.y_grid]).T #each neuron is assigned a point in the 2D grid
        self.value_bump = self.value_grid *4
        self.rho = self.n_cells / (self.feature_range * self.feature_range) #n_cells**2 / (2 * np.pi)**2 #neuronal density
        self.dxy = 1/self.rho # stimulus density
        self.coor_transform = bm.array([[1 , -1/bm.sqrt(3)],[0, 2/bm.sqrt(3)]]) #transform matrix to convert the spatial loc to the coords on the hexagonal grid, like in Ji et al., 2024bm.array([[1, 0], [0, 1]]) #
        self.coor_transform_inv = bm.linalg.inv(self.coor_transform)  # Inverse transform matrix

        N_c = 8
        Candidate_center = bm.zeros([N_c,N_c,2])

        for ni in range(N_c):
            for nj in range(N_c):
                Candidate_center[ni,nj,0] = (-2+ni)*self.Lambda + (-2+nj)*self.Lambda/2
                Candidate_center[ni,nj,1] = (-2+nj)*self.Lambda * bm.sqrt(3)/2
        self.Candidate_center = Candidate_center.reshape([N_c**2,2])


        self.conn_mtx = self.make_connections() 

        self.r = bm.Variable(bm.zeros(self.n_cells))
        self.u = bm.Variable(bm.zeros(self.n_cells))
        self.v = bm.Variable(bm.zeros(self.n_cells))
        self.input = bm.Variable(bm.zeros(self.n_cells))
        # self.center_conjGCs = bm.zeros((self.n_cells, 2))
        self.bump = bm.Variable(bm.zeros(self.n_cells))
        self.centre = bm.Variable(bm.zeros(2))  # Center of the activity bump in the feature space
        self.centre_phase = bm.Variable(bm.zeros(2))  # Center of the activity bump in the phase space
        self.centre_pos = bm.Variable(bm.zeros(2))  # Center of the activity bump in the phase space

        self.integral = bp.odeint(method="exp_euler", f=self.derivative)
    

    @property
    def derivative(self):
        du = lambda u, t, I_recurrent: (-u + I_recurrent + self.input - self.v )/ self.tau #input is NOT TOTAL, it includes the external input and the excitatory input from other cells + noise ######
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v  
        return bp.JointEq([du, dv])

    def circle_period(self, d):
        '''
        Adjusts the input to be within the range of -pi to pi.
        '''
        d = bm.where(d > bm.pi, d - 2 * bm.pi, d)
        d = bm.where(d < -bm.pi, d + 2 * bm.pi, d)

        return d

    # def dist(self, d):
    #     d = self.circle_period(d)
    #     delta_x = d[:,0] + d[:,1]/2 #for hexagonal grid, the x coordinate is adjusted by the y coordinate
    #     delta_y = d[:,1] * bm.sqrt(3)/2 # for hexagonal grid, the y coordinate is adjusted by the x coordinate
    #     # delta_x = d[:, 0]
    #     # delta_y = d[:, 1]
    #     distance = bm.sqrt(delta_x ** 2 + delta_y ** 2)
    #     return distance

    def dist(self, d):
        d = self.circle_period(d)
        dis = bm.matmul(self.coor_transform_inv, bm.transpose(d)).T
        delta_x = d[:, 0]
        delta_y = d[:, 1]
        dis = bm.sqrt(delta_x ** 2 + delta_y ** 2)
        return dis
    
    def make_connections(self):
        @jax.vmap
        def create_a_single_con(v):
            d = self.dist(v - self.value_grid)
            W_exc = self.alpha * bm.exp(-0.5 * bm.square(d / (2 * self.sigma))) / (bm.sqrt(2 * bm.pi) * 2 * self.sigma)
            return W_exc
        return create_a_single_con(self.value_grid)

    def pos_to_phase(self, loc):
        '''
        Convert the position to the phase in the feature space.
        loc: np.ndarray, shape (2,) - the location of the animal in the environment (at a single point)
        Ji et al., 2024: To account for the hexagonal firing fields of grid cells, a mapping function is 
        applied to transform between the location in the physical space and the location in the phase space. 
        The mapping takes two steps: first, the transformation matrix projects onto two axes that are sixty degrees apart; 
        second, the modulo operation is applied to convert the transformed coordinate into a phase coordinate. 
        This means when the animal runs into a location away from the current location, the two locations can be wrapped to similar phases in the phase space.

        '''
        # loc = bm.array(loc)
        # loc = bm.dot(self.coor_transform, loc)
        phase = bm.matmul(self.coor_transform, loc*1)+ bm.pi  # convert the position to the coordinates on the hexagonal grid - 1 for later finding where the ratio should be
        phase_x = bm.mod(phase[0], 2 * bm.pi) - bm.pi
        phase_y = bm.mod(phase[1], 2 * bm.pi) - bm.pi
        Phase = bm.array([phase_x, phase_y])
        return Phase

    def get_input_from_conjunctive_GCs(self, loc, HDC_activity, ThetaModulation, PhaseOffset, HD_truth=bm.pi/4):
        '''
        Get the input from conjunctive GCs based on the location, head direction cell activity, theta modulation, and phase offset.
        loc: np.ndarray, shape (2,) - the location of the animal in the environment (at a single point)
        HDC_activity: np.ndarray, shape (n_cells,) - the activity of the head direction cells
        ThetaModulation: np.ndarray, shape (n_cells,) - the theta modulation of the conjunctive GCs
        PhaseOffset: np.ndarray, shape (n_cells,) - the phase offset of the conjunctive GCs
        HD_truth: float - the ground truth head direction (default: pi/4)
        '''
        assert bm.size(loc) == 2                                                    # Animal_location should be a 2D array

        
        # each head-direction cell corresponds to a group of Conjunctive grid cells, which in turn projects to pure grid cells with assymetric connections determined by offset(hd)
        num_hd = self.num_hd
        hd = bm.linspace(self.range_min, self.range_max, num_hd)
        #lag vector based on HD_truth (current HD) and Phase_Offset (how much input is shifted along movement direction)
        lag_vector = -bm.array([bm.cos(HD_truth), bm.sin(HD_truth)]) * PhaseOffset *1.2 #lag vector is in the direction of the movement, so it is negative
        offset = bm.array([bm.cos(hd), bm.sin(hd)]) * PhaseOffset + lag_vector.reshape(-1, 1)  # offset is the lag vector projected onto the head direction cells

        #find the ideal phase centers and calculate the input from conjunctive GCs
        self.center_conjGCs = self.pos_to_phase(loc.reshape([-1,1]) + offset.reshape(-1, num_hd))

        #calculate the input from conjunctive GCs
        input = bm.zeros([num_hd, self.n_cells])
        for j in range(num_hd):
            d = self.dist(bm.asarray(self.center_conjGCs[:,j]) - self.value_grid)
            input[j] = self.I_ext_mag * bm.exp(-0.25 * bm.square(d / self.sigma))

        #filter the lower activity HDCs and ensure that the influence of each head-direction cell is proportional to its activity, but the total influence remains constant
        max_hd = bm.max(HDC_activity)
        hd_weight = bm.where(HDC_activity>max_hd/3, HDC_activity, 0)
        hd_weight = hd_weight/bm.sum(hd_weight)

        I_total_hd = bm.matmul(input.transpose(), hd_weight).reshape(-1,) * ThetaModulation
        return I_total_hd
    
    def get_centre(self, loc):
        exppos_x = bm.exp(1j * self.x_grid)
        exppos_y = bm.exp(1j * self.y_grid)
        r = bm.where(self.r > bm.max(self.r) * 0.1, self.r, 0)
        
        # # self.centre = bm.zeros(2,)
        # self.centre[0] = bm.angle(bm.sum(exppos_x * r))  # x coordinate of the bump
        # self.centre[1] = bm.angle(bm.sum(exppos_y * r))  # y coordinate of the bump

        
        centre_phase= bm.array([bm.angle(bm.sum(exppos_x * r)), bm.angle(bm.sum(exppos_y * r))])    # (modified) Multiplies position vector (exppos_x) by activity (r) & sums results to get weighted pop vector, then extracts phase (bm.angle()) to get dominant firing location
        self.centre_phase.value = centre_phase                                                      # (modified) Updates population activity centre                                                                    

        centre_pos = bm.zeros(2)                                                                  # Initialise array to store population vector centre
        centre_pos = bm.matmul(self.coor_transform_inv, centre_phase) / 1
        Candidate_center = self.Candidate_center + centre_pos
        distances = bm.linalg.norm(Candidate_center - loc, axis=1)

        # 找到最小距离的点的索引
        closest_index = bm.argmin(distances)

        # 找到最近的点
        self.centre_pos = Candidate_center[closest_index]
        self.centre_pos.value = centre_phase

        # centre_phase_ext= bm.array([bm.angle(bm.sum(exppos_x * self.input)), bm.angle(bm.sum(exppos_y * self.input))])    # (modified) Multiplies position vector (exppos_x) by activity (r) & sums results to get weighted pop vector, then extracts phase (bm.angle()) to get dominant firing location
        # self.centre_I.value = centre_phase_ext                               # (modified) Updates population activity centre


        self.centre[0] = bm.angle(bm.sum(exppos_x * r))                                             # Multiplies position vector (exppos_x) by activity (r) & sums results to get weighted pop vector, then extracts phase (bm.angle()) to get dominant firing location
        self.centre[1] = bm.angle(bm.sum(exppos_y * r))   

        # centre_pos = bm.zeros(2,)
        # centre_pos = bm.matmul(, centre_phase)  # convert the phase to the coordinates on the hexagonal grid

        d = bm.asarray(self.centre_pos) - self.value_bump
        delta_x = d[:, 0]
        delta_y = d[:, 1]
        dis = bm.sqrt(delta_x ** 2 + delta_y ** 2)
        self.bump = self.I_ext_mag * bm.exp(-bm.square(dis / self.sigma))

    def reset_state(self):
        self.r = bm.Variable(bm.zeros(self.n_cells))
        self.u = bm.Variable(bm.zeros(self.n_cells))
        self.v = bm.Variable(bm.zeros(self.n_cells))
        self.input.value = bm.Variable(bm.zeros(self.n_cells))

    def update(self, loc, HDC_activity, ThetaModulation, PhaseOffset, HD_truth=bm.pi/4): 
        #in this model the input comes from the conjunctive GCs that receive position, HD and theta modulation inputs.
        self.get_centre(loc)

        I_conjunctive = self.get_input_from_conjunctive_GCs(loc, HDC_activity, ThetaModulation, PhaseOffset, HD_truth)
        self.input = I_conjunctive

        I_recurrent = bm.matmul(self.conn_mtx, self.r) + self.noise_strength * bm.random.randn((self.n_cells))  # Recurrent input from other cells, with some noise

        u,v = self.integral(self.u, self.v, bp.share["t"], I_recurrent, bm.dt)
        self.u.value = bm.where(u > 0, u, 0)
        self.v.value = v
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = self.g*r1 / r2 #activity of the cells ~membrane potential, but normalized by the global inhibition term to ensure that the activity is bounded and does not diverge
    

          # get the center of the bump in the feature space

class PC_CANN(bp.DynamicalSystem):
    def __init__(
        self,
        n_cells=10,
        env_min=-bm.pi,
        env_max=bm.pi,
        Grid_type='Hexagonal',  # 'Rectangle' or 'Hexagonal'
        tau=10.0,
        tau_v=100.0,
        k=1,
        g=1000,  # global inhibition variable like in HD CANN
        alpha=4.0, #try smaller
        sigma=0.4,
        mbar = 75.0,
        I_ext_mag=3.0,
        noise_strength=0.01,
        GC_net=None,  # Grid cell network to connect to for now just one but make an array input of objects in the future TODO
        A_plus=0.01,
        A_minus=0.012 
        # range_min = -bm.pi,
        # range_max = bm.pi
    ):
        super(PC_CANN, self).__init__()

        self.n_cells_x = n_cells
        self.n_cells_y = n_cells
        self.n_cells = self.n_cells_x * self.n_cells_y
        self.env_min = env_min
        self.env_max = env_max
        self.tau = tau
        self.tau_v = tau_v
        self.k = k
        self.g = g  
        self.alpha = alpha / 1 #strength of the excitatory connections
        self.sigma = sigma # CAUTION: this is a fraction of 2π, not the standard deviation of the Gaussian, see make_connections method
        self.m = mbar * tau / tau_v #scaled by the ratio of the time constants to adapt the firing rate adaptation term to the baseline activity of the network
        self.I_ext_mag = I_ext_mag #direct POSITIONAL input to the place cells
        self.noise_strength = noise_strength
        self.A_plus = A_plus
        self.A_minus = A_minus
        # self.range_max = range_max  # Maximum value of the feature space
        # self.range_min = range_min  # Minimum value of the feature space
        # self.feature_range = range_max - range_min  # Range of the feature space  

        # #define the feature space
        # theta1 = bm.linspace(range_min, range_max, n_cells+1)
        # self.theta = theta1[0:-1]   # Head direction angles, sliced for removing duplicates @ the boundaries

        # #initialize connectivity matrix
        # W_exc = self.make_connections()
        # self.conn_fft = bm.fft.fft(W_exc)  # FFT of the connectivity matrix for efficient computation

        # #initialize state variables
        # self.r = bm.Variable(bm.zeros(n_cells))
        # self.u = bm.Variable(bm.zeros(n_cells))  # head direction cell
        # self.v = bm.Variable(bm.zeros(n_cells))
        # self.input = bm.Variable(bm.zeros(n_cells))

        #defining the feature space
        self.x_range = self.env_max - self.env_min
        self.x = bm.linspace(self.env_min, self.env_max, self.n_cells_x + 1)[:-1]  # x coordinates of the cells
        self.y = self.x  # y coordinates of the cells, same as x for square grid
        

        x_grid, y_grid = bm.meshgrid(self.x, self.y)  # 2D grid with each dimension spanning env_min to env_max
        self.x_grid = x_grid.flatten()
        self.y_grid = y_grid.flatten()
        self.value_grid = bm.stack([self.x_grid, self.y_grid]).T # (n_cells, 2) - contains the x and y coords in the 2D feature space for each cell
        
        # #defining the feature space - this is taken from GC_CANN
        # phi_x = bm.linspace(self.range_min, self.range_max, self.n_cells_x + 1)
        # self.theta_x = phi_x[0:-1]
        # phi_y = phi_x #in this version, the grid cell model is only for a square grid, so y is the same as x
        # self.theta_y = phi_y[0:-1]
        # x_grid, y_grid = bm.meshgrid(self.theta_x, self.theta_y) #2D grid with each dimension spanning 0 to 2pi
        # self.x_grid = x_grid.flatten()
        # self.y_grid = y_grid.flatten()
        # self.value_grid = bm.stack([self.x_grid, self.y_grid]).T #each neuron is assigned a point in the 2D grid
        
        self.GC_net = GC_net  # Grid cell network to connect to, should be an instance of GC_CANN

        #============== Coordinate Transform Matrix ===========         Copied from GCs. Placeholder for now. May not be necessary.
        if Grid_type == 'Hexagonal':
            self.coor_transform = bm.array([[1 , -1/bm.sqrt(3)],[0, 2/bm.sqrt(3)]])     # Transformation matrix for converting spatial coordinates to hexagonal grid coordinates
            self.coor_transform_inv= bm.linalg.inv(self.coor_transform)                 # Inverse of the transformation matrix

    
        if Grid_type == 'Rectangular':
            self.coor_transform = bm.array([[1, 0], [0, 1]])                            # No transformation applied. Grid cells encode spatial locations directly
            self.coor_transform_inv= self.coor_transform                                # Inverse of the transformation matrix, not actually inverted here, but defined so that operations can be performed without checking the grid type

        #Creating a PC to PC connectivity matrix
        self.conn_mtx_PC= bm.Variable(self.make_connections())  # Create the connectivity matrix for the place cells
        self.conn_mtx_PC_copy = self.conn_mtx_PC.copy()  # Copy of the connectivity matrix for later use

        #Creating a GC to PC connectivity matrix, TODO: add ability to simultaneously create more than one matrix across different modules
        # if self.GC_net:
        self.GC_to_PC_conn_mtx_mod1 = bm.Variable(self.make_conn_GC_to_PC()) 


        #Initialize the avg activity of the GC and PC functions. TODO: make this into a function that creates these across many GC modules
        #TODO: make this create different averages for the PC-PC conn mtx and GC-PC conn mtx
        self.pre_avgr= bm.Variable(bm.zeros(self.GC_net.n_cells) * 0.3)  # Pre-synaptic average rate
        self.post_avgr= bm.Variable(bm.zeros(self.n_cells) * 0.3)  # Post-synaptic average rate

        # Separate STDP variables for GC→PC connections
        self.pre_avgr_GC_PC = bm.Variable(bm.zeros(self.GC_net.n_cells) * 0.3)
        self.post_avgr_GC_PC = bm.Variable(bm.zeros(self.n_cells) * 0.3)

        #for Hebbian connectivity weigth update using covariance
        self.pre_post_avgr_GC_PC = bm.Variable(bm.zeros((self.GC_net.n_cells, self.n_cells)) * 0.3)  # Pre-synaptic average rate for GC-PC connections
        
        # Separate STDP variables for PC→PC connections
        self.pre_avgr_PC_PC = bm.Variable(bm.zeros(self.n_cells) * 0.3)
        self.post_avgr_PC_PC = bm.Variable(bm.zeros(self.n_cells) * 0.3)

        # for Hebbian connectivity weigth update using covariance
        self.pre_post_avgr_PC_PC = bm.Variable(bm.zeros((self.n_cells, self.n_cells)) * 0.3)  # Pre-synaptic average rate for PC-PC connections

        

        #TODO: add theta modulation
        #TODO: calcualte the phase input into the PCs across different grid modules: the grid spacing, orientation (translation) and phase offset have to be changing across modules
        #TODO initialize state variables
        #TODO also come up with the backwardprojecting place cell input to GCs to check for the sweep characteristics later: ' there are abundant feedback projections from place cells to deep layers of MEC (Deadwyler et al., 1975)'
        #TODO: add a BTSP learning rule to the mix


        self.r = bm.Variable(bm.zeros(self.n_cells))
        self.u = bm.Variable(bm.zeros(self.n_cells))
        self.v = bm.Variable(bm.zeros(self.n_cells))
        self.I_GC = bm.Variable(bm.zeros(self.n_cells))
        # self.I_ext = bm.Variable(bm.zeros(self.n_cells))

        self.integral = bp.odeint(method="exp_euler", f=self.derivative)

    @property
    def derivative(self):
        du = lambda u, t, I_recurrent: (-u + I_recurrent + self.I_GC  - self.v )/ self.tau #+ self.I_ext self.input is NOT TOTAL, it includes the external input and the excitatory input from other cells + noise ######
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v  
        return bp.JointEq([du, dv])
    
    def make_connections(self, Gaussian = False): #TODO: initialise the connectivity as random
        """
        Create the connectivity matrix for the PLACE CELLS where the connectivity is based on Gaussian functions for excitatory connections only.
        The function is identical to the one used to set the excitatory connection matrix in the GC_CANN class.
        """
        if Gaussian:  # If Gaussian connections are desired
            @jax.vmap
            def create_a_single_con(v):
                d = self.dist_lin(v - self.value_grid)
                W_exc = self.alpha * bm.exp(-0.5 * bm.square(d / (2 * self.sigma))) / (bm.sqrt(2 * bm.pi) * 2 * self.sigma) #TODO: add shunt inhibition
                # W_exc = self.alpha * bm.exp(-bm.square(d) / (2 * self.sigma ** 2)) + h
                # # Set diagonal to 0
                # W_exc = bm.where(bm.eye(self.n_cells, dtype=bool), 0, W_exc)#######
                return W_exc
            return create_a_single_con(self.value_grid)
        else: # If random connections are desired
            return bm.random.uniform(0, self.alpha/50, (self.n_cells, self.n_cells))

    def make_conn_GC_to_PC(self): #in case the connectivity matrix should be varied, add more parameters
        #adjust the max connectivity strength by the ratio between the n_cells in GC and PC
        rescaled_alpha_term= (self.n_cells/ self.GC_net.n_cells)**0.5 #TODO: with multiple GC modules projecting to the same pop of PCs may need to divide by the number 
        alpha_GC = self.I_ext_mag * rescaled_alpha_term

        #convert pos in the value grid for place cells to phase
        pc_phase = self.pos_to_phase(self.value_grid.T).T #since the function expects an array of shape (2, n_cells)
        gc_phase = self.GC_net.value_grid

        @jax.vmap
        def get_W_exc(v): 
                diff = v-pc_phase
                d_circ= self.circle_period(diff)
                d = self.dist_lin(d_circ)                                                          # Distance between preferred PC phase and preferred GC phase
                W_exc = alpha_GC * bm.exp(-0.5 * bm.square(d / (2 * self.sigma))) / (bm.sqrt(2 * bm.pi) * 2 * self.sigma)
                return W_exc                                                                       # Connection strenght between each GC and each PC
        J_conn= get_W_exc(gc_phase)
        return J_conn  # Return the connectivity matrix for the place cells


    def circle_period(self, d):
        '''
        Adjusts the input to be within the range of -pi to pi.
        '''
        d = bm.where(d > bm.pi, d - 2 * bm.pi, d)
        d = bm.where(d < -bm.pi, d + 2 * bm.pi, d)

        return d
    
    def dist_lin(self, d):

        delta_x = d[:, 0]
        delta_y = d[:, 1]
        dis = bm.sqrt(delta_x ** 2 + delta_y ** 2)
        return dis
    
    def dist_circ(self, d):
        """
        Calculate the circular distance between two points in the feature space.
        d: np.ndarray, shape (n_cells, 2) - the difference between the position and the value grid
        """
        d = self.circle_period(d)
        dis = bm.where(d > 0.5 * self.GC_net.feature_range, d - self.GC_net.feature_range, d)
        return dis

    def pos_to_act(self, loc):
        """
        Convert the position to the activity in the feature space for place cells.
        loc: np.ndarray, shape (2,) - the location of the animal in the environment (at a single point)
        """
        assert bm.size(loc) == 2  # loc should be a 2D array

        inputs = bm.zeros(self.n_cells)  
        ext_inputs = loc.reshape([1, -1])

        d = self.dist_lin(bm.asarray(ext_inputs - self.value_grid))
        inputs = self.I_ext_mag * bm.exp(-0.5 * bm.square(d / self.sigma))
        return inputs

    def pos_to_phase(self, loc):
        '''
        Convert the position to the phase in the feature space.
        loc: np.ndarray, shape (2,) - the location of the animal in the environment (at a single point)
        Ji et al., 2024: To account for the hexagonal firing fields of grid cells, a mapping function is 
        applied to transform between the location in the physical space and the location in the phase space. 
        The mapping takes two steps: first, the transformation matrix projects onto two axes that are sixty degrees apart; 
        second, the modulo operation is applied to convert the transformed coordinate into a phase coordinate. 
        This means when the animal runs into a location away from the current location, the two locations can be wrapped to similar phases in the phase space.
        This is simply copied from the GC_CANN class - use a transposed matrix to match the expected shape of the loc input
        '''
        # loc = bm.array(loc)
        # loc = bm.dot(self.coor_transform, loc)
        phase = bm.matmul(self.coor_transform, loc)+ bm.pi  # convert the position to the coordinates on the hexagonal grid - 1 for later finding where the ratio should be
        phase_x = bm.mod(phase[0], 2 * bm.pi) - bm.pi
        phase_y = bm.mod(phase[1], 2 * bm.pi) - bm.pi
        # Stack results: (N, 2)
        Phase = bm.array([phase_x, phase_y])
        return Phase

    # def pos_to_phase(self, loc):
    #     # Accepts loc as (N, 2) or (2, N)
    #     loc = bm.asarray(loc)
    #     if loc.shape[0] == 2 and loc.ndim == 2:
    #         loc = loc.T  # Now (N, 2)
    #     phase = bm.matmul(loc, self.coor_transform.T) + bm.pi  # (N, 2)
    #     phase_x = bm.mod(phase[:, 0], 2 * bm.pi) - bm.pi
    #     phase_y = bm.mod(phase[:, 1], 2 * bm.pi) - bm.pi
    #     return bm.stack([phase_x, phase_y], axis=1)  # (N, 2)

    def update_conn_Hebbian(
        self,
        pre_avg,
        post_avg,
        pre_post_avg,
        pre_r,
        post_r,
        conn_new,
        tau_pre=200,
        tau_post=200,
        tau_prepost=200,
        learning_rate=0.01):

        #expotnetially decaying weighted averages: the larger the tau, the slower the decay
        pre_avg.value += 1 / tau_pre * (pre_r.value - pre_avg.value)
        post_avg.value += 1 / tau_post * (post_r.value - post_avg.value)
        pre_post_avg.value += 1 / tau_prepost * (bm.outer(pre_r.value, post_r.value) - pre_post_avg.value)

        # Compute covariance of neuronal activity across the two layers: cov(rᵢ, rⱼ) = ⟨rᵢ rⱼ⟩ - ⟨rᵢ⟩⟨rⱼ⟩
        cov_matrix = pre_post_avg - bm.outer(pre_avg, post_avg)

        # Update weights
        conn = conn_new.value + learning_rate * cov_matrix

        # Optional: clip weights
        conn = bm.where(conn < 0, 0, conn)  # Ensure weights are less than alpha
        conn = bm.where(conn < self.alpha, conn, self.alpha)  # Ensure weights are less than alpha

        return conn

    def update_conn_STDP(self,
                         pre_r,
                         post_r,
                         conn_mtx,
                         pre_avgr,
                         post_avgr,
                         tau_STDP_pre = 50,
                         tau_STDP_post = 50,
                         learning_rate = 0.01,
                         J_max = 1.0,
                         scaled_learning_rate = True):
        """
        Update the connectivity matrix using trace-based STDP rule.
        Parameters
        ----------
        pre : np.ndarray
            Pre-synaptic activity.
        post : np.ndarray
            Post-synaptic activity.
        tau_STDP_pre : float
            Time constant for pre-synaptic trace decay (default: 50).
        tau_STDP_post : float
            Time constant for post-synaptic trace decay (default: 50).
        learning_rate : float
            Learning rate for weight updates (default: 0.01).
        J_max : float
            Maximum weight value (default: 1.0).
        scaled_learning_rate : bool
            Whether to scale learning rates based on current weights (default: True).
        """
        # Exponential decay of traces with new activity in discrete time steps
        # τ_pre * d(trace_pre)/dt = -trace_pre + spike_pre(t)
        # τ_post * d(trace_post)/dt = -trace_post + spike_post(t)
        dt = bm.dt
        pre_avgr.value += (dt / tau_STDP_pre) * (pre_r.value - pre_avgr.value)
        post_avgr.value += (dt / tau_STDP_post) * (post_r.value - post_avgr.value)

        # Compute LTP and LTD terms
        # LTP: pre-synaptic trace × current post-synaptic activity
        ltp_term = bm.outer(pre_avgr.value, post_r.value)
        # LTD: current pre-synaptic activity × post-synaptic trace
        ltd_term = bm.outer(pre_r.value, post_avgr.value)

        if scaled_learning_rate:
        # Weight-dependent learning rates (prevents runaway weights)
            A_plus = self.A_plus * (1 - conn_mtx / J_max)**2  # decays as w approaches J_max
            A_minus = self.A_minus  # or could also be weight-dependent
        else:
            A_plus = self.A_plus
            A_minus = self.A_minus

        # weight change
        dW = learning_rate * ((A_plus * ltp_term) - (A_minus * ltd_term))

        # # Update connectivity matrix
        # conn_mtx.value += dW #TODO: add weight decay constant * previous matrix

        # # Clip weights to prevent negative values and enforce bounds
        # conn_mtx.value = bm.clip(conn_mtx.value, 0, J_max)

        return dW #conn_mtx

    def reset_state(self):
        """
        Reset the state of the place cell network.
        """
        self.r.value = bm.Variable(bm.zeros(self.n_cells))
        self.u.value = bm.Variable(bm.zeros(self.n_cells))
        self.v.value = bm.Variable(bm.zeros(self.n_cells))
        self.I_GC.value = bm.Variable(bm.zeros(self.n_cells))
        # self.I_ext.value = bm.Variable(bm.zeros(self.n_cells))
        
        # Reset average rates for STDP
        # self.pre_avgr = bm.Variable(bm.zeros(self.GC_net.n_cells) * 0.3)
        # self.post_avgr = bm.Variable(bm.zeros(self.n_cells) * 0.3)


    def update(self, loc, GC_modules_activity):
        """
        Update the state of the place cell network based on the current location and input from grid cells.
        Parameters
        ----------
        loc : np.ndarray
            Current location of the animal in the environment (shape: (2,)).
        GC_module_input : np.ndarray
            Input from grid cells, which is a matrix of shape (n_cells, n_modules) where n_modules is the number of grid cell modules and r is their activity.
        """
        print(f"GC activity shape: {GC_modules_activity.shape}")  # (100,)
        print(f"Connectivity matrix shape: {self.GC_to_PC_conn_mtx_mod1.shape}")  # (100, 100)
        
        
        # ################STDP################
        # ### GC to PC
        # dW = self.update_conn_STDP(
        #     pre_r=GC_modules_activity,  # activity of the grid cells
        #     post_r=self.r,  # activity of the place cells
        #     conn_mtx=self.GC_to_PC_conn_mtx_mod1,  # connectivity matrix for place cells TODO: initiate the connectivity matrix beforehand!!!!!!!!!!!!!!!!!!
        #     pre_avgr=self.pre_avgr_GC_PC,  # Use GC→PC specific variables
        #     post_avgr=self.post_avgr_GC_PC,  # average activity of the grid cells
        #     tau_STDP_pre=50,  # time constant for pre-synaptic trace decay
        #     tau_STDP_post=50,  # time constant for post-synaptic trace decay
        #     learning_rate=0.01,  # learning rate for weight updates
        #     J_max=0.5,  # maximum weight value
        #     scaled_learning_rate=False  # whether to scale learning rates based on current weights
        # )
        # self.GC_to_PC_conn_mtx_mod1.value += 0*dW
        # # def GC_to_PC_conn_mtx(GC_module_input, ...mtx, ...activity) # for len(GC_module_input, axis = 1)
        # #     mtx = update_conn_STDP(self, pre.r, post.r)
        # #     return mtx

        

        # ## PC to PC within the same layer
        # self.conn_mtx_PC = self.update_conn_STDP(
        #     pre_r=self.r,  # activity of the place cells
        #     post_r=self.r,  # activity of the place cells
        #     conn_mtx=self.conn_mtx_PC,  # connectivity matrix for place cells
        #     pre_avgr=self.pre_avgr_PC_PC,  # Use PC→PC specific variables
        #     post_avgr=self.post_avgr_PC_PC,  # average activity of the grid cells
        #     tau_STDP_pre=50,  # time constant for pre-synaptic trace decay
        #     tau_STDP_post=50,  # time constant for post-synaptic trace decay
        #     learning_rate=0.01,  # learning rate for weight updates
        #     J_max=0.5,  # maximum weight value
        #     scaled_learning_rate=True  # whether to scale learning rates based on current weights
        # )

        # ####################################

        
        new_GC_PC = self.update_conn_Hebbian(
            pre_r = GC_modules_activity,  # activity of the grid cells
            post_r = self.r,  # activity of the place cells
            conn_new = self.GC_to_PC_conn_mtx_mod1,  # connectivity matrix for place cells
            pre_avg = self.pre_avgr_GC_PC,  # Use GC→PC specific variables
            post_avg = self.post_avgr_GC_PC,  # average activity of the grid cells
            pre_post_avg = self.pre_post_avgr_GC_PC
        )  


        self.GC_to_PC_conn_mtx_mod1.value = new_GC_PC  # Update the connectivity matrix for place cells

        # tau_pre=200
        # tau_post=200
        # tau_prepost=200
        # learning_rate=0.01

        # #expotnetially decaying weighted averages: the larger the tau, the slower the decay

        # #maybe set the GC_modules _activity to self.variable here?
        # self.pre_avgr_GC_PC.value += 1 / tau_pre * (GC_modules_activity - self.pre_avgr_GC_PC.value)
        # self.post_avgr_GC_PC.value += 1 / tau_post * (self.r.value - self.post_avgr_GC_PC.value)
        # self.pre_post_avgr_GC_PC.value += 1 / tau_prepost * (bm.outer(GC_modules_activity, self.r.value) - self.pre_post_avgr_GC_PC.value)

        # # Compute covariance of neuronal activity across the two layers: cov(rᵢ, rⱼ) = ⟨rᵢ rⱼ⟩ - ⟨rᵢ⟩⟨rⱼ⟩
        # cov_matrix = self.pre_post_avgr_GC_PC.value - bm.outer(self.pre_avgr_GC_PC, self.post_avgr_GC_PC)

        # # Update weights
        # self.GC_to_PC_conn_mtx_mod1 += learning_rate * (cov_matrix) 

        # # Optional: clip weights
        # self.GC_to_PC_conn_mtx_mod1.value = bm.where(self.GC_to_PC_conn_mtx_mod1.value > 0, self.GC_to_PC_conn_mtx_mod1.value, 0)  # Ensure weights are less than alpha
        # self.GC_to_PC_conn_mtx_mod1.value = bm.where(self.GC_to_PC_conn_mtx_mod1.value < self.alpha, self.GC_to_PC_conn_mtx_mod1.value, self.alpha)  # Ensure weights are less than alpha


        new_PC_PC = self.update_conn_Hebbian(
            pre_r = self.r,  # activity of the place cells
            post_r = self.r,  # activity of the place cells
            conn_new = self.conn_mtx_PC,  # connectivity matrix for place cells
            pre_avg = self.pre_avgr_PC_PC,  # Use PC→PC specific variables
            post_avg = self.post_avgr_PC_PC,  # average activity of the grid cells
            pre_post_avg = self.pre_post_avgr_PC_PC
        )                                           

        self.conn_mtx_PC.value = new_PC_PC  # Update the connectivity matrix for place cells
        
        self.I_GC = bm.matmul((self.GC_to_PC_conn_mtx_mod1).T, GC_modules_activity) #might need to transpose the GC_to_PC_conn_mtx here, but not sure yet

        ## External sensory input from the alternative streams
        # self.I_ext = self.pos_to_act(loc)

        I_recurrent = bm.matmul(self.conn_mtx_PC, self.r) + self.noise_strength * bm.random.randn((self.n_cells))

        u,v = self.integral(self.u, self.v, bp.share["t"], I_recurrent, bm.dt)
        self.u.value = bm.where(u > 0, u, 0)
        self.v.value = v
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = self.g*r1 / r2 
    

        


    
    