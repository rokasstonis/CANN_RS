import jax
import numpy as np
from scipy.integrate import odeint

class GC_CANN:
    def __init__(
        self,
        n_cells=500,
        tau=10.0,
        tau_v=100.0,
        k=1,
        alpha=4.0,
        sigma=0.25,
        mbar = 75.0,
        I_ext_mag=3.0,
        J0=5.0,
        num_hd=100,
        g = 1000,
        adaptation=True  # Whether to use adaptation variable
    ):
        self.n_cells = n_cells #number of neurons in ONE DIMENSION
        self.tau = tau
        self.tau_v = tau_v
        self.k = k # global inhibition variable like in HD CANN
        self.alpha = alpha
        self.sigma = sigma #half-width of the connection 
        self.mbar = mbar
        self.I_ext_mag = I_ext_mag
        self.num_hd = num_hd
        self.g = g
        self.J0 = J0/g # max synaptic strength
        self.adaptation = adaptation

        #defining the feature space
        phi_x = np.linspace(0, 2*np.pi, self.n_cells + 1)
        self.x = phi_x[0:-1]
        phi_y = np.linspace(0, 2*np.pi, self.n_cells + 1)
        self.y = phi_y[0:-1]
        x_grid, y_grid = np.meshgrid(self.x, self.y) #2D grid with each dimension spanning 0 to 2pi
        self.x_grid = x_grid.flatten()
        self.y_grid = y_grid.flatten()
        self.value_grid = np.stack((self.x_grid, self.y_grid)).T #each neuron is assigned a point in the 2D grid
        self.rho = n_cells**2 / (2 * np.pi)**2 #neuronal density
        self.dxy = 1/self.rho # stimulus density
        self.coor_transform = np.array([[1 , -1/np.sqrt(3)],[0, 2/np.sqrt(3)]]) #transform matrix to convert the spatial loc to the coords on the hexagonal grid, like in Ji et al., 2024

        self.conn_matrix = self.make_connections() #connectivity matrix for the network, each neuron is connected to all other neurons

        self.reset() #reset the state variables


    def make_connections(self):
        @jax.vmap # parallel computation over the whole connectivity matrix rather than one by one
        def create_a_single_con(v):
            d = self.distance(v - self.value_grid)
            W_exc = self.J0*np.exp(-0.5 * np.square(d / 2*self.sigma)) / (np.sqrt(2 * np.pi) * 2*self.sigma)
            return W_exc
        return create_a_single_con(self.value_grid)

    def distance(self, d):
        d = np.mod(d, 2*np.pi)
        delta_x = d[:, 0]
        delta_y = d[:, 1]
        dis = np.sqrt(delta_x ** 2 + delta_y ** 2)
        return dis
    
    def reset(self):
        self.v = np.zeros((self.n_cells))
        self.u = np.zeros((self.n_cells))
        self.r = np.zeros((self.n_cells))
        self.I_ext = np.zeros((self.n_cells))
        #add self.centre and self.centreI


