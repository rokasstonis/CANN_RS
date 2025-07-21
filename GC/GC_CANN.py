import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import odeint

class GC_CANN:
    def __init__(
        self,
        n_cells=30, #runs veery slow with n_cells > 10, but can be increased to 100 or more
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
        adaptation=True,  # Whether to use adaptation variable
        noise_strength=0.01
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
        self.m = mbar * tau / tau_v
        self.adaptation = adaptation
        self.noise_strength = noise_strength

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
        @jax.vmap
        def create_a_single_con(v):
            d = self.distance(v - self.value_grid)
            W_exc = self.J0 * jnp.exp(-0.5 * jnp.square(d / (2 * self.sigma))) / (jnp.sqrt(2 * jnp.pi) * 2 * self.sigma)
            return W_exc
        return create_a_single_con(self.value_grid)

    def distance(self, d):
        d = jnp.mod(d, 2 * jnp.pi)
        delta_x = d[:, 0]
        delta_y = d[:, 1]
        dis = jnp.sqrt(delta_x ** 2 + delta_y ** 2)
        return dis
    
    def reset(self):
        self.v = np.zeros((self.n_cells, self.n_cells))
        self.u = np.zeros((self.n_cells, self.n_cells))
        self.r = np.zeros((self.n_cells, self.n_cells))
        self.I_ext = np.zeros((self.n_cells, self.n_cells))
        # add self.centre and self.centreI


    def derivative(self, state, t, GC_input=None): #GC_input is currently more of a placeholder
        u = state[:self.n_cells*self.n_cells].reshape(self.n_cells, self.n_cells)
        v = state[self.n_cells*self.n_cells:].reshape(self.n_cells, self.n_cells)
        r_1 = u**2
        r_2 = 1.0 + self.k * np.sum(r_1)
        r = self.g * r_1 / r_2

        I_excite = self.conn_matrix @ r.flatten() + self.noise_strength * np.random.randn(self.n_cells**2) #flattened for faster computation : self.noise_strength * np.random.randn(self.n_cells)
        I_excite = I_excite.reshape(self.n_cells, self.n_cells)

        # Compute external input at this time
        if GC_input is not None:
            x0, y0 = GC_input(t) #currently both have to be in the range of 0 to 2pi
            dx = np.abs(self.x_grid.reshape(self.n_cells, self.n_cells) - x0)
            dx = np.minimum(dx, 2*np.pi - dx)
            dy = np.abs(self.y_grid.reshape(self.n_cells, self.n_cells) - y0)
            dy = np.minimum(dy, 2*np.pi - dy)
            dist2 = dx**2 + dy**2
            I_ext = self.I_ext_mag * np.exp(-dist2 / (2 * self.sigma**2)) ###############################
        else:
            I_ext = np.zeros((self.n_cells, self.n_cells))

        du = (-u + I_excite + I_ext - v) / self.tau
        dv = (-v + self.m * u) / self.tau_v
        return np.concatenate((du.flatten(), dv.flatten()))

    def simulate(self, duration=1000, GC_input=None, dt=1): #, loc=None, HDC_activity=None - will be used later for the HD CANN input
        t = np.arange(0, duration, dt)
        state = np.concatenate((np.maximum(self.u, 0).flatten(), self.v.flatten()))

        self.I_ext = np.zeros((self.n_cells, self.n_cells)) #replace this with the transformed input from the HD CANN
        
        state_history = odeint(
        self.derivative,
        state,
        t,
        args=(GC_input,)
        )

        activity_history = state_history[:, :self.n_cells**2].reshape(-1, self.n_cells, self.n_cells)
        adaptation_history = state_history[:, self.n_cells**2:].reshape(-1, self.n_cells, self.n_cells)
        self.u = np.maximum(activity_history[-1], 0)
        self.v = adaptation_history[-1]
        return t, np.maximum(activity_history, 0), adaptation_history





