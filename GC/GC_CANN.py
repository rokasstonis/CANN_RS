import numpy as np
from scipy.integrate import odeint

class GC_CANN:
    def __init__(
        self,
        n_cells=1000,
        tau=10.0,
        tau_v=100.0,
        k=1,
        alpha=4.0,
        sigma=0.8,
        mbar = 75.0,
        I_ext_mag=3.0,
        J0=5.0,
        num_hd=100,
        g = 1000,
        adaptation=True  # Whether to use adaptation variable
    ):
        self.n_cells = n_cells
        self.tau = tau
        self.tau_v = tau_v
        self.k = k
        self.alpha = alpha
        self.sigma = sigma
        self.mbar = mbar
        self.I_ext_mag = I_ext_mag
        self.num_hd = num_hd
        self.g = g
        self.J0 = J0/g # max synaptic strength
        self.adaptation = adaptation

        #defining the feature space
        