from GC_CANN import GC_CANN

import numpy as np
from scipy import stats as stats
from matplotlib import pyplot as plt
import os

def GC_input(t):
    x0 = np.pi + 0.01 * t  # or any value in [0, 2*np.pi)
    y0 = np.pi + 0.02 * t
    return x0 % (2*np.pi), y0 % (2*np.pi)

input_x = []
input_y = []
for tt in range(0, 1000):
    x0, y0 = GC_input(tt)
    input_x.append(x0)
    input_y.append(y0)

can = GC_CANN()

# Simulate the network
t, activity_history, adaptation_history = can.simulate(duration=1000, GC_input=GC_input, dt=1)

# Choose cell indices (i, j) for the cell you want to plot
i, j = 5, 9  # example: cell at row 5, column 9

# Extract activity over time for this cell
cell_activity = activity_history[:, i, j]

# Plot
plt.figure(figsize=(8, 4))
plt.plot(t, cell_activity, label=f'Cell ({i},{j}) activity')
plt.xlabel('Time')
plt.ylabel('Activity')
plt.title('Single Cell Activity Over Time')
plt.legend()

# Save figure to 'figures' folder in the same directory as this script
os.makedirs("figures", exist_ok=True)
plt.savefig(os.path.join("figures", f"cell_{i}_{j}_activity.png"))

# Average activity across time for each cell
mean_activity = np.mean(activity_history, axis=0)  # shape: (n_cells, n_cells)

# Plot the mean activity in feature space
plt.figure(figsize=(6, 5))
plt.plot(input_x, input_y, 'ro', label='Input Position')  # Plot input position
plt.imshow(mean_activity, origin='lower', cmap='viridis', extent=[0, 2*np.pi, 0, 2*np.pi])
plt.colorbar(label='Mean Activity')
plt.xlabel('x (feature space)')
plt.ylabel('y (feature space)')
plt.title('Mean Cell Activity in Feature Space (Averaged Across Time)')

# Save figure to 'figures' folder in the same directory as this script
os.makedirs(os.path.join(os.path.dirname(__file__), "figures"), exist_ok=True)
plt.savefig(os.path.join(os.path.dirname(__file__), "figures", "mean_activity_feature_space.png"))

# plt.show()