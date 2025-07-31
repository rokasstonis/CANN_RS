from ratinabox.Environment import Environment
from ratinabox.Agent import Agent
import numpy as np
import brainpy.math as bm
import matplotlib.pyplot as plt
Env = Environment(params={
    'scale':6,
    "dimensionality": "2D",
})

x1 = -np.pi
x2 = np.pi
x_bound = np.array([x1, x2, x2, x1, x1])
y_bound = np.array([x1, x1, x2, x2, x1])


v0 = bm.pi/1000 #baseline speed
offset_len = 1/7  * (1/v0) #v0/2
Animal_speed = 1.*v0 #vary this to change the speed of the animal

def generate_trajectory(Animal_speed, dur, ifplot):
    dt = 0.001 #s
    speed_mean = Animal_speed*1e3 #m/s
    rotation_velocity_std = 120 * np.pi/180 #radians
    speed_std = Animal_speed * 0.1 #in m/ms

    Ag = Agent(Env, params = {
        "dt": dt,
        "speed_mean":speed_mean,
        "speed_std": speed_std,
        "rotational_velocity_std": rotation_velocity_std, #set to 120 or 360 will change the tutoriocity of the trajectory
        })

    while Ag.t < dur:
        Ag.update()
        
    Position = Ag.history['pos']
    HeadDirection = Ag.history['head_direction']
    Velocity = Ag.history['vel']

    Position = np.array(Position)
    Velocity = np.array(Velocity)
    Moving_speed = np.linalg.norm(Velocity, axis=1)
    HeadDirection = np.array(HeadDirection)
    
    # **RESCALE POSITION TO [-π, +π] RANGE**
    # Get the environment bounds (RatInABox default is [0, scale] for each axis)
    env_min = 0.0  # RatInABox environment minimum
    env_max = Env.scale  # RatInABox environment maximum (6.0 in your case)
    
    # Rescale from [env_min, env_max] to [-π, +π]
    Position_rescaled = (Position - env_min) / (env_max - env_min)  # Normalize to [0, 1]
    Position_rescaled = Position_rescaled * (2 * np.pi) - np.pi     # Scale to [-π, +π]
    
    # Use rescaled position
    Position = Position_rescaled
    
    # Convert HeadDirection to complex numbers
    complex_numbers = HeadDirection[:, 0] + 1j * HeadDirection[:, 1]
    HD_angle = np.angle(complex_numbers)

    if ifplot == True:
        #plot Position (using the rescaled coordinates)
        fig, ax = plt.subplots(1,3,figsize=(9,3))
        ax[0].plot(x_bound, y_bound, 'k')  # This will now show the [-π, +π] boundary
        ax[0].plot(Position[:,0], Position[:,1])
        ax[0].axis('equal')   
        ax[0].set_title('Animal location')
        ax[0].set_xlim(-np.pi, np.pi)
        ax[0].set_ylabel('Y position')
        ax[0].set_xlabel('X position')
        ax[1].plot(Moving_speed)
        ax[1].set_title('Moving speed')
        ax[2].plot(HD_angle)
        ax[2].set_title('Head-direction angle')
        plt.tight_layout()

    return Position, Moving_speed, HD_angle
