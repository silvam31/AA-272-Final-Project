import numpy as np
from scipy.stats import norm

class DronePos:
    def __init__(self, x=0, y=0):
        self.x = x
        self.y = y
        self.bx = 0
        self.by = 0

def get_noisy_observation(drone, pdop_grid):
    is_valid = False
    while not is_valid:
        # get from PDOP grid at true location
        sigma = pdop_grid[drone.y, drone.x]
        
        # add noise
        obs_x = drone.x + round(np.random.normal(0, sigma))
        obs_y = drone.y + round(np.random.normal(0, sigma))

        # check if within grid bounds
        if 0 <= obs_x < pdop_grid.shape[1] and 0 <= obs_y < pdop_grid.shape[0]:
            drone.bx = int(obs_x)
            drone.by = int(obs_y)
            is_valid = True

    return drone.bx, drone.by

def transition_model(state, action, grid_shape, city_grid):
    x, y = state
    dx, dy = action
    rows, cols = grid_shape
    
    # The standard transition probabilities
    candidates = [
        (0.8, (x + dx, y + dy)),       
        (0.1, (x - dx, y - dy)),       
        (0.1, (x + 2*dx, y + 2*dy))    
    ]
    
    valid_transitions = []
    
    for prob, (nx, ny) in candidates:
        # Check if the transition lands in a valid, empty space
        if (0 <= nx < cols and 0 <= ny < rows and 
            city_grid[ny, nx] == 0):
            
            # Scenario A: The move is valid
            valid_transitions.append((prob, (nx, ny)))
            
        else:
            # Scenario B: The move hits a wall or goes out of bounds.
            valid_transitions.append((prob, (x, y)))
            
    return valid_transitions

def observation_model(state, observation, pdop_grid):
    # O(o | s')

    x, y = state
    obs_x, obs_y = observation
    
    # calculate gaussian from pdop
    sigma = pdop_grid[y, x]
    
    lik_x = norm.pdf(obs_x, loc=x, scale=sigma)
    lik_y = norm.pdf(obs_y, loc=y, scale=sigma)
    
    return lik_x * lik_y #joint probability assuming independence

def discrete_filter_update(belief, pdop_grid, action, observation, city_grid):
    rows, cols = belief.shape
    
    # predict
    predicted_belief = np.zeros_like(belief)
    
    for y in range(rows):
        for x in range(cols):
            if belief[y, x] > 0:
                next_states = transition_model((x, y), action, (rows, cols), city_grid)
                
                for prob_t, (nx, ny) in next_states:
                    predicted_belief[ny, nx] += prob_t * belief[y, x]

    # update
    new_belief = np.zeros_like(predicted_belief)
    
    for y in range(rows):
        for x in range(cols):
            prob_o = observation_model((x, y), observation, pdop_grid)
            new_belief[y, x] = prob_o * predicted_belief[y, x]

    # normalize
    total = np.sum(new_belief)
    if total > 0:
        return new_belief / total
    else:
        return np.full_like(new_belief, 1.0 / (rows * cols))

# # init
# y_max = 10
# x_max = 10
# drone = DronePos(x=4, y=4)

# # 1.0 = good, 3.0 = bad
# pdop_grid = np.ones((y_max, x_max)) 
# pdop_grid[5:, :] = 3.0 # The top half of the map has bad signal

# belief_grid = np.zeros((y_max, x_max))
# belief_grid[drone.y, drone.x] = 1.0

# print(f"Initial Belief at ({drone.x}, {drone.y}): {belief_grid[drone.y, drone.x]}")

# # main loop
# DOWN = [1, 0]
# UP = [-1, 0]
# LEFT = [0 , -1]
# RIGHT = [0, 1]
# index = [0, 1, 2, 3]
# ACTION_SPACE = [UP, DOWN, LEFT, RIGHT]

# for i in range(y_max - 1):
#     print(f"\n--- STEP {i+1} ---")

#     action_index = np.random.choice(index)
#     action = ACTION_SPACE[action_index]

#     print(f"action:{action}")
    
#     # move drone
#     drone.x += action[0]
#     drone.y += action[1]
    
#     # noise depends on where the drone actually is
#     obs_x, obs_y = get_noisy_observation(drone, pdop_grid)
    
#     print(f"True Pos: ({drone.x}, {drone.y}) | GPS Obs: ({obs_x}, {obs_y})")
    
#     # update filter
#     belief_grid = discrete_filter_update(belief_grid, pdop_grid, action, (obs_x, obs_y))
    
#     best_guess_idx = np.unravel_index(np.argmax(belief_grid), belief_grid.shape)
#     best_guess_prob = belief_grid[best_guess_idx]
    
#     print(f"Filter Guess: {best_guess_idx[::-1]} with prob {best_guess_prob:.4f}")
#     print(np.round(belief_grid, 2))