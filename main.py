import discrete_filter_transition as df
import visualizations as vis
import maps
import MCTS as mcts
import numpy as np
import matplotlib.pyplot as plt
import random

# Grid size init
y_max = 20
x_max = 20

# Setup
goal = (10, 19) # (row # or y position, column # or x position)
drone = df.DronePos(x=0, y=0)

# These are used to store the history of the drone's movements to plot graphically
x_track = []
y_track = []
obs_x_track = []
obs_y_track = []

# These are used to track boundary and building collisions
building_coll = 0
boundary_coll = 0

# Create a dict of distances and associated pseudo-PDOP values. Key is distance, value is PDOP. Higher is worse.
dist_to_pdop = {1:1, 2:0.5, 3:0.25}
min_pdop = 0.1

belief_grid = np.zeros((y_max, x_max))
belief_grid[drone.y, drone.x] = 1.0

building_percentage = 7  # Percentage of the grid that should be buildings

#city_grid = maps.single_horizontal_gate(y_max, x_max)
city_grid = maps.generate_city_grid(x_max, y_max, building_percentage, (drone.y, drone.x), goal)
pdop_grid = maps.generate_gnss_uncertainty_grid(city_grid, dist_to_pdop, min_pdop)

print("Generated City Grid:")
vis.print_grid(city_grid)
vis.visualize_grid(city_grid,title="City Grid", grid_type="city")

print("Generated PDOP Grid:")
vis.print_grid(pdop_grid)
vis.visualize_grid(pdop_grid, title="PDOP Grid", grid_type="pdop")

print(f"Initial Belief at ({drone.x}, {drone.y}): {belief_grid[drone.y, drone.x]}")

# main loop
DOWN = [1, 0]
UP = [-1, 0]
LEFT = [0 , -1]
RIGHT = [0, 1]
index = [0, 1, 2, 3]
ACTION_SPACE = [DOWN, UP, RIGHT, LEFT]

planner = mcts.HistoryMCTS(pdop_grid, city_grid, ACTION_SPACE, goal_pos=goal, c=40.0, n_sims=300, start_pos=(drone.x, drone.y))
success = False
for i in range(150):
    print(f"\n=== STEP {i+1} ===")
    
    # 1. PLAN
    # Search builds upon the tree from the PREVIOUS step's history
    best_action_idx = planner.search(belief_grid)
    action = ACTION_SPACE[best_action_idx]
    
    print(f"Planner Choice: {action}")
    
    # ACT - Drone actually moves
    # Define Candidates
    candidates = [
        (0.8, (drone.x + action[0], drone.y + action[1])),       
        (0.1, (drone.x - action[0], drone.y - action[1])),       
        (0.1, (drone.x + 2*action[0], drone.y + 2*action[1]))    
    ]
    
    rows, cols = y_max, x_max
    r_val = np.random.rand()
    cumulative = 0.0
    
    # Default: Stay still (if we hit a wall)
    next_x, next_y = drone.x, drone.y 
    
    for prob, (nx, ny) in candidates:
        cumulative += prob
        if r_val <= cumulative:

            is_overshoot = (nx == drone.x + 2*action[0]) and (ny == drone.y + 2*action[1])
            path_blocked = False
            
            if is_overshoot:
                mid_x = drone.x + action[0]
                mid_y = drone.y + action[1]
                
                if not (0 <= mid_x < cols and 0 <= mid_y < rows):
                    path_blocked = True 
                    print("Bumped into grid boundary (mid-air)!")
                    boundary_coll += 1
                elif city_grid[int(mid_y), int(mid_x)] != 0:
                    path_blocked = True
                    print("Crashed into building (mid-air)!")
                    building_coll +=1

            if path_blocked:
                # We already crashed mid-air, so we stop here.
                # Drone stays at current x,y
                pass

            elif not (0 <= nx < cols and 0 <= ny < rows):
                print("Bumped into grid boundary!")
                
            elif city_grid[int(ny), int(nx)] != 0:
                print("Crashed into building!")
                
            else:
                next_x, next_y = int(nx), int(ny)

            break 
            
    drone.x, drone.y = next_x, next_y
    
    # 3. OBSERVE (Real World)
    obs_x, obs_y = df.get_noisy_observation(drone, pdop_grid)
    real_obs = (obs_x, obs_y)
    
    print(f"True: ({drone.x}, {drone.y}) | Obs: {real_obs}")
    
    # Append values to track lists for post-run plot
    x_track.append(drone.x)
    y_track.append(drone.y)
    obs_x_track.append(obs_x)
    obs_y_track.append(obs_y)

    if (drone.x, drone.y) == goal:
        print("GOAL REACHED")
        success = True
        break

    # 4. UPDATE FILTER (Belief State)
    belief_grid = df.discrete_filter_update(belief_grid, pdop_grid, action, real_obs, city_grid)
    
    # 5. UPDATE PLANNER (Tree State)
    # The planner moves its root to the node matching the real action & observation.
    # If this specific (a, o) branch was visited during simulations, those Q-values are preserved.
    planner.update_root(best_action_idx, real_obs)

print("# of building collisions: ", building_coll, "# of boundary collisions :", boundary_coll)

#vis.plot_all(city_grid, x_track, y_track, obs_x_track, obs_y_track, x_max, y_max, goal)

vis.plot_trace(pdop_grid, x_track, y_track, obs_x_track, obs_y_track, goal, building_coll, boundary_coll, building_percentage, success, dist_to_pdop, min_pdop)