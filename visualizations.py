import matplotlib.pyplot as plt
import math
import numpy as np

# class DronePos:
#     def __init__(self, x=0, y=0):
#         self.x = x
#         self.y = y
#         self.bx = 0
#         self.by = 0
def plot_all(grid, x_track, y_track, obs_x_track, obs_y_track, x_max, y_max, goal):
    # get only the last 20 steps
    limit = 20
    x_slice = x_track[-limit:]
    y_slice = y_track[-limit:]
    obs_x_slice = obs_x_track[-limit:]
    obs_y_slice = obs_y_track[-limit:]

    total_history = len(x_track)
    steps_to_plot = len(x_slice)
    start_step_num = total_history - steps_to_plot
    
    print(f"Plotting latest {steps_to_plot} steps (Total history: {total_history})")

    columns = 5
    rows = math.ceil(steps_to_plot / columns)
    
    height_per_row = 3
    fig_width = 15
    fig_height = max(height_per_row * rows, 3) # Ensure at least some height
    
    fig, axs = plt.subplots(nrows=rows, ncols=columns, figsize=(fig_width, fig_height))
    
    # Handle single row case where axs is not iterable in the same way
    if steps_to_plot == 1:
        axs = np.array([axs]) 
    
    # Flatten checks
    if hasattr(axs, 'flat'):
        ax_list = axs.flat
    else:
        ax_list = [axs] if steps_to_plot == 1 else axs

    for i, ax in enumerate(ax_list):
        if i >= steps_to_plot:
            ax.axis('off')
            continue
            
        ax.imshow(grid, cmap="Greys")
        
        # Calculate true step number for title
        actual_step = start_step_num + i + 1
        ax.set_title(f"Step {actual_step}", fontsize=10)
        
        ax.text(goal[0], goal[1], "G", ha="center", va="center", color="r", fontsize=12, fontweight='bold')
        ax.text(x_slice[i], y_slice[i], "X", ha="center", va="center", color="r", fontsize=12, fontweight='bold')
        ax.text(obs_x_slice[i], obs_y_slice[i], "O", ha="center", va="center", color="r", fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

def plot_map(grid, drone_plot, goal, step, hold_plot):
    # based on this example: https://matplotlib.org/stable/gallery/images_contours_and_fields/image_annotated_heatmap.html#sphx-glr-gallery-images-contours-and-fields-image-annotated-heatmap-py
    fig, ax = plt.subplots()
    im = ax.imshow(grid)

    ax.set_title(f"Step {step}")
    ax.text(goal[0], goal[1], "G", ha="center", va="center", color = "r") # Put a 'G' where the goal is
    ax.text(drone_plot.x, drone_plot.y, "X", ha="center", va="center", color = "r") # Plot the true position as a 'X'
    ax.text(drone_plot.bx, drone_plot.by,"O", ha="center", va="center", color = "r") # Plot the belief as a 'O'
    plt.show(block=hold_plot)

# y_max, x_max = 10, 10

# pdop_grid = np.ones((y_max, x_max)) 
# pdop_grid[5:, :] = 3.0 # The bottom half of the map has bad signal

# drone = DronePos(x=4, y=4)

# print(pdop_grid)
# plot_map(pdop_grid, drone)

def visualize_grid(grid, title="No title provided", grid_type="city"):
    if grid_type == "city":
        col_map = "Greys"
        # min_val = 0
        # max_val = 1
    else:
        col_map = "coolwarm"
        # min_val = np.min(grid)
        # max_val =
    plt.figure(figsize=(8, 8))
    plt.imshow(grid, cmap=col_map) # , vmin=0, vmax=1)
    plt.axis('off')  # Turn off the axes for a cleaner look
    plt.title(title)
    plt.show()

def print_grid(grid):
    for row in grid:
        print(' '.join(str(x) for x in row))

def plot_trace(grid, x_track, y_track, obs_x_track, obs_y_track, goal, building_collisions, boundary_collisions, 
               building_percentage, success, dist_to_pdop, min_pdop):
    steps = len(x_track)

    fig, ax = plt.subplots(figsize=(8,8))
    im = ax.imshow(grid, cmap="coolwarm")
    ax.text(goal[0], goal[1], "G", ha="center", va="center", color = "r") # Put a 'G' where the goal is

    for i in range(steps):
        ax.text(x_track[i], y_track[i],"X"+str(i+1), ha="center", va="top", color = "r") # Plot the true position as a 'X'
        ax.text(obs_x_track[i], obs_y_track[i],"O"+str(i+1), ha="center", va="bottom", color = "r") # Plot the belief as a 'O' 
    if success:
        status = "Succeeded after "
    else:
        status = "Failed after "
    title_text = status+f"{steps} steps with {building_collisions} building collisions, and {boundary_collisions} boundary collisions\n{building_percentage}% building coverage, {min_pdop} minimum PDOP, {dist_to_pdop} distance to PDOP mapping, "
    plt.title(title_text)
    plt.tight_layout()
    plt.show()
