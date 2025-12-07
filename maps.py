import numpy as np
import math
import random
from collections import deque

def bfs(grid, start, end):
    rows, cols = grid.shape
    visited = set()
    queue = deque([start])
    
    while queue:
        current = queue.popleft()
        
        if current == end:
            return True
        
        if current in visited:
            continue
        visited.add(current)
        
        for direction in [(0, 1), (1, 0), (0, -1), (-1, 0)]:  # right, down, left, up
            neighbor = (current[0] + direction[0], current[1] + direction[1])
            if 0 <= neighbor[0] < rows and 0 <= neighbor[1] < cols and grid[neighbor] == 0:
                queue.append(neighbor)
                
    return False

def perfect_pdop(y_max, x_max):
    return(np.zeros((y_max, x_max)))

def single_horizontal_gate(y, x):
    
    #Create an open "gate" at a specified position
    gate_width = 8
    gate_start = 3

    city = np.zeros((y, x))
    mid = math.floor(y/2)
    city[mid,:] = np.ones((1, x))
    city[mid,gate_start:gate_start+gate_width] = np.zeros((1, gate_width))

    return city

# Makes a simple pseudo-PDOP map
def generate_gnss_uncertainty_grid(city_grid, dist_to_pdop, min_pdop = 0.1):
    rows, cols = city_grid.shape
    uncertainty_grid = np.full((rows, cols), min_pdop)  # Initialize with max uncertainty
    
    for row in range(rows):
        for col in range(cols):
            if city_grid[row, col] > 0:  # If it's a building
                continue
            # Calculate the minimum distance to any building
            min_distance = np.inf
            for r in range(rows):
                for c in range(cols):
                    if city_grid[r, c] > 0:
                        distance = abs(row - r) + abs(col - c)  # Manhattan distance
                        if distance < min_distance:
                            min_distance = distance
            
            # Normalize uncertainty based on distance (higher distance -> lower uncertainty)
            if min_distance in dist_to_pdop:
                uncertainty_grid[row, col] = dist_to_pdop[min_distance]
    
    return uncertainty_grid

# def generate_city_grid(rows, cols, building_percentage):
#     # Calculate the number of building tiles based on the percentage
#     num_buildings = int((building_percentage / 100) * (rows * cols))
    
#     # Create a grid with all free tiles (0)
#     grid = np.zeros((rows, cols), dtype=int)
    
#     # Randomly select positions to place building tiles (1)
#     building_positions = random.sample(range(rows * cols), num_buildings)
    
#     for pos in building_positions:
#         row = pos // cols
#         col = pos % cols
#         grid[row][col] = 1 # Set this position to a building tile

#     return grid

# Updated version of generate_city_grid that iterates until a map is generated with at least one free path from the start to the end

def generate_city_grid(rows, cols, building_percentage, start, end):
    while True:
        # Calculate the number of building tiles based on the percentage
        num_buildings = int((building_percentage / 100) * (rows * cols))
        
        # Create a grid with all free tiles (0)
        grid = np.zeros((rows, cols), dtype=int)
        
        # Randomly select positions to place building tiles (1)
        building_positions = random.sample(range(rows * cols), num_buildings)
        
        for pos in building_positions:
            row = pos // cols
            col = pos % cols
            grid[row][col] = 1 # Set this position to a building tile

        # Check for a free path between start and end points
        if bfs(grid, start, end):
            break  # Exit loop if a path was found
    # Address the edge case where the start or end tiles are themselves buildings (not checked for in BFS)
    grid[start]=0
    grid[end]=0

    return grid