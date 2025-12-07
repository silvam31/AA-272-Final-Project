import numpy as np
import math
import random

class HistoryMCTS:
    def __init__(self, pdop_grid, city_grid, action_space, goal_pos, start_pos, gamma=0.95, c=20.0, n_sims=500, max_depth=10):
        self.pdop_grid = pdop_grid
        self.city_grid = city_grid
        self.rows, self.cols = pdop_grid.shape
        self.action_space = action_space
        self.goal_pos = goal_pos
        
        # Hyperparameters
        self.gamma = gamma          # Discount factor
        self.c = c                  # Exploration constant
        self.n_sims = n_sims        # Simulations per step
        self.max_depth = max_depth
        
        # Tree Storage
        # Keys are (history_tuple, action_index)
        self.Q = {}  # Action Value
        self.N = {}  # Visit Count
        
        # The current history path (Root of the current search)
        self.root_history = ()

        # initial distance
        gx, gy = goal_pos
        sx, sy = start_pos
        self.max_dist = abs(sx - gx) + abs(sy - gy)

    def update_root(self, action_idx, observation):
        """
        Prunes the tree by moving the root to the child node 
        corresponding to the action taken and observation received.
        """
        # Append the specific (action, obs) pair to the history
        # Observation must be a hashable tuple, e.g., (3, 5)
        self.root_history = self.root_history + ((action_idx, observation),)

        # Note: In a long-running system, you would delete keys from self.Q and self.N 
        # that do not start with self.root_history to save memory.

    def search(self, belief_grid):
        """
        Runs simulations starting from the current root_history.
        Samples start states 's' from the provided belief_grid.
        """
        # Pre-calculate sampling probability to speed up loop
        flat_indices = np.arange(belief_grid.size)
        flat_probs = belief_grid.flatten()
        # Normalize to ensure sum is 1.0
        flat_probs /= flat_probs.sum()
        
        for _ in range(self.n_sims):
            # 1. Sample state 's' from belief b
            start_node_flat = np.random.choice(flat_indices, p=flat_probs)
            sy, sx = np.unravel_index(start_node_flat, belief_grid.shape) # coordinates of the sampled state
            
            # 2. Simulate from current root history
            self.simulate((sx, sy), self.root_history, self.max_depth) # Is it itentional that nothing is done with the return cumulative reward here?

        # 3. Select best action at the current root
        best_val = -float('inf')
        best_action_idx = -1
        
        # We look up Q values for the current history
        for a_idx in range(len(self.action_space)):
            # Default to -inf if node not visited to prevent selecting it
            q_val = self.Q.get((self.root_history, a_idx), -float('inf'))
            
            if q_val > best_val:
                best_val = q_val
                best_action_idx = a_idx
                
        if best_action_idx == -1:
            print("ERROR: no valid simultions")
            
        return best_action_idx

    def simulate(self, state, history, depth):
        # Terminate
        if depth <= 0:
            return 0
        if state == self.goal_pos:
            return 100.0
        
        # Expand: If this history node is new (check first action)
        if (history, 0) not in self.N:
            for a_idx in range(len(self.action_space)):
                self.N[(history, a_idx)] = 0
                self.Q[(history, a_idx)] = 0.0
            return self.rollout(state, depth) 

        # Exploration: UCB1
        best_score = -float('inf')
        best_a_idx = -1
        total_visits = sum(self.N[(history, a)] for a in range(len(self.action_space)))
        
        for a_idx in range(len(self.action_space)):
            q = self.Q[(history, a_idx)]
            n = self.N[(history, a_idx)]
            
            if n == 0:
                score = float('inf')
            else:
                score = q + self.c * math.sqrt(math.log(total_visits) / n)
            
            if score > best_score:
                best_score = score
                best_a_idx = a_idx

        # Generate: Step Model
        next_state, obs, reward = self.step_generative_model(state, best_a_idx)
        
        # Create new history key (branch)
        next_history = history + ((best_a_idx, obs),)
        
        # Backpropagate
        q_future = reward + self.gamma * self.simulate(next_state, next_history, depth - 1)
        
        self.N[(history, best_a_idx)] += 1
        self.Q[(history, best_a_idx)] += (q_future - self.Q[(history, best_a_idx)]) / self.N[(history, best_a_idx)]
        
        return q_future

    def step_generative_model(self, state, action_idx):
        x, y = state
        dx, dy = self.action_space[action_idx]
        gx, gy = self.goal_pos
        
        # 1. Calculate distance BEFORE move
        dist_before = abs(x - gx) + abs(y - gy)
        
        candidates = [
            (0.6, (x + dx, y + dy)),       
            (0.2, (x - dx, y - dy)),       
            (0.2, (x + 2*dx, y + 2*dy))    
        ]
        
        r_val = np.random.rand()
        cumulative = 0.0
        
        next_state = (x, y) # Default: Stay put
        hit_wall = False
        hit_building = False
        
        for prob, (nx, ny) in candidates:
            cumulative += prob
            if r_val <= cumulative:
                
                # 1. Basic Check
                is_in_bounds = (0 <= nx < self.cols and 0 <= ny < self.rows)
                
                # 2. Path Check (Overshoot)
                is_overshoot = (nx == x + 2*dx) and (ny == y + 2*dy)
                mid_blocked = False
                mid_building = False
                
                if is_overshoot:
                    mid_x, mid_y = x + dx, y + dy
                    # Check if midpoint is valid and empty
                    if not (0 <= mid_x < self.cols and 0 <= mid_y < self.rows):
                        mid_blocked = True
                    elif self.city_grid[int(mid_y), int(mid_x)] != 0:
                         mid_building = True

                # 3. Final Decision
                if is_in_bounds and not mid_blocked:
                    if (self.city_grid[int(ny), int(nx)] == 0) and not mid_building:
                        next_state = (int(nx), int(ny))
                    else:
                        hit_building = True
                else:
                    hit_wall = True
                break

                
        
        # 2. Calculate distance AFTER move
        ns_x, ns_y = next_state
        dist_after = abs(ns_x - gx) + abs(ns_y - gy)
        
        # Rewards
        reward = 0.0
        
        # "Zone Multiplier"
        step_value = 2.0 # Base value
        
        if dist_before < (self.max_dist * 0.25): 
            # We are 75% of the way there (very close)
            step_value = 10.0 
        elif dist_before < (self.max_dist * 0.50): 
            # We are 50% of the way there
            step_value = 5.0 
        elif dist_before < (self.max_dist * 0.75):
            # We are 25% of the way there
            step_value = 3.0
            
        if hit_wall:
            reward -= 5.0

        if hit_building:
            reward -= 15.0
            
        if dist_after < dist_before:
            reward += step_value  # GOOD: Reward scales with progress
        elif dist_after > dist_before:
            reward -= 2.0         # BAD: Going away from Goal
        else:
            reward -= 1.0         # NEUTRAL: Wasting time

        # --- Observation (Simulated) ---
        sigma = self.pdop_grid[ns_y, ns_x]
        obs_x = ns_x + round(np.random.normal(0, sigma))
        obs_y = ns_y + round(np.random.normal(0, sigma))
        
        obs_x = max(0, min(obs_x, self.cols - 1))
        obs_y = max(0, min(obs_y, self.rows - 1))
        
        return next_state, (int(obs_x), int(obs_y)), reward

    def rollout(self, state, depth):
        current_state = state
        cumulative_reward = 0.0
        discount = 0.95
        
        for _ in range(depth):
            if current_state == self.goal_pos:
                cumulative_reward += discount * 100.0
                break
            
            # --- SMART ACTION SELECTION ---
            # 80% chance to pick the move that reduces distance to goal and is safe
            # 20% chance to pick random (to escape corners/loops)
            if np.random.rand() < 0.8:
                best_a = -1
                min_dist = float('inf')
                cx, cy = current_state
                gx, gy = self.goal_pos
                
                safe_action_space = []
                # The drone should never knowingly crash
                for i, (dx, dy) in enumerate(self.action_space):
                    # Predict next pos (deterministic for heuristic)
                    nx, ny = cx + dx, cy + dy

                    if (0 <= nx < self.cols and 0 <= ny < self.rows): # Check if the action keeps us on the map
                        if self.city_grid[int(ny),int(nx)] < 1: # Check if the action would hit a building
                            safe_action_space.append(self.action_space[i]) # Add only safe actions to the lists

                if len(safe_action_space) == 0:
                    print("No safe actions found!")

                # Try all safe actions and see which gets us closer
                for i, (dx, dy) in enumerate(safe_action_space):
                    # Predict next pos (deterministic for heuristic)
                    nx, ny = cx + dx, cy + dy
                    dist = abs(gx - nx) + abs(gy - ny)
                    
                    if dist < min_dist:
                        min_dist = dist
                        best_a = i
                
                a_idx = best_a
            else:
                # Random exploration
                a_idx = np.random.randint(len(self.action_space))
            # -----------------------------

            next_s, _, r = self.step_generative_model(current_state, a_idx)
            
            cumulative_reward += discount * r
            current_state = next_s
            discount *= self.gamma
            
        return cumulative_reward