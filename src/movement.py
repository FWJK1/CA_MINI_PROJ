import random


def von_neumann_move(pos, grid, stepsize=1):
    """Attempt one von Neumann move. Return new position (or same if blocked)."""
    x, y = pos
    # choose axis 0(x) or 1(y)
    axis = random.choice([0, 1])
    step = random.choice([-stepsize, stepsize])
    nx, ny = x, y
    if axis == 0:
        nx = x + step
    else:
        ny = y + step
    # bounds check (reflect: stay if out of bounds)
    if not (0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]):
        return (x, y)
    # blocked by occupant
    if grid[nx, ny] != -1:
        return (x, y)
    return (nx, ny)


def get_possible_von_neumann_moves(pos, grid):
    """
    Return a list of possible von Neumann moves (N, S, E, W),
    including the current position (stay put).
    Only returns moves to empty (unoccupied) cells.
    """
    x, y = pos
    gridsize = grid.shape[0]

    # Possible directions: (dx, dy)
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    possible_moves = [(x, y)]  # Always can stay put

    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        # bounds check
        if 0 <= nx < gridsize and 0 <= ny < gridsize:
            # check if blocked by another agent
            if grid[nx, ny] == -1:
                possible_moves.append((nx, ny))

    return possible_moves


def biased_move(current_agent, all_agents, grid, bias_factor=0.5):
    """
    Chooses a new position based on a balance of random movement and a bias
    toward the closest agent with a similar mu.

    The target agent is chosen based on minimizing:
    A_i = distance_to_i * (1 + |mu_self - mu_i|)
    """

    possible_positions = get_possible_von_neumann_moves(
        current_agent.position, grid
    )

    if len(possible_positions) == 1:  # Only staying put is possible
        return current_agent.position

    # --- 1. Find the 'Most Attractive' Target Agent ---

    min_attractiveness = float("inf")
    target_pos = None

    # Agents other than the current one
    other_agents = [ag for ag in all_agents if ag.id != current_agent.id]

    if not other_agents:
        # Fall back to random move if no other agents exist
        return random.choice(possible_positions)

    for neighbor_agent in other_agents:
        nx, ny = neighbor_agent.position
        cx, cy = current_agent.position

        # Manhattan distance
        dist = abs(nx - cx) + abs(ny - cy)
        dist = max(dist, 1)  # Avoid min distance of 0

        # |mu_difference| is the 'belief distance'
        mu_diff = abs(current_agent.mu - neighbor_agent.mu)

        # Combined metric: lower is better (lower distance AND lower mu_diff)
        attractiveness_metric = dist * (1 + mu_diff)

        if attractiveness_metric < min_attractiveness:
            min_attractiveness = attractiveness_metric
            target_pos = neighbor_agent.position

    # --- 2. Score the Possible Moves ---

    best_move_score = -float("inf")
    best_move = current_agent.position

    for pos in possible_positions:
        px, py = pos
        tx, ty = target_pos

        # Manhattan distance from the *possible new position* to the target
        dist_to_target = abs(px - tx) + abs(py - ty)

        # Attractiveness score: maximizing this means minimizing distance
        attractiveness_score = -dist_to_target

        # Random component for noise and tie-breaking
        random_score = random.uniform(0, 1)

        # Weighted score
        score = (
            1 - bias_factor
        ) * random_score + bias_factor * attractiveness_score

        if score > best_move_score:
            best_move_score = score
            best_move = pos

    return best_move
