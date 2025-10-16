from src.parameters import (
    ALPHA,
    INIT_MU,
    INIT_SIGMA,
    GRID_SIZE,
    NUM_AGENTS,
    T_STEPS,
    BETA,
    EPSILON,
    SUBSAMPLE_FOR_ANIM,
    NUM_CLUSTERS,
    BIAS_FACTOR,
    BIAS_MOVEMENT,
    SIGMA_PRIOR_MAX,
    SIGMA_PRIOR_MIN,
    MU_PRIOR_STD,
    SAMPLE_FROM_PRIORS,
)
from src.believer import Believer

from src.movement import von_neumann_move, biased_move
import numpy as np
import random
from scipy.stats import norm, uniform
from concurrent.futures import ThreadPoolExecutor


def moore_neighbors(pos, gridsize):
    """Return coordinate list of Moore neighbors (8 neighbors) with wrap=False (bounds check)."""
    x, y = pos
    neigh = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < gridsize and 0 <= ny < gridsize:
                neigh.append((nx, ny))
    return neigh


def create_grid(gridsize, num_agents, num_clusters):
    """
    Initializes the grid with spots for agents
    """
    grid = -1 * np.ones(
        (gridsize, gridsize), dtype=int
    )  # -1 means empty, otherwise agent id

    if num_clusters <= 1:
        # Uniform random placement
        cells = [(i, j) for i in range(gridsize) for j in range(gridsize)]
        chosen_cells = random.sample(cells, num_agents)
    else:
        # Clustered placement
        # 1. Choose cluster centers
        centers = [
            (random.randint(0, gridsize - 1), random.randint(0, gridsize - 1))
            for _ in range(num_clusters)
        ]

        # 2. Assign agents to clusters (approx. equally)
        cluster_assignments = []
        for i in range(num_agents):
            cluster_assignments.append(centers[i % num_clusters])

        # 3. Generate positions around centers (using a Gaussian/normal-like spread)
        chosen_cells = set()
        max_attempts = gridsize * gridsize  # Failsafe
        attempts = 0

        # Determine the spread radius based on grid size and number of agents/clusters
        scale = gridsize / 10

        while len(chosen_cells) < num_agents and attempts < max_attempts:
            # Pick a cluster center to sample from
            center_x, center_y = random.choice(cluster_assignments)

            # Draw a new position using normal distribution centered at the cluster
            # Round and clamp to grid bounds
            px = int(
                np.clip(
                    np.round(norm.rvs(loc=center_x, scale=scale)),
                    0,
                    gridsize - 1,
                )
            )
            py = int(
                np.clip(
                    np.round(norm.rvs(loc=center_y, scale=scale)),
                    0,
                    gridsize - 1,
                )
            )

            new_pos = (px, py)

            # Ensure the position is unique
            if new_pos not in chosen_cells:
                chosen_cells.add(new_pos)

            attempts += 1

        # If we failed to find enough unique positions, fill the remaining slots with uniform random
        if len(chosen_cells) < num_agents:
            all_cells = [
                (i, j) for i in range(gridsize) for j in range(gridsize)
            ]
            remaining_cells = [c for c in all_cells if c not in chosen_cells]
            chosen_cells.update(
                random.sample(remaining_cells, num_agents - len(chosen_cells))
            )

        chosen_cells = list(chosen_cells)
    return grid, chosen_cells


def initialize_agents(
    gridsize,
    num_agents,
    init_mu=INIT_MU,
    init_sigma=INIT_SIGMA,
    num_clusters=1,
    update_method="average",
    mu_prior_mean=INIT_MU,
    mu_prior_std=MU_PRIOR_STD,
    sigma_prior_min=SIGMA_PRIOR_MIN,
    sigma_prior_max=SIGMA_PRIOR_MAX,
    sample_from_priors=SAMPLE_FROM_PRIORS,
):
    """
    Converts the slots for agents into actual agents.
    If sample_from_priors is True, mu and sigma are drawn from priors.
    """
    grid, chosen_cells = create_grid(gridsize, num_agents, num_clusters)
    agents = []

    for i, pos in enumerate(chosen_cells):
        if sample_from_priors:
            mu_i = norm.rvs(loc=mu_prior_mean, scale=mu_prior_std)
            sigma_i = uniform.rvs(
                loc=sigma_prior_min, scale=sigma_prior_max - sigma_prior_min
            )
        else:
            mu_i = init_mu
            sigma_i = init_sigma

        agents.append(
            Believer(
                i,
                pos,
                mu=mu_i,
                sigma=sigma_i,
                update_method=update_method,
                alpha=ALPHA,
                beta=BETA,
                eps=EPSILON,
                sigma_max=10,
            )
        )
        grid[pos] = i

    return grid, agents


# --------------------
# Core simulation loop
# --------------------


def run_simulation(
    gridsize=GRID_SIZE,
    num_agents=NUM_AGENTS,
    steps=T_STEPS,
    subsample=SUBSAMPLE_FOR_ANIM,
    num_clusters=NUM_CLUSTERS,
    bias_movement=BIAS_MOVEMENT,
    bias_factor=BIAS_FACTOR,
    sample_from_priors=SAMPLE_FROM_PRIORS,
    update_method="average",
):
    grid, agents = initialize_agents(
        gridsize,
        num_agents,
        num_clusters=num_clusters,
        update_method=update_method,
        sample_from_priors=sample_from_priors,
    )

    # storage: mu_history[t, i], sigma_history[t, i]
    mu_history = np.zeros((steps // subsample + 1, num_agents), dtype=float)
    sigma_history = np.zeros_like(mu_history)
    pos_history = []  # store positional grids per frame (for spatial animation)

    # Record initial state (t=0) at frame_idx=0
    mu_history[0, :] = [ag.mu for ag in agents]
    sigma_history[0, :] = [ag.sigma for ag in agents]
    spatial = np.full((gridsize, gridsize), np.nan, dtype=float)
    for ag in agents:
        x, y = ag.position
        spatial[x, y] = ag.mu
    pos_history.append(spatial)

    frame_idx = 1

    for t in range(steps):
        # 1) movement phase: attempt to move each agent once in random order
        order = list(range(len(agents)))
        random.shuffle(order)
        for idx in order:
            ag = agents[idx]
            # clear current grid cell to allow moves into it during this step
            grid[ag.position] = -1

            if bias_movement:
                # Use the new biased movement function, passing all agents
                newpos = biased_move(ag, agents, grid, bias_factor)
            else:
                # Use the original random movement function
                newpos = von_neumann_move(ag.position, grid)
            # -----------------------------

            # move if changed
            ag.position = newpos
            grid[ag.position] = ag.id

        # 2) sampling phase: each agent draws once from its current distribution
        samples = [ag.draw_belief() for ag in agents]

        # 3) update phase: for each agent collect neighbor samples and update mu, sigma
        def update_agent(ag):
            neigh_coords = moore_neighbors(ag.position, gridsize)
            neigh_ids = [grid[c] for c in neigh_coords if grid[c] != -1]
            neighbor_samples = [samples[nid] for nid in neigh_ids]
            ag.update_from_neighbors(neighbor_samples)
            ag.record()
            return ag

        with ThreadPoolExecutor() as executor:
            agents = list(executor.map(update_agent, agents))

        # store for visualization if subsampled
        if t % subsample == 0:
            mu_history[frame_idx, :] = [ag.mu for ag in agents]
            sigma_history[frame_idx, :] = [ag.sigma for ag in agents]
            # store spatial mu grid for frame
            spatial = np.full((gridsize, gridsize), np.nan, dtype=float)
            for ag in agents:
                x, y = ag.position
                spatial[x, y] = ag.mu
            pos_history.append(spatial)
            frame_idx += 1

    return agents, mu_history, sigma_history, pos_history
