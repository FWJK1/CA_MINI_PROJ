from src.parameters import (
    GRID_SIZE,
    NUM_AGENTS,
    T_STEPS,
    SUBSAMPLE_FOR_ANIM,
    NUM_CLUSTERS,
    BIAS_FACTOR,
    BIAS_MOVEMENT,
    UPDATE_METHOD,
    FPS,
)

from src.simulation import run_simulation
from src.animation import animate_spatial_mu


## function call
if __name__ == "__main__":
    print("running main")
    agents, mu_hist, sigma_hist, pos_hist = run_simulation(
        gridsize=GRID_SIZE,
        num_agents=NUM_AGENTS,
        steps=T_STEPS,
        subsample=SUBSAMPLE_FOR_ANIM,
        num_clusters=NUM_CLUSTERS,
        bias_movement=BIAS_MOVEMENT,
        bias_factor=BIAS_FACTOR,
        update_method=UPDATE_METHOD,
    )
    anim = animate_spatial_mu(
        pos_hist,
        init_params={"num_agents": NUM_AGENTS, "update_method": UPDATE_METHOD},
    )
    anim.save("data/animation.mp4", writer="ffmpeg", fps=FPS)
