import numpy as np
import random

SEED = 2025
np.random.seed(SEED)
random.seed(SEED)

GRID_SIZE = 100  # grid is GRID_SIZE x GRID_SIZE
NUM_AGENTS = 50  # number of agents
T_STEPS = 400  # simulation timesteps

ALPHA = 0.3  # influence learning rate for mu
BETA = 0.05  # contraction multiplier for sigma update (applied to neighbor variance)
EPSILON = 0.01  # minimum sigma
SUBSAMPLE_FOR_ANIM = 1  # keep every frame (1) or subsample (e.g., 2)


UPDATE_METHOD = "average"  # defines how neighbors are updated
## options are: average, interact, extreme, bayesian


## initial distributions
INIT_MU = 0.0  # initial mean for belief if scalar
INIT_SIGMA = 3.0  # initial standard deviation for belief if scalar
MU_PRIOR_STD = 1  # standard deviation for mu distribution
SIGMA_PRIOR_MIN = 0.3  # uniform min for sigma distribution
SIGMA_PRIOR_MAX = 1.5  # uniform max for sigma distribution
SAMPLE_FROM_PRIORS = False


# Parameter for clustered initialization
NUM_CLUSTERS = 1  # number of initial clusters (1 for uniform random)

# Parameters for movement bias
BIAS_MOVEMENT = True  # Boolean flag to enable/disable belief-based movement
BIAS_FACTOR = 0.05  # Weighting factor for bias (0.0=random, 1.0=purely biased)


## parameters for animation
FPS = 15
