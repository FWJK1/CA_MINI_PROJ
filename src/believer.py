from scipy.stats import norm
import numpy as np
from src.parameters import ALPHA, BETA, EPSILON

from collections import namedtuple

BeliefSample = namedtuple("BeliefSample", ["belief", "confidence"])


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


class Believer:
    __slots__ = (
        "id",
        "position",
        "mu",
        "sigma",
        "alpha",
        "beta",
        "eps",
        "sigma_max",
        "history_pos",
        "history_mu",
        "history_sigma",
        "update_method",
    )

    def __init__(
        self,
        id_,
        position,
        mu=0.0,
        sigma=1.0,
        update_method="average",
        alpha=ALPHA,
        beta=BETA,
        eps=EPSILON,
        sigma_max=10,
    ):
        self.id = id_
        self.position = position
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
        self.sigma_max = sigma_max
        update_methods = {
            "average": self._update_average,
            "interact": self._update_interact,
            "bayesian": self._update_bayesian,
            "extreme": self._update_extreme_interact,
        }
        if update_method not in update_methods:
            raise ValueError(f"Unknown update_method: {update_method}")
        self.update_method = update_methods[update_method]

        # The agent's internal history starts here with the initial values (t=0)
        self.history_pos = [position]
        self.history_mu = [self.mu]
        self.history_sigma = [self.sigma]

    def draw_belief(self):
        sigma = max(self.sigma, EPSILON)
        if sigma > self.sigma_max:
            sigma = self.sigma_max
        return BeliefSample(
            belief=float(norm.rvs(loc=self.mu, scale=sigma)),
            confidence=sigma**2,
        )

    def record(self):
        self.history_pos.append(self.position)
        self.history_mu.append(self.mu)
        self.history_sigma.append(self.sigma)

    def update_from_neighbors(
        self,
        neighbor_samples,
    ):
        if neighbor_samples:
            self.update_method(neighbor_samples)

    def _update_average(
        self,
        neighbor_samples,
    ):
        """
        neighbor_samples: list of sampled beliefs from neighbors (may be empty).
        Update mu toward neighbor mean.
        Update sigma by moving it toward neighbor std.
        """
        neighbor_samples = [nb.belief for nb in neighbor_samples]
        nb = np.array(neighbor_samples, dtype=float)
        mean_nb = nb.mean()
        # neighbor standard deviation (population)
        std_nb = float(np.sqrt(nb.var(ddof=0)))

        # update mu toward neighbor mean
        self.mu = (1 - self.alpha) * self.mu + self.alpha * mean_nb

        # update sigma toward neighbor std
        self.sigma = (1 - self.beta) * self.sigma + self.beta * std_nb

        # enforce bounds
        self.sigma = max(self.eps, min(self.sigma_max, self.sigma))

    def _update_interact(self, neighbor_samples):
        """
        neighbor_samples: list of sampled beliefs from neighbors (may be empty).
        Update mu and sigma using neighbor-by-neighbor logic.
        """
        mu, sigma = self.mu, self.sigma
        neighbor_samples = [nb.belief for nb in neighbor_samples]

        for foreign_belief in neighbor_samples:
            if (mu - 3 * sigma < foreign_belief < mu - sigma) or (
                mu + sigma < foreign_belief < mu + 3 * sigma
            ):
                sigma += abs(foreign_belief - sigma) / 2
            elif mu - sigma < foreign_belief < mu + sigma:
                sigma += abs(foreign_belief - sigma)
                mu += abs(foreign_belief - mu)

        self.mu, self.sigma = mu, sigma

    def _update_bayesian(self, neighbor_samples):
        mu, sigma2 = self.mu, self.sigma**2

        for nb in neighbor_samples:
            sigma2_post = 1 / (1 / sigma2 + 1 / nb.confidence)
            mu_post = sigma2_post * (mu / sigma2 + nb.belief / nb.confidence)
            mu, sigma2 = mu_post, sigma2_post

        self.mu = mu
        self.sigma = sigma2**0.5

    def _update_extreme_interact(
        self, neighbor_samples, k=1.0, epsilon=1e-6, p=2.0
    ):
        mu, sigma = self.mu, self.sigma

        for nb in neighbor_samples:
            x_i = nb.belief
            c_i = nb.confidence

            diff = x_i - mu
            threshold = k * sigma

            # Extremity factor: more extreme beliefs are more persuasive
            extremity = abs(x_i) / (abs(x_i) + epsilon)

            # Weight for influence on confidence: small beliefs have little effect
            conf_weight = (abs(x_i) / (abs(x_i) + epsilon)) ** p

            if abs(diff) > threshold:
                # Far-away neighbor: increase uncertainty slightly
                sigma += (
                    0.5 * abs(diff) / (c_i + epsilon) * extremity * conf_weight
                )
                mu += 0.1 * diff / (c_i + epsilon) * extremity
            else:
                # Close neighbor: decrease uncertainty if neighbor belief is strong
                sigma = max(1e-3, sigma - 0.2 * c_i * extremity * conf_weight)
                mu += 0.5 * diff * c_i * extremity

        self.mu, self.sigma = mu, sigma
