import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def animate_spatial_mu(
    pos_history,
    vmin=None,
    vmax=None,
    interval=150,
    cmap="coolwarm",
    init_params=None,
):
    """
    pos_history: list of 2D arrays (grid) where occupied cells have mu, empty are NaN.
    init_params: dict of initial parameters to display (optional)
    Returns a FuncAnimation object.
    """
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(5, 5))
    arr0 = pos_history[0]

    if vmin is None or vmax is None:
        all_vals = np.concatenate([p[~np.isnan(p)] for p in pos_history])
        if vmin is None:
            vmin = float(np.min(all_vals))
        if vmax is None:
            vmax = float(np.max(all_vals))

    im = ax.imshow(arr0, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_title("Spatial mu (empty cells black)")
    plt.colorbar(im, ax=ax, label="mu")

    # Optional text box for initial parameters
    if init_params:
        param_text = "\n".join(f"{k}: {v}" for k, v in init_params.items())
        ax.text(
            0.02,
            0.98,
            param_text,
            transform=ax.transAxes,
            fontsize=8,
            color="white",
            va="top",
            ha="left",
            bbox=dict(facecolor="black", alpha=0.5),
        )

    def update(i):
        im.set_data(pos_history[i])
        return (im,)

    ani = FuncAnimation(
        fig, update, frames=len(pos_history), interval=interval, blit=True
    )
    return ani


def animate_mu_sigma_scatter(
    mu_history, sigma_history, interval=150, point_size=20, init_params=None
):
    """
    mu_history, sigma_history: arrays shape (frames, N)
    init_params: dict of initial parameters to display (optional)
    Returns FuncAnimation object that animates points in (mu, sigma) space.
    """
    frames = mu_history.shape[0]
    all_mu = mu_history.flatten()
    all_sigma = sigma_history.flatten()
    mu_min, mu_max = float(all_mu.min()), float(all_mu.max())
    sig_min, sig_max = float(all_sigma.min()), float(all_sigma.max())

    fig, ax = plt.subplots(figsize=(6, 5))
    scat = ax.scatter(mu_history[0, :], sigma_history[0, :], s=point_size)
    ax.set_xlim(
        mu_min - 0.1 * abs(mu_min + 1e-9), mu_max + 0.1 * abs(mu_max + 1e-9)
    )
    ax.set_ylim(max(0.0, sig_min - 0.1), sig_max + 0.1)
    ax.set_xlabel("mu")
    ax.set_ylabel("sigma")
    ax.set_title("Evolution of (mu, sigma)")

    # Optional text box for initial parameters
    if init_params:
        param_text = "\n".join(f"{k}: {v}" for k, v in init_params.items())
        ax.text(
            0.02,
            0.98,
            param_text,
            transform=ax.transAxes,
            fontsize=8,
            color="white",
            va="top",
            ha="left",
            bbox=dict(facecolor="black", alpha=0.5),
        )

    def update(i):
        scat.set_offsets(
            np.column_stack([mu_history[i, :], sigma_history[i, :]])
        )
        ax.set_title(f"Evolution of (mu, sigma): step {i}")
        return (scat,)

    ani = FuncAnimation(
        fig, update, frames=frames, interval=interval, blit=True
    )
    return ani
