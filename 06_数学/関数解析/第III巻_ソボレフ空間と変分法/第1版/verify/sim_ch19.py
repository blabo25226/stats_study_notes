"""Deterministic experiment fixed before execution.

Check the Galerkin energy identity and the N**(-1/2) errors
derived in Chapter 19, Section 19.7. The time formula is exact in
each retained mode; the time nodes are only evaluation points.
Testing the V norm at t=0 instead of L2(0,T;V) is an invalid comparison
for this initial datum, whose initial V norm is infinite.

T=1; 257 uniform nodes, spacing 1/256; N=32,64,128,256,512; float64.
No seed, replications, or standard error (no random sampling).
Pass: max scaled energy residual <= 32 eps; each successive slope
in [0.48, 0.52] in both norms; the reference squared tail interval
has relative width <= 1e-6 for every N.
"""
from importlib.metadata import version
from pathlib import Path
from platform import python_version

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

T = 1.0
N_VALUES = np.array([32, 64, 128, 256, 512])
TIMES = np.linspace(0.0, T, 257)
CUTOFF = 2**19
EPS = np.finfo(np.float64).eps


def energy_residual(n):
    modes = np.arange(1, n + 1, dtype=np.float64)
    rates = modes**2
    initial = 1.0 / modes
    # u_1=1 since f_1=1 and c_1(0)=1. All other modes decay.
    coefficients = initial * np.exp(-TIMES[:, None] * rates)
    coefficients[:, 0] = 1.0
    dissipation = -0.5 * np.expm1(-2 * TIMES[:, None] * rates) * initial**2
    dissipation[:, 0] = TIMES
    left = 0.5 * np.sum(coefficients**2, axis=1) + dissipation.sum(axis=1)
    right = 0.5 * np.dot(initial, initial) + TIMES
    return np.max(np.abs(left - right) / np.maximum(1.0, np.abs(right)))


def tail_errors(n):
    modes = np.arange(n + 1, CUTOFF + 1, dtype=np.float64)
    terms = modes**-2
    remainder = 0.5 * (1 / CUTOFF + 1 / (CUTOFF + 1))
    width = 0.5 * (1 / CUTOFF - 1 / (CUTOFF + 1))
    h_squared = np.sum(terms) + remainder
    v_squared = 0.5 * (
        np.sum(terms * (-np.expm1(-2 * T * modes**2))) + remainder
    )
    assert (2 * width + np.exp(-2 * T * (CUTOFF + 1)**2) / CUTOFF) / (
        h_squared - width
    ) <= 1e-6
    return np.sqrt([h_squared, v_squared])


def main():
    print(f"Python {python_version()}, NumPy {np.__version__}, SciPy {version('scipy')}")
    errors = np.array([tail_errors(n) for n in N_VALUES])
    residuals = np.array([energy_residual(n) for n in N_VALUES])
    slopes = np.log2(errors[:-1] / errors[1:])
    assert np.max(residuals) <= 32 * EPS, residuals
    assert np.all((0.48 <= slopes) & (slopes <= 0.52)), slopes
    for n, error, residual in zip(N_VALUES, errors, residuals):
        print(f"{n:3d}  {error[0]:.8f}  {error[1]:.8f}  {residual:.3e}")
    print(f"slope range: {slopes.min():.6f} to {slopes.max():.6f}")

    draw(errors, residuals)


def draw(errors, residuals):
    """Plot only (labels in Japanese); takes the computed or recorded values."""
    plt.rcParams.update({"font.family": ["Yu Gothic", "MS Gothic"], "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 2.65))
    left.loglog(N_VALUES, errors[:, 0], "o-", label=r"$C(H)$")
    left.loglog(N_VALUES, errors[:, 1], "s-", label=r"$L^2(V)$")
    left.loglog(N_VALUES, N_VALUES**-0.5, "k:", label=r"$N^{-1/2}$")
    left.set(xlabel="N", ylabel="切断誤差", xticks=N_VALUES,
             xticklabels=[str(n) for n in N_VALUES])
    left.legend()
    right.plot(N_VALUES, residuals / EPS, "o-")
    right.axhline(32, linestyle=":", color="black", label=r"$32\epsilon$")
    right.set(xscale="log", xlabel="N", ylabel=r"エネルギー残差 / $\epsilon$",
              xticks=N_VALUES, xticklabels=[str(n) for n in N_VALUES], ylim=(0, 35))
    right.legend(loc="center right")
    for axis in (left, right):
        axis.grid(alpha=0.25)
    fig.tight_layout()
    output = Path(__file__).resolve().parents[1] / "figs" / "ch19_heat.pdf"
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    main()

