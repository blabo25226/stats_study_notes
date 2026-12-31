"""Deterministic checks for chapter 3. Use --figure for the contour PDF."""
import argparse
from pathlib import Path

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq, minimize
from scipy.special import ndtr, ndtri
from scipy.stats import invgauss

from sim_ch03 import (LOG_2PI, LONG, SHORT, TRUTH, cox_target, log_density,
                      log_survival, survival_score)


def event_score(t, x, mu):
    return np.array([1/x-x/t+mu, x-mu*t])


def information(c, x, mu):
    def integrand(t):
        u = event_score(t, x, mu)*[x, 1.]
        return np.outer(u, u)*np.exp(log_density(t, x, mu))
    v = survival_score(c, x, mu)*[x, 1.]
    return quad_vec(integrand, 0, c, epsabs=1e-14)[0] + np.outer(v, v)*np.exp(log_survival(c, x, mu))


def check():
    t = np.array([.4, 1., 3., 6.])
    step = 1e-5
    for x, mu in [(1.3, .6), (2., 0.), (2., -.5)]:
        f = np.exp(log_density(t, x, mu))
        s = np.exp(log_survival(t, x, mu))
        q = np.exp(2*x*mu)*ndtr((-x-mu*t)/np.sqrt(t))
        assert np.allclose(s, ndtr((x-mu*t)/np.sqrt(t))-q)
        assert np.allclose((np.exp(log_survival(t-step, x, mu))
                            - np.exp(log_survival(t+step, x, mu)))/(2*step), f)
        for k, direction in enumerate(step*np.eye(2)):
            plus = np.array([x, mu])+direction
            minus = np.array([x, mu])-direction
            numerical = (log_survival(t, *plus)-log_survival(t, *minus))/(2*step)
            assert np.allclose(numerical, survival_score(t, x, mu)[k], atol=1e-8)
        m, shape = x/abs(mu) if mu else 1., x*x
        if mu:
            proper = invgauss.pdf(t, m/shape, scale=shape)
            assert np.allclose(f, proper*np.exp(2*x*min(mu, 0)))
        c, sigma = 4., 3.
        scaled_f = (c*x/(c*sigma))/np.sqrt(2*np.pi*t**3) * np.exp(
            -(c*x-c*mu*t)**2/(2*(c*sigma)**2*t))
        assert np.allclose(scaled_f, np.exp(log_density(t, x/sigma, mu/sigma)))
        assert np.allclose(log_survival(t, x*np.sqrt(c), mu/np.sqrt(c)), log_survival(t/c, x, mu))
    assert np.allclose(np.exp(log_density(t, 2., -.5) - log_density(t, 2., .5)), np.exp(-2))

    y = np.array([1., 2., 4.])
    d = np.mean(1/y)-1/np.mean(y)
    xhat = 1/np.sqrt(d)
    guess = np.array([np.log(xhat), xhat/y.mean()])
    fitted = minimize(lambda w: -log_density(y, np.exp(w[0]), w[1]).sum(), [1., 1.])
    assert fitted.success and np.allclose(fitted.x, guess, atol=1e-5)
    hessian = np.array([[1-2/4, 1], [1, -4]])
    assert hessian[0, 0] == .5
    x0, mu0 = 1., 1.
    def eta_score(eta, mu):
        x = np.exp(eta)
        return event_score(4, x, mu)*[x, 1.]
    assert np.allclose(
        np.column_stack([(eta_score(*([0, mu0]+d))-eta_score(*([0, mu0]-d)))/(2*step)
                         for d in step*np.eye(2)]), hessian)
    design = np.ones((3,2))
    assert np.linalg.matrix_rank(design) == 1
    assert np.allclose(design @ [1,-1], 0)
    assert np.linalg.matrix_rank(np.kron(np.eye(2), design.T@design)) == 2
    # With an event at the censoring atom, use G(t-) and S(t), respectively.
    p_t = np.array([.25, .75])
    p_c = np.array([.6, .4])
    joint = np.outer(p_t, p_c)
    assert np.allclose([joint[0, :].sum(), joint[1, 0]], [.25, .45])

    def crossing(v):
        return np.diff(log_survival(v, *TRUTH.T)).item()

    cross = brentq(crossing, .4, 4.)
    assert crossing(.4) > 0 > crossing(4.)
    assert abs(crossing(cross)) < 1e-10
    short = np.linalg.eigvalsh(information(.2, 2., .5))
    long = np.linalg.eigvalsh(information(2., 2., .5))
    assert 0 < short[0] < short[1]/1e4 and long[0] > short[0]
    weak = 200*log_survival(.2, 2., np.array([-.5,.5]))
    assert abs(np.diff(weak).item()) < .01
    assert cox_target(SHORT) < 0 < cox_target(LONG)
    s = 2*ndtr(1)-1
    assert np.allclose(s, np.exp(log_survival(1, 1, 0)))
    assert np.isclose(survival_score(1, 1, 0)[1], -(1-s)/s)
    assert .53 < 1 + survival_score(1, 1, 0)[1] < .55
    # Check the endpoints at the tabulated precision used in the text.
    z = round(ndtri(.975), 2)
    assert np.allclose(.5 + z*np.array([-.1,.1]), [.304,.696])
    assert np.allclose(1 + z*np.array([-.25,.25]), [.51,1.49])
    print("cross:", cross, "S:", np.exp(log_survival(cross, *TRUTH[0])))
    print("information eigenvalues:", short, long)
    print("short log-likelihood:", weak, "cure:", -np.expm1(-2))
    print("uncensored estimates:", xhat, guess[1])
    print("deterministic assertions passed")


def figure():
    import matplotlib.pyplot as plt

    x = np.linspace(0.6, 2.65, 260)
    mu = np.linspace(-1.25, 1.25, 240)
    grid_x, grid_mu = np.meshgrid(x, mu)
    loss = -200*log_survival(.2, grid_x, grid_mu)
    fig, ax = plt.subplots(figsize=(5.5, 2.45), layout="constrained")
    lines = ax.contour(x, mu, loss, levels=[.001,.01,.1,1,5,20],
                       colors="#1f4e79")
    ax.clabel(lines, fmt="%g", fontsize=8)
    ax.plot([2,2], [-.5,.5], "o", color="#a12a2a", markersize=4)
    ax.axhline(0, color="#888888", linestyle=":", linewidth=.8)
    ax.set(xlabel=r"$x_0$", ylabel=r"$\mu$")
    out = Path(__file__).resolve().parents[1]/"figs"/"ch03_short_likelihood.pdf"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out)


def tikz_data():
    for x, mu, kind in [(1,.6,"h"), (2,.6,"h"), (1,1.8,"h"),
                        (1,.6,"s"), (2,1.8,"s")]:
        t = np.linspace(.025, 5., 67)
        y = np.exp(log_survival(t,x,mu))
        if kind == "h":
            y = np.exp(log_density(t,x,mu)-log_survival(t,x,mu))
        print(" ".join(f"({a:.4f},{b:.6f})" for a,b in zip(t,y)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--figure", action="store_true")
    parser.add_argument("--tikz", action="store_true")
    args = parser.parse_args()
    if args.tikz:
        tikz_data()
    else:
        check()
        if args.figure:
            figure()

