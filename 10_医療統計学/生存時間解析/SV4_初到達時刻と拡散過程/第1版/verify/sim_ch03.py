"""Prespecified simulation for SV4 chapter 3. Python + NumPy/SciPy only.

Three independent streams, 1,700 replicates each, 4,000 people per group.
14 pooled comparisons (4 means, 4 SD vs RMS SE, 4 coverages, 2 Cox roots),
each within 3 MCSE. Both Cox signs must match; failed fits fail the run.
No exclusion or replacement of replicates. Group-level parametrization
(log x_g, mu_g) is equivalent to the intercept + group parametrization.

Where the theoretical values come from (chapter 3 of the text):
  truth (gamma*, beta*)      section 3.7.1, model eq:03-model
  density, survival          eq:03-f, eq:03-s (used to build both likelihoods)
  survival score             eq:03-ds
  Cox score on a sample      eq:03-cox
  Cox population roots       eq:03-cox-target, section 3.7.2
  MCSE of SD - RMS SE        paired delta method, section 3.7.3
The versions of Python, NumPy and SciPy are printed and saved in the JSON.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import platform

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, ndtri

SEEDS = (334321, 982451, 611953)
REPLICATES = 1700
GROUP_SIZE = 4000
SHORT, LONG = 0.40, 6.0
TRUTH = np.array([[1.0, 0.6], [2.0, 1.8]])
LOG_2PI = np.log(2 * np.pi)
Z95 = ndtri(.975)


def log_density(t, x, mu):
    return np.log(x) - (LOG_2PI + 3 * np.log(t)) / 2 - (x - mu*t)**2 / (2*t)


def log_survival(t, x, mu):
    root = np.sqrt(t)
    a = log_ndtr((x - mu*t) / root)
    b = 2*x*mu + log_ndtr((-x - mu*t) / root)
    return a + np.log(-np.expm1(b - a))


def survival_score(t, x, mu):
    root = np.sqrt(t)
    a = (x-mu*t)/root
    log_s = log_survival(t, x, mu)
    p_over_s = np.exp(-a*a/2 - LOG_2PI/2 - log_s)
    q_over_s = np.exp(2*x*mu + log_ndtr((-x-mu*t)/root) - log_s)
    return np.array([2*p_over_s/root - 2*mu*q_over_s, -2*x*q_over_s])


def fit_group(times):
    events = times[times <= LONG]
    count = events.size
    total = events.sum()
    reciprocal = (1/events).sum()
    censored = times.size - count

    def target(parameter):
        x, mu = parameter
        ll = count*(np.log(x) + x*mu) - (reciprocal*x*x + total*mu*mu)/2
        gradient = np.array([count*(1/x + mu)-reciprocal*x, count*x-total*mu])
        if censored:
            ll += censored*log_survival(LONG, x, mu)
            gradient += censored*survival_score(LONG, x, mu)
        return -ll/times.size, -gradient/times.size

    if count == 0:
        raise RuntimeError("no events")
    fit = minimize(target, [1., 1.], jac=True, method="L-BFGS-B",
                   bounds=[(.05, 12.), (-8., 8.)],
                   options={"gtol": 1e-10, "ftol": 1e-15})
    x, mu = fit.x
    if not (.05 < x < 12 and -8 < mu < 8) or np.max(np.abs(fit.jac)) > 1e-7:
        raise RuntimeError(f"non-interior fit or nonzero score: {fit.message}")
    directions = 1e-4*np.eye(2)
    hessian = np.column_stack([
        (target(fit.x + d)[1] - target(fit.x - d)[1])/(2e-4)
        for d in directions
    ])
    hessian = (hessian + hessian.T)*(times.size/2)
    np.linalg.cholesky(hessian)
    cov = np.linalg.inv(hessian)
    return np.array([np.log(x), mu]), np.diag(cov)/[x*x, 1.]


def cox_fit(t0, t1):
    times = np.concatenate((t0, t1))
    groups = np.repeat([0, 1], [len(t0), len(t1)])
    order = np.argsort(times)
    times, groups = times[order], groups[order]
    if np.any(np.diff(times) == 0):
        raise RuntimeError("tied event times")
    risk1 = np.cumsum(groups[::-1])[::-1]
    risk0 = np.arange(times.size, 0, -1) - risk1
    end = [np.searchsorted(times, h, side="right") for h in (SHORT, LONG)]

    def solve(stop):
        if stop == 0:
            raise RuntimeError("no event in Cox fit")
        y0, y1, observed = risk0[:stop], risk1[:stop], groups[:stop].sum()

        def score(a):
            w1 = np.exp(a)*y1
            return observed - np.sum(w1/(y0+w1))

        return brentq(score, -8, 8)

    return np.array([solve(stop) for stop in end])


def cox_target(horizon):
    def score(a):
        def integrand(t):
            s0, s1 = np.exp(log_survival(t, *TRUTH.T))
            f0, f1 = np.exp(log_density(t, *TRUTH.T))
            w1 = np.exp(a)*s1
            return (s0*f1-w1*f0)/(2*(s0+w1))
        return quad(integrand, 0, horizon, epsabs=1e-11)[0]
    return brentq(score, -8, 8)


def simulate(seed):
    rows = []
    for child in np.random.SeedSequence(seed).spawn(REPLICATES):
        rng = np.random.default_rng(child)
        t0, t1 = [rng.wald(x/mu, x*x, GROUP_SIZE) for x, mu in TRUTH]
        a, va = fit_group(t0)
        b, vb = fit_group(t1)
        rows.append((np.r_[a, b-a], np.r_[va, va+vb], cox_fit(t0, t1)))
    return tuple(np.stack(column) for column in zip(*rows))


def summarize(results):
    estimates, variances, cox = (np.concatenate(column) for column in zip(*results))
    r = len(estimates)
    truth = np.r_[np.log(TRUTH[0,0]), TRUTH[0,1],
                  np.log(TRUTH[1,0]/TRUTH[0,0]), TRUTH[1,1]-TRUTH[0,1]]
    means = estimates.mean(axis=0)
    sd = estimates.std(axis=0, ddof=1)
    rms = np.sqrt(variances.mean(axis=0))
    covered = (np.abs(estimates-truth) <= Z95*np.sqrt(variances)).mean(axis=0)
    # Delta method on paired replicates for SD - RMS SE.
    influence = ((estimates-means)**2 - ((estimates-means)**2).mean(axis=0))/(2*sd)
    influence -= (variances-variances.mean(axis=0))/(2*rms)
    targets = np.array([cox_target(SHORT), cox_target(LONG)])
    assert targets[0] < 0 < targets[1]
    metrics = {}
    for name, value, expected, mcse in [
        ("estimate", means, truth, sd/np.sqrt(r)),
        ("sd", sd, rms, influence.std(axis=0, ddof=1)/np.sqrt(r)),
        ("coverage", covered, np.full(4, .95), np.full(4, np.sqrt(.95*.05/r))),
        ("cox", cox.mean(axis=0), targets, cox.std(axis=0, ddof=1)/np.sqrt(r)),
    ]:
        z = (value-expected)/mcse
        metrics[name] = dict(value=value.tolist(), target=expected.tolist(),
                             mcse=mcse.tolist(), z=z.tolist())
    passed = all(abs(z) <= 3 for m in metrics.values() for z in m["z"])
    passed = bool(passed and cox.mean(axis=0)[0] < 0 < cox.mean(axis=0)[1])
    return dict(seeds=SEEDS, replicates=r, group_size=GROUP_SIZE, passed=passed,
                metrics=metrics, deaths_by_horizon=(1-np.exp(log_survival(LONG, *TRUTH.T))).tolist())


if __name__ == "__main__":
    environment = dict(python=platform.python_version(), numpy=np.__version__,
                       scipy=scipy.__version__)
    print(environment)
    with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
        report = summarize(list(pool.map(simulate, SEEDS)))
    report["environment"] = environment
    path = Path(__file__).with_name("sim_ch03_results.json")
    path.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)

