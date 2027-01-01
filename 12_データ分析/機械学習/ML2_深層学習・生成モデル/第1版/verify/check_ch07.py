"""第7章の恒等式、例題、反例、演習を別の計算でも確かめる。"""

import numpy as np
import sympy as sp

R = sp.Rational


def close(actual, expected, tolerance=1e-10):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0)


def density(x, mean, variance):
    return np.exp(-0.5 * (x - mean)**2 / variance) / np.sqrt(2 * np.pi * variance)


def discrete_bound():
    # A1: joint probabilities, with Z indexing the columns.
    joint = sp.Matrix([[R(1, 3), 0], [R(1, 6), R(1, 2)]])
    assert sum(joint) == 1
    evidence = sum(joint[1, :])
    posterior = [j / evidence for j in joint[1, :]]
    q = [R(1, 2)] * 2
    elbo = sum(w * sp.log(j / w) for w, j in zip(q, joint[1, :]))
    gap = sum(w * sp.log(w / r) for w, r in zip(q, posterior))
    assert evidence == R(2, 3) and posterior == [R(1, 4), R(3, 4)]
    assert sp.simplify(sp.log(evidence) - elbo - gap) == 0
    assert sp.simplify(2 * gap - sp.log(R(4, 3))) == 0

    # Opening figure: also evaluate the endpoints and the tangency directly.
    contributions = density(0.5, np.array([-1, 1]), 1) / 2
    bound = lambda weights: np.dot(weights, np.log(contributions / weights))
    post = contributions / contributions.sum()
    close(np.log(contributions.sum()), -1.423824026, 1e-9)
    close(post[1], 0.731058579, 1e-9)
    close(bound(post), np.log(contributions.sum()))
    assert bound(np.array([0.5, 0.5])) < bound(post)

    rates = np.array([0.2, 0.75, 0.4])
    images = np.array(list(np.ndindex(2, 2, 2)))
    pixel_probabilities = np.where(images, rates, 1 - rates)
    pmf = pixel_probabilities.prod(axis=1)
    close(pmf.sum(), 1)
    close(np.log(pmf), images @ np.log(rates) + (1 - images) @ np.log1p(-rates))


def em_once():
    x = np.array([-0.5, 0.5])
    old = np.array([-1., 1.])
    joint = density(x[:, None], old, 1) / 2
    posterior = joint / joint.sum(axis=1, keepdims=True)
    update = posterior.T @ x / posterior.sum(axis=0)
    close(update, [-0.23105857863, 0.23105857863])
    candidates = np.linspace(-1, 1, 20001)
    weighted_sq = (x[:, None, None] - candidates)**2 * posterior[:, :, None]
    assert np.max(np.abs(candidates[weighted_sq.sum(axis=0).argmin(axis=1)] - update)) < 5e-5
    loglik = lambda means: np.log(density(x[:, None], means, 1).mean(axis=1)).sum()
    assert loglik(update) > loglik(old)
    assert loglik(update) >= loglik(old) + (
        posterior * (np.log(density(x[:, None], update, 1)) - np.log(2 * joint))
    ).sum() - 1e-12
    equal_old = np.array([1., 1.])
    weights = density(x[:, None], equal_old, 1)
    weights /= weights.sum(axis=1, keepdims=True)
    equal_new = weights.T @ x / weights.sum(axis=0)
    close(equal_new, [0, 0])
    close(loglik(equal_new) - loglik(equal_old), 1)


def normal_and_gradients():
    z, mu, s, e = sp.symbols("z mu s e", real=True)
    log_ratio = -sp.log(s) - (z - mu)**2 / (2 * s**2) + z**2 / 2
    expectation = sp.integrate(
        sp.expand(log_ratio.subs(z, mu + s * e)) * sp.exp(-e**2 / 2) / sp.sqrt(2 * sp.pi),
        (e, -sp.oo, sp.oo),
    )
    theory = (mu**2 + s**2 - 1) / 2 - sp.log(s)
    assert sp.simplify(expectation - theory) == 0
    assert sp.diff(theory, mu) == mu and sp.diff(theory, s) == s - 1 / s
    assert theory.subs({mu: 2, s: 1}) == 2
    assert theory.subs({mu: 0, s: 1}) == 0
    assert sp.diff(theory, s).subs(s, 2) == R(3, 2)
    assert sp.limit(theory.subs(mu, 0), s, 0, dir="+") == sp.oo
    for loc, sd in ((2, 1), (0, 2), (-1.2, 0.7)):
        grid = np.linspace(loc - 11 * sd, loc + 11 * sd, 60001)
        q, p = density(grid, loc, sd**2), density(grid, 0, 1)
        close(np.trapz(q * np.log(q / p), grid), float(theory.subs({mu: loc, s: sd})))

    def normal_expectation(poly):
        normal_density = sp.exp(-e**2 / 2) / sp.sqrt(2 * sp.pi)
        return sp.simplify(sum(
            sp.integrate(term * normal_density, (e, -sp.oo, sp.oo))
            for term in sp.Add.make_args(sp.expand(poly))
        ))

    for variable, mean, variance in (
        (2 * (mu + e), 2 * mu, 4),
        ((mu + e)**2 * e, 2 * mu, mu**4 + 14 * mu**2 + 15),
        (2 * (mu + s * e) * e, 2 * s, 4 * mu**2 + 8 * s**2),
        ((mu + e) * e, 1, mu**2 + 2),
    ):
        assert sp.simplify(normal_expectation(variable) - mean) == 0
        assert sp.simplify(normal_expectation((variable - mean)**2) - variance) == 0
    assert normal_expectation((2 * (mu + e)).subs(mu, 1)**2) - 4 == 4
    expected_log_likelihood = -(1 - mu)**2 / 2 - s**2 / 2
    for gradient, derivative in (
        (1 - e, sp.diff(expected_log_likelihood, mu)),
        ((1 - e) * e, s * sp.diff(expected_log_likelihood, s)),
    ):
        assert sp.simplify(normal_expectation(gradient) - derivative.subs({mu: 0, s: 1})) == 0


def posterior_grid(W, noise, offset, x):
    """中点則で事後の正規化定数とモーメントを直接積分する。"""
    d, k = W.shape
    step = 0.04
    grid = np.arange(-9 + step / 2, 9, step)
    mesh = np.meshgrid(*[grid] * k, indexing="ij")
    latent = np.stack([axis.ravel() for axis in mesh], axis=1)
    px_z = density(x, offset + latent @ W.T, noise).prod(axis=1)
    joint = px_z * density(latent, 0, 1).prod(axis=1)
    evidence = joint.sum() * step**k
    weights = joint / joint.sum()
    mean = weights @ latent
    centered = latent - mean
    cov = (centered.T * weights) @ centered
    C = W @ W.T + noise * np.eye(d)
    residual = x - offset
    marginal = np.exp(-residual @ np.linalg.solve(C, residual) / 2)
    marginal /= np.sqrt((2 * np.pi)**d * np.linalg.det(C))
    close(evidence, marginal)
    return mean, cov


def linear_examples():
    settings = [
        (np.array([[2.]]), 1, np.array([1]), np.array([3]), [.8], [[.2]], 1),
        (np.array([[1., 1.]]), 2, np.zeros(1), np.array([2]),
         [.5, .5], [[.75, -.25], [-.25, .75]], 9 / 8),
        (np.array([[1., 1.], [0., 0.]]), 1, np.zeros(2), np.array([1, 0]),
         [1 / 3, 1 / 3], [[2 / 3, -1 / 3], [-1 / 3, 2 / 3]], 4 / 3),
        (np.array([[1., 1.]]), 1, np.zeros(1), np.array([1]),
         [1 / 3, 1 / 3], [[2 / 3, -1 / 3], [-1 / 3, 2 / 3]], 4 / 3),
        (np.array([[np.sqrt(2), 0.]]), 1, np.zeros(1), np.array([1]),
         [np.sqrt(2) / 3, 0], [[1 / 3, 0], [0, 1]], 1),
    ]
    for W, noise, offset, x, mean, cov, ratio in settings:
        grid_mean, grid_cov = posterior_grid(W, noise, offset, x)
        close(grid_mean, mean)
        close(grid_cov, cov)
        A = np.linalg.inv(grid_cov)
        v = 1 / np.diag(A)
        ld_cov = np.linalg.slogdet(grid_cov)[1]
        gap = lambda variance: 0.5 * (
            variance @ np.diag(A) - len(v) + ld_cov - np.log(variance).sum(axis=-1)
        )
        close(gap(v), np.log(ratio) / 2)
        axis = np.array([0.95, 1., 1.05])
        scales = np.stack(np.meshgrid(*[axis] * len(v)), axis=-1).reshape(-1, len(v))
        candidates = scales * v
        close(candidates[np.argmin(gap(candidates))], v)
    U = np.array([[1, -1], [1, 1]]) / np.sqrt(2)
    close(U.T @ U, np.eye(2))
    close(np.array([1, 1]) @ U, [np.sqrt(2), 0])

    t = sp.symbols("t", positive=True)
    profile = -(2 * sp.log(1 + 2*t) + 4/(1 + 3*t) + 2/(1 + t)) / 2
    numerator, _ = sp.fraction(sp.factor(sp.diff(profile, t)))
    assert sp.expand(numerator) == -18*t**4 - 18*t**3 + 7*t**2 + 16*t + 5
    assert numerator.subs(t, 0) > 0 and numerator.subs(t, 1) < 0

    a, z = sp.symbols("a z", real=True)
    penalties = [
        sp.integrate(((z - x/2)**2 - (z-a)**2)
                     * sp.exp(-(z-a)**2) / sp.sqrt(sp.pi), (z, -sp.oo, sp.oo))
        for x in (R(-1), R(1))
    ]
    assert sp.expand(sum(penalties)) == 2*a**2 + R(1, 2)


def counterexamples():
    conditionals = np.array([[.4, .4], [.9, .1]])
    evidence = conditionals.mean(axis=1)
    bound = np.log(conditionals).mean(axis=1)
    assert np.argmax(evidence) == 1 and np.argmax(bound) == 0
    close(np.exp(bound), [.4, .3])
    scale = np.array([.1, .01, .001])
    means = np.array([0., 0.3])
    each = density(means[:, None, None], means[None, :, None], scale**2).mean(axis=1)
    close(each[0], each[1])
    close(each[0], (1 + np.exp(-9 / (200 * scale**2))) / (2 * np.sqrt(2 * np.pi) * scale))
    likelihood = each.prod(axis=0)
    assert np.all(np.diff(likelihood) > 0)
    assert np.all(likelihood >= (1 - 1e-14) / (8 * np.pi * scale**2))

    # |z|^2 に比例する角度で回す非線形写像は、面積を保つ。
    def twist(z, sign=1):
        angle = sign * (z @ z)
        c, s = np.cos(angle), np.sin(angle)
        return np.array([c * z[0] - s * z[1], s * z[0] + c * z[1]])

    h = 1e-6
    for z in ([0., 0.], [0.7, -0.4], [-1.3, 0.9]):
        z = np.array(z)
        jac = np.column_stack([(twist(z + h * e) - twist(z - h * e)) / (2 * h)
                               for e in np.eye(2)])
        close(np.linalg.det(jac), 1, 1e-8)
        close(twist(twist(z), -1), z)
        close(np.linalg.norm(twist(z)), np.linalg.norm(z))
    assert np.all(density(0, 0, 1 + scale**2) < 1 / np.sqrt(2 * np.pi))
    u = np.array([[0, 1], [1, 0]])
    a = np.array([[1., 0.]])
    close(a @ a.T, (a @ u) @ (a @ u).T)
    assert not np.array_equal(a, a @ u)
    observed = np.array([1, 1, 1, 0])
    for pair in ([3 / 4, 3 / 4], [2 / 3, 5 / 6]):
        cond = np.where(observed[:, None] == 1, pair, 1 - np.array(pair))
        marginal = cond.mean(axis=1)
        close(np.prod(marginal), (3 / 4)**3 / 4)
        post = cond / cond.sum(axis=1, keepdims=True)
        bound = np.sum(post * np.log((cond / 2) / post))
        close(bound, np.log(np.prod(marginal)))
        assert np.allclose(post, 1 / 2) == (pair[0] == pair[1])
    rates = np.linspace(.01, .99, 99)
    close(rates[np.argmax(rates**3 * (1 - rates))], .75)
    for d in (1, 4):
        jacobian = np.linalg.det(255 * np.eye(d))
        close(np.log(jacobian) + np.log((1 / 255)**d), 0)
    step = 1e-5
    grid = np.linspace(-step, step, 1001)
    close(np.trapz(density(grid, 0, 1), grid) / (2 * step), density(0, 0, 1))


def remaining_exercises():
    a = np.linspace(.25, .75, 1001)
    rates = np.stack([a**2, (1 - a)**2], axis=1)
    likelihood = rates.mean(axis=1)
    lower = np.exp(np.log(rates).mean(axis=1))
    close(a[np.flatnonzero(np.isclose(likelihood, likelihood.max()))], [.25, .75])
    close(a[lower.argmax()], .5)
    close(rates[[0, -1], 0] / rates[[0, -1]].sum(axis=1), [.1, .9])

    p, a0, a1 = sp.symbols("p a0 a1")
    ms = sp.Matrix([(1 - p) * a0**j + p * a1**j for j in (1, 2, 3)])
    determinant = ms.jacobian([p, a0, a1]).det()
    assert sp.simplify(determinant + p * (1 - p) * (a1 - a0)**4) == 0
    m1, m2, m3 = ms
    spread = m2 - m1**2
    assert sp.simplify(spread - p * (1 - p) * (a1 - a0)**2) == 0
    total = sp.cancel((m3 - m1 * m2) / spread)
    assert total == a0 + a1
    assert sp.simplify(total * m1 - m2) == a0 * a1
    assert ms.subs([(p, 1 - p), (a0, a1), (a1, a0)], simultaneous=True).expand() == ms.expand()


if __name__ == "__main__":
    discrete_bound()
    em_once()
    normal_and_gradients()
    linear_examples()
    counterexamples()
    remaining_exercises()
    print("PASS: ELBO, EM, normal KL, gradients, Gaussian integrals, counterexamples, exercises")
