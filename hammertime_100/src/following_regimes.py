"""Regime-switching following behaviour (novel N5).

Close behind another car, a follower is in one of two latent regimes:
*managing* (holding station, near-potential pace; small extra time) or
*constrained* (blocked or fighting; larger, more variable time loss). The
residual r of a close-following sector is modelled as::

    r ~ (1 - pi(gap)) * N(mu_0, s_0^2) + pi(gap) * N(mu_1, s_1^2),   mu_1 > mu_0
    logit pi(gap) = g_0 + g_1 * gap

It is fitted by EM (closed-form M-step for the components; a few Newton steps
for the logistic mixing weight). It explains the heavy, heteroscedastic
spread at short gaps and yields calibrated predictive distributions and
per-sector regime probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import special, stats


@dataclass
class FollowingRegimes:
    iterations: int = 200
    tol: float = 1e-8
    params: dict = field(default_factory=dict)

    def _pi(self, gap, g0, g1):
        return special.expit(g0 + g1 * gap)

    def fit(self, residual: np.ndarray, gap: np.ndarray) -> "FollowingRegimes":
        ok = np.isfinite(residual) & np.isfinite(gap)
        r, g = np.asarray(residual, float)[ok], np.asarray(gap, float)[ok]
        q = np.quantile(r, [0.3, 0.8])
        mu = np.array([q[0], q[1]])
        sd = np.array([np.std(r) / 2, np.std(r)])
        g0, g1 = 0.0, 0.0
        previous = -np.inf
        for _ in range(self.iterations):
            pi = self._pi(g, g0, g1)
            d0 = (1 - pi) * stats.norm.pdf(r, mu[0], sd[0])
            d1 = pi * stats.norm.pdf(r, mu[1], sd[1])
            total = d0 + d1 + 1e-300
            loglik = float(np.sum(np.log(total)))
            resp = d1 / total
            for k, weight in enumerate((1 - resp, resp)):
                mass = weight.sum() + 1e-12
                mu[k] = float(np.sum(weight * r) / mass)
                sd[k] = float(np.sqrt(np.sum(weight * (r - mu[k]) ** 2) / mass)) + 1e-6
            for _ in range(5):  # Newton steps of the weighted logistic regression for pi(gap)
                p = self._pi(g, g0, g1)
                grad = np.array([np.sum(resp - p), np.sum((resp - p) * g)])
                w = p * (1 - p) + 1e-9
                hess = np.array([[np.sum(w), np.sum(w * g)], [np.sum(w * g), np.sum(w * g * g)]]) + 1e-6 * np.eye(2)
                g0, g1 = np.array([g0, g1]) + np.linalg.solve(hess, grad)
            if loglik - previous < self.tol * abs(loglik):
                break
            previous = loglik
        if mu[0] > mu[1]:  # label switching: regime 1 is the higher-loss regime
            mu, sd, g0, g1 = mu[::-1].copy(), sd[::-1].copy(), -g0, -g1
        self.params = {"mu_managing": float(mu[0]), "sd_managing": float(sd[0]),
                       "mu_constrained": float(mu[1]), "sd_constrained": float(sd[1]),
                       "logit_intercept": float(g0), "logit_gap_slope": float(g1),
                       "log_likelihood": loglik, "rows": int(ok.sum())}
        return self

    def regime_probability(self, gap: np.ndarray) -> np.ndarray:
        return self._pi(np.asarray(gap, float), self.params["logit_intercept"], self.params["logit_gap_slope"])

    def predictive_mean(self, gap: np.ndarray) -> np.ndarray:
        pi = self.regime_probability(gap)
        return (1 - pi) * self.params["mu_managing"] + pi * self.params["mu_constrained"]
