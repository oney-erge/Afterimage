"""Belief over the target's agreement with the drafters, updated by verification.

An offline acceptance model (a Ranker trained on calibration prompts) maps a
candidate's draft-side features to z0 = logit P(target accepts it | its parent
is on the target's path). Each prompt then carries its own correction

    logit P(accept) = theta . phi,    phi = [1, z0, depth / 8]

with a Gaussian belief theta ~ N(m, P). The belief is a Kalman filter:

* time update, once per pass: P += q I. theta random-walks, so the belief can
  follow the text into regions where the drafters do better or worse
  (process noise; q = 0 gives a static per-prompt calibration);
* measurement update, once per verified node with a known label: the
  extended-Kalman / online-Laplace step for logistic regression,
  P <- (P^-1 + w phi phi^T)^-1 and m <- m + P phi (y - p), with w = p (1 - p).

The covariance P is what the information bonus of probing (expected entropy
reduction of the belief), Thompson-sampled scenarios and Monte Carlo search
use. With ``online=False`` the belief stays at its prior (offline model only).
"""
from __future__ import annotations

import math

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_logistic_prior(features, labels, prior):
    """Penalized logistic fit with unit precision around the supplied prior."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=float)
    prior = np.asarray(prior, dtype=float)
    weights = prior.copy()

    def loss(w):
        signed = (1 - 2 * y) * (x @ w)
        return np.logaddexp(0, signed).sum() + 0.5 * np.sum((w - prior) ** 2)

    for _ in range(40):
        p = sigmoid(x @ weights)
        curvature = x.T @ ((p * (1 - p))[:, None] * x) + np.eye(len(weights))
        step = np.linalg.solve(curvature, x.T @ (y - p) - (weights - prior))
        current = loss(weights)
        while np.linalg.norm(step) > 1e-8 and loss(weights + step) > current:
            step *= 0.5
        if np.linalg.norm(step) <= 1e-8:
            break
        weights += step
    return weights


class Calibrator:
    DIM = 3

    def __init__(self, prior_mean=(0.0, 1.0, 0.0), prior_var=(0.5, 0.05, 0.1),
                 q: float = 0.005, online: bool = True):
        self.m0 = np.array(prior_mean, dtype=float)
        self.P0 = np.diag(np.array(prior_var, dtype=float))
        self.q = q
        self.online = online
        self.reset()

    def reset(self) -> None:
        self.m = self.m0.copy()
        self.P = self.P0.copy()
        self.n_obs = 0

    @staticmethod
    def phi(z0, depth) -> np.ndarray:
        z0 = np.atleast_1d(np.asarray(z0, dtype=float))
        depth = np.broadcast_to(np.asarray(depth, dtype=float), z0.shape)
        return np.stack([np.ones_like(z0), np.clip(z0, -12, 12), depth / 8.0], axis=-1)

    def prob(self, Phi: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        return sigmoid(Phi @ (self.m if theta is None else theta))

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` draws of theta from the belief (Thompson sampling)."""
        L = np.linalg.cholesky(self.P + 1e-9 * np.eye(self.DIM))
        return self.m + rng.standard_normal((n, self.DIM)) @ L.T

    def predict_step(self) -> None:
        if self.online:
            self.P = self.P + self.q * np.eye(self.DIM)

    def update(self, Phi: np.ndarray, y: np.ndarray) -> None:
        if not self.online:
            return
        for phi, yi in zip(np.atleast_2d(Phi), np.atleast_1d(y)):
            p = float(sigmoid(phi @ self.m))
            w = max(p * (1.0 - p), 1e-6)
            Pphi = self.P @ phi
            s = float(phi @ Pphi)
            self.P = self.P - np.outer(Pphi, Pphi) * (w / (1.0 + w * s))
            self.P = 0.5 * (self.P + self.P.T)
            self.m = self.m + self.P @ phi * (float(yi) - p)
            self.n_obs += 1

    def info_gain(self, Phi: np.ndarray, P: np.ndarray | None = None) -> np.ndarray:
        """Expected reduction in belief entropy (nats) from observing each node's label,
        under the Laplace approximation: 0.5 log(1 + w phi^T P phi)."""
        P = self.P if P is None else P
        Phi = np.atleast_2d(Phi)
        p = self.prob(Phi)
        var = np.einsum("ij,jk,ik->i", Phi, P, Phi)
        return 0.5 * np.log1p(p * (1.0 - p) * var)

    def fisher(self, P: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Covariance after observing ``phi``'s label, whatever it turns out to be
        (used to pick several probes without double-counting their information)."""
        p = float(sigmoid(phi @ self.m))
        w = max(p * (1.0 - p), 1e-6)
        Pphi = P @ phi
        return P - np.outer(Pphi, Pphi) * (w / (1.0 + w * float(phi @ Pphi)))

    def entropy(self) -> float:
        return 0.5 * math.log(np.linalg.det(2 * math.pi * math.e * self.P))
