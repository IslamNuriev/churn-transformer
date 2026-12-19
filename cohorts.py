"""Synthetic subscription histories. Each subject has exactly one scoring date."""

from dataclasses import dataclass

import numpy as np

LOOKBACK, DELAY, HORIZON = 6, 2, 3  # months
FEATURES = ("active_days", "sessions", "support_requests", "failed_payments")


@dataclass(frozen=True)
class Panel:
    history: np.ndarray  # [subscriber, month, feature], oldest month first
    churn: np.ndarray
    as_of: np.ndarray  # scoring month, integer offset


def simulate(seed=42, size=640, cohorts=11):
    """Simulate engagement, a temporary dip or persistent decline, and cancellation."""
    rng = np.random.default_rng(seed)
    n = size * cohorts
    as_of = np.repeat(np.arange(cohorts) * HORIZON, size)
    profile = rng.normal(0, 0.6, (n, 1))
    month = np.arange(LOOKBACK)
    onset = rng.integers(1, LOOKBACK - 1, (n, 1))
    dip = rng.random((n, 1)) < 0.55
    recovered = rng.random((n, 1)) < 0.38
    inactive = dip & (month >= onset) & ~(recovered & (month == LOOKBACK - 1))
    signal = profile + 0.009 * as_of[:, None] - 1.65 * inactive
    active = rng.binomial(28, 1 / (1 + np.exp(-signal)))
    sessions = active + rng.poisson(active * np.exp(profile) * 0.55)
    tickets = rng.poisson(0.35 + inactive * 0.65)
    failures = rng.binomial(1, 0.04 + 0.17 * inactive)
    x = np.stack((active, sessions, tickets, failures), axis=-1).astype("float32")

    # A subscriber can stay after a brief dip. Persistent payment issues matter more.
    falling = active[:, -2:].mean(1) < 0.55 * active[:, :2].mean(1)
    repeated = (failures[:, :-1] * failures[:, 1:]).sum(1) > 0
    logit = (
        -2.35
        + 1.35 * falling
        + 1.2 * repeated
        + 0.7 * failures[:, -1]
        + 0.55 * (tickets[:, -2:].sum(1) >= 2)
        + 0.8 * (active[:, -1] < 7)
        + 0.28 * np.sin(as_of / 5)
    )
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return Panel(x, y, as_of)


def split(panel, month):
    """Only labels that finished and were reported by this date may be used."""
    train = np.flatnonzero(panel.as_of + HORIZON + DELAY <= month)
    valid = np.flatnonzero(panel.as_of == month)
    if not train.size or not valid.size:
        raise ValueError("Both training and evaluation cohorts must be nonempty")
    return train, valid


def summaries(x):
    """A competitive linear reference with recency, variation and change."""
    return np.hstack((x[:, -1], x.mean(1), x.std(1), x[:, -2:].mean(1) - x[:, :2].mean(1)))
