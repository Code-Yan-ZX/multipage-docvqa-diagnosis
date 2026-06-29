import math
from dataclasses import dataclass

import numpy as np


@dataclass
class TemperatureResult:
    temperature: float
    val_nll: float


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    denom = np.sum(exp_x, axis=1, keepdims=True)
    return exp_x / np.clip(denom, 1e-12, None)


def probs_to_logits(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-8, 1.0)
    return np.log(p)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        temperature = 1.0
    logits = probs_to_logits(probs)
    logits = logits / float(temperature)
    return softmax(logits)


def nll_from_probs(probs: np.ndarray, labels: np.ndarray) -> float:
    n = probs.shape[0]
    idx = np.arange(n)
    picked = np.clip(probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(picked)))


def fit_temperature(
    probs: np.ndarray,
    labels: np.ndarray,
    search_min: float = 0.5,
    search_max: float = 5.0,
    search_steps: int = 91,
) -> TemperatureResult:
    best_t = 1.0
    best_nll = math.inf

    for t in np.linspace(search_min, search_max, search_steps):
        cal_probs = apply_temperature(probs, float(t))
        nll = nll_from_probs(cal_probs, labels)
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    return TemperatureResult(temperature=best_t, val_nll=float(best_nll))
