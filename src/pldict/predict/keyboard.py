"""Port of FUTO's logic for weighting keyboard taps baed on keyboard geometry.

During the training embeddings for paritcular character tokens are mixed with the
ones corresponding to their neighbours. It is a weighte sum, where weights are
derived from the keyboard layout. Namely we assume that user presses somewhere
around the button centre, but a gaussian noise is added to simulate mispresses.
This is to mimick what FUTO does with the embeddings of the real model during
inference.
"""

import numpy as np

# keys ~143 px apart, rows 206 px apart
ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
OFFSETS = np.array([0.0, 0.5, 1.5])  # where each row starts
ROW_HEIGHT = 206 / 143
# The app's mix: tap circle radius, shares dropped below CUTOFF, keys kept
RADIUS, CUTOFF, TOP = 0.292, 0.05, 4

LETTERS = "abcdefghijklmnopqrstuvwxyz"
GRID = np.full((3, 10), -1)  # (row, column) -> letter index
CENTERS = np.zeros((26, 2))
for r, row in enumerate(ROWS):
    for i, c in enumerate(row):
        GRID[r, i] = LETTERS.index(c)
        CENTERS[LETTERS.index(c)] = (OFFSETS[r] + i + 0.5, (r + 0.5) * ROW_HEIGHT)
CORNERS = CENTERS - (0.5, ROW_HEIGHT / 2)  # the app's fallback uses top-left corners

# 256 points spread evenly over the tap circle (golden-angle spiral)
_k = np.arange(256) + 0.5
_angle = _k * np.pi * (3 - np.sqrt(5))
DISK = (
    RADIUS
    * np.sqrt(_k / len(_k))[:, None]
    * np.stack(
        [np.cos(_angle), np.sin(_angle)],
        1,
    )
)


def key_at(points: np.ndarray) -> np.ndarray:
    """Letter index of the key under each point, -1 off the letter keys."""
    row = np.floor(points[..., 1] / ROW_HEIGHT).astype(int)
    r = np.clip(row, 0, 2)
    col = np.floor(points[..., 0] - OFFSETS[r]).astype(int)
    on = (row == r) & (col >= 0) & (col < np.array([10, 9, 7])[r])
    return np.where(on, GRID[r, np.clip(col, 0, 9)], -1)


def mixes(taps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Transform batch of touch points weights for other candidate keys."""
    keys = key_at(taps[:, None, :] + DISK).ravel()  # (taps * points)
    tap = np.repeat(np.arange(len(taps)), len(DISK))
    hit = keys >= 0
    share = np.bincount(tap[hit] * 26 + keys[hit], minlength=len(taps) * 26)
    share = share.reshape(-1, 26) / len(DISK)
    top = np.argsort(-share, 1, kind="stable")[:, :TOP]
    w = np.take_along_axis(share, top, 1)
    w[w < CUTOFF] = 0.0
    lost = w.sum(1) == 0
    top[lost, 0] = np.argmin(((taps[lost, None] - CORNERS) ** 2).sum(-1), 1)
    w[lost, 0] = 1.0
    return top, w / w.sum(1, keepdims=True)


def taps(letters: str, rng: np.random.Generator) -> np.ndarray:
    """Where a finger lands for each typed a-z letter: key centre + Gaussian noise.

    One noise level per word, magic numbers come from the keyboard's code :)
    """
    sigma = rng.random() ** 0.8 * 80 / 143
    centers = CENTERS[[LETTERS.index(c) for c in letters.lower()]]
    return centers + rng.normal(0.0, sigma, centers.shape)
