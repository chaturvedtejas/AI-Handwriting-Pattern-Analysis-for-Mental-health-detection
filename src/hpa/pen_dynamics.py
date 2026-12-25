"""Features from pen movement: a digitising tablet (.svc files) or the live canvas.

Timing, hesitation in the air and pressure exist only in this kind of recording,
and published work on EMOTHAW relies on them rather than on photographs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

COLUMNS = ("x", "y", "t_ms", "pen_down", "azimuth", "altitude", "pressure")

FEATURES: dict[str, str] = {
    "duration_s": "Total time from first to last sample",
    "air_ratio": "Share of the time the pen was lifted",
    "strokes_per_s": "Pen-down strokes per second",
    "stroke_time_s": "Typical time per stroke",
    "pause_time_s": "Typical time in the air between strokes",
    "long_pauses_per_min": "Pauses above one second, per minute",
    "speed_cv": "Variation in writing speed",
    "speed_peaks_per_s": "Speed peaks per second; more means less fluent",
    "pressure_mean": "Mean pen pressure while writing, 0 to 1",
    "pressure_cv": "Variation in pen pressure",
}


def read_svc(path) -> np.ndarray:
    """Read an EMOTHAW .svc file."""
    return parse_svc(Path(path).read_text(errors="replace"), str(path))


def parse_svc(content: str, path: str = "This file") -> np.ndarray:
    """Parse .svc text: a sample count, then seven columns per row."""
    text = content.split("\n", 1)
    if len(text) < 2:
        raise ValueError(f"{path}: not an .svc file")
    try:
        expected = int(text[0].strip())
        rows = [line.split() for line in text[1].splitlines() if line.strip()]
        data = np.array(rows, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: not an .svc file") from error
    if data.ndim != 2 or data.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns")
    if len(data) != expected:
        raise ValueError(f"{path}: header says {expected} samples, found {len(data)}")
    return data


def extract(data: np.ndarray, max_pressure: float | None = None) -> dict[str, float]:
    """Compute features from an (n, 7) array laid out as ``COLUMNS``.

    ``max_pressure`` is the device's full scale. Without it the recording's own
    maximum is used, so ``pressure_mean`` is then not comparable across devices.
    """
    data = np.asarray(data, float)
    if data.ndim != 2 or data.shape[1] != 7 or len(data) < 20:
        raise ValueError("Too little writing to measure. Write a few words.")
    data = data[np.concatenate(([True], np.diff(data[:, 2]) > 0))]
    x, y, t = data[:, 0], data[:, 1], data[:, 2] / 1000
    down = data[:, 3] > 0
    if len(data) < 20 or down.sum() < 10:
        raise ValueError("Too little pen contact to measure")

    dt = np.diff(t)
    writing = down[1:] & down[:-1]
    duration = float(t[-1] - t[0])

    edges = np.flatnonzero(np.diff(down.astype(int))) + 1
    runs = np.split(np.arange(len(down)), edges)
    strokes = [r for r in runs if down[r[0]] and len(r) > 1]
    if not strokes:
        raise ValueError("No complete strokes found")
    stroke_times = [t[r[-1]] - t[r[0]] for r in strokes]
    # A pause runs from the last pen-down sample to the next, so a recorder that
    # sends nothing while the pen is lifted gives the same answer.
    pauses = np.array([t[b[0]] - t[a[-1]] for a, b in zip(strokes[:-1], strokes[1:], strict=True)])

    speed = np.hypot(np.diff(x), np.diff(y)) / dt
    on_paper = speed[writing]
    peaks = 0
    for r in strokes:
        v = speed[r[0] : r[-1]]
        if len(v) >= 5:
            v = np.convolve(v, np.ones(3) / 3, mode="valid")
            peaks += int(((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])).sum())
    written = float(sum(stroke_times))

    pressure = data[down, 6]
    full = max_pressure or pressure.max()
    has_pressure = full > 0 and np.ptp(pressure) > 0
    return {
        "duration_s": duration,
        "air_ratio": float(pauses.sum() / duration),
        "strokes_per_s": len(strokes) / duration,
        "stroke_time_s": float(np.median(stroke_times)),
        "pause_time_s": float(np.median(pauses)) if pauses.size else 0.0,
        "long_pauses_per_min": float((pauses > 1).sum() / duration * 60),
        "speed_cv": float(on_paper.std() / on_paper.mean()) if on_paper.mean() > 0 else np.nan,
        "speed_peaks_per_s": peaks / written if written > 0 else np.nan,
        "pressure_mean": float(pressure.mean() / full) if has_pressure else np.nan,
        "pressure_cv": float(pressure.std() / pressure.mean()) if has_pressure else np.nan,
    }
