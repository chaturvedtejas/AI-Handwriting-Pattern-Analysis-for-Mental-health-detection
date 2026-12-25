"""Measure handwriting style from a photo or scan.

Every feature is a ratio, an angle or a coefficient of variation, so it does not
depend on camera distance or image resolution. Pen pressure is *not* reported:
a photograph does not contain it. ``ink_darkness`` is only how dark the ink looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

MAX_SIDE = 1600
MIN_COMPONENTS = 15

FEATURES: dict[str, str] = {
    "slant_deg": "Letter slant in degrees; positive leans right",
    "slant_sd_deg": "How much slant changes from line to line",
    "size_cv": "Variation in letter height",
    "line_spacing": "Distance between lines, in letter heights",
    "baseline_wobble": "How far letters stray from the line, in letter heights",
    "line_tilt_deg": "Tilt of the writing on the page; positive climbs",
    "word_gap": "Typical gap between words, in letter heights",
    "gap_cv": "Variation in horizontal gaps",
    "stroke_width": "Stroke thickness, in letter heights",
    "stroke_width_cv": "Variation in stroke thickness",
    "ink_darkness": "Ink contrast against the paper, 0 to 1 (not pressure)",
    "ink_darkness_cv": "Variation in ink contrast",
    "connectedness": "Width of joined strokes, in letter heights",
}


class UnreadableImage(ValueError):
    """The image does not contain enough legible handwriting to measure."""


@dataclass
class Analysis:
    features: dict[str, float]
    ink: np.ndarray  # deskewed binary ink mask
    lines: list[tuple[int, int]]  # (top, bottom) rows of each text line
    letter_height: float
    n_components: int
    warnings: list[str] = field(default_factory=list)


def load_gray(source) -> np.ndarray:
    """Load an image as float grayscale in [0, 1], upright and at a bounded size."""
    try:
        image = source if isinstance(source, Image.Image) else Image.open(source)
        image = ImageOps.exif_transpose(image)
        image.load()
    except (UnidentifiedImageError, Image.DecompressionBombError) as error:
        raise UnreadableImage("This file is not an image that can be read.") from error
    except OSError as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise UnreadableImage("The image file is damaged or incomplete.") from error
    if image.mode in ("RGBA", "LA", "P"):
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    image = image.convert("L")
    image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.float32) / 255.0


def otsu(values: np.ndarray) -> float:
    """Otsu's threshold for values in [0, 1]."""
    hist, edges = np.histogram(values, bins=256, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0))
    return float(centers[np.nanargmax(np.where(np.isfinite(between), between, -1))])


def ink_contrast(gray: np.ndarray) -> np.ndarray:
    """Darkness relative to the local paper colour, which cancels shadows."""
    small = gray[::4, ::4]
    paper = ndi.percentile_filter(small, 80, size=15)
    paper = ndi.gaussian_filter(paper, 6)
    zoom = (gray.shape[0] / paper.shape[0], gray.shape[1] / paper.shape[1])
    paper = ndi.zoom(paper, zoom, order=1)[: gray.shape[0], : gray.shape[1]]
    return np.clip(1 - gray / np.maximum(paper, 0.05), 0, 1)


def _remove_rules(mask: np.ndarray) -> np.ndarray:
    """Delete printed ruling: runs far longer than any pen stroke."""
    out = mask.copy()
    for axis, length in ((1, mask.shape[1] // 14), (0, mask.shape[0] // 7)):
        length |= 1  # odd, so the filters stay centred
        joined = ndi.maximum_filter1d(mask.astype(np.uint8), 3, axis=1 - axis)
        runs = ndi.minimum_filter1d(joined, length, axis=axis, mode="constant")
        runs = ndi.maximum_filter1d(runs, length, axis=axis, mode="constant")
        out &= runs == 0
    # Bridge the thin cuts left where a letter crossed a rule.
    return ndi.binary_closing(out, np.ones((3, 1))) & (mask | ndi.binary_dilation(out))


def segment_ink(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (ink mask, contrast map) with ruling, specks and background removed."""
    contrast = ndi.gaussian_filter(ink_contrast(gray), 0.7)
    candidates = contrast[contrast > 0.04]
    if candidates.size < 100:
        raise UnreadableImage("No ink found. Is the page blank or very faint?")
    threshold = max(otsu(candidates), 0.07)
    try:
        return _clean(contrast > threshold), contrast
    except UnreadableImage:
        # A dark object can hide faint pencil from Otsu; look again below it.
        faint = candidates[candidates < threshold]
        return _clean(contrast > max(otsu(faint), 0.05)), contrast


def _clean(mask: np.ndarray) -> np.ndarray:
    """Keep letter-like components that belong to the main block of writing."""
    mask = _remove_rules(mask)
    labels, n = ndi.label(mask, np.ones((3, 3)))
    if n == 0:
        raise UnreadableImage("No ink found.")
    areas = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    boxes = ndi.find_objects(labels)
    h = np.array([b[0].stop - b[0].start for b in boxes])
    w = np.array([b[1].stop - b[1].start for b in boxes])
    rows, cols = mask.shape
    keep = (areas >= 12) & (h < rows * 0.2) & (w < cols * 0.5)
    keep &= (areas / (h * w) < 0.9) | (h * w < 100)  # solid blobs are not writing
    keep &= w < 6 * h  # leftover pieces of ruling
    letters = keep & (h >= 6)
    if letters.sum() < MIN_COMPONENTS:
        raise UnreadableImage("Too little handwriting to measure. Write at least two lines.")
    typical = float(np.median(h[letters]))
    keep &= h < 6 * typical
    letters &= keep & (h > 0.5 * typical)
    mask = np.concatenate(([False], keep))[labels]

    # Group nearby components, then keep groups holding a fair share of the letters.
    step = max(int(typical // 6), 1)
    coarse = mask[::step, ::step]
    size = 2 * (max(int(typical * 1.5), 3) // step) + 1
    blocks, k = ndi.label(ndi.maximum_filter(coarse, size=size))
    cy = np.array([(b[0].start + b[0].stop) // 2 for b in boxes])[letters] // step
    cx = np.array([(b[1].start + b[1].stop) // 2 for b in boxes])[letters] // step
    cy, cx = np.minimum(cy, blocks.shape[0] - 1), np.minimum(cx, blocks.shape[1] - 1)
    count = np.bincount(blocks[cy, cx], minlength=k + 1)
    count[0] = 0
    good = count >= max(0.25 * count.max(), 1)
    return mask & np.kron(good[blocks], np.ones((step, step), bool))[:rows, :cols]


def estimate_tilt(mask: np.ndarray, limit: float = 15.0) -> float:
    """Page tilt in degrees that makes the row profile sharpest."""
    y, x = np.nonzero(mask)
    if y.size > 40_000:
        pick = np.random.default_rng(0).choice(y.size, 40_000, replace=False)
        y, x = y[pick], x[pick]

    def score(angle: float) -> float:
        r = y + x * np.tan(np.radians(angle))
        hist = np.bincount((r - r.min()).astype(int)).astype(float)
        hist = ndi.gaussian_filter1d(hist, 2)
        return float(np.square(np.diff(hist)).sum())

    coarse = np.arange(-limit, limit + 1, 1.0)
    best = coarse[np.argmax([score(a) for a in coarse])]
    fine = best + np.arange(-1, 1.01, 0.1)
    return float(fine[np.argmax([score(a) for a in fine])])


def estimate_slant(mask: np.ndarray, limit: int = 50) -> float:
    """Slant in degrees: the shear that stacks ink into the tallest columns."""
    y, x = np.nonzero(mask)
    if y.size < 30:
        return float("nan")
    y = mask.shape[0] - y
    angles = np.arange(-limit, limit + 1)
    scores = []
    for a in angles:
        c = x - y * np.tan(np.radians(a))
        hist = np.bincount((c - c.min()).astype(int)).astype(float)
        scores.append(np.square(hist).sum())
    s = ndi.gaussian_filter1d(np.array(scores), 1.5)
    i = int(np.argmax(s))
    if 0 < i < len(s) - 1:  # parabolic refinement between whole degrees
        denom = s[i - 1] - 2 * s[i] + s[i + 1]
        if denom != 0:
            return float(angles[i] + 0.5 * (s[i - 1] - s[i + 1]) / denom)
    return float(angles[i])


def find_lines(mask: np.ndarray, letter_height: float) -> list[tuple[int, int]]:
    """Split a deskewed page into text lines at valleys of the row profile."""
    profile = ndi.gaussian_filter1d(mask.sum(axis=1).astype(float), letter_height * 0.35)
    window = max(int(letter_height * 1.1), 3)
    peaks = np.flatnonzero(
        (profile == ndi.maximum_filter1d(profile, 2 * window + 1)) & (profile > 0.2 * profile.max())
    )
    if peaks.size == 0:
        return []
    cuts = [0]
    for a, b in zip(peaks[:-1], peaks[1:], strict=True):
        cuts.append(int(a + np.argmin(profile[a : b + 1])))
    cuts.append(mask.shape[0])
    lines = []
    for top, bottom in zip(cuts[:-1], cuts[1:], strict=True):
        rows = np.flatnonzero(mask[top:bottom].any(axis=1))
        if rows.size and bottom - top > letter_height * 0.5:
            lines.append((int(top + rows[0]), int(top + rows[-1] + 1)))
    return lines


def _cv(values) -> float:
    """Robust coefficient of variation (IQR based)."""
    values = np.asarray(values, float)
    if values.size < 3:
        return float("nan")
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return float((q3 - q1) / 1.349 / q2) if q2 else float("nan")


def analyse(source) -> Analysis:
    """Measure all features. Raises UnreadableImage when there is too little writing."""
    gray = source if isinstance(source, np.ndarray) else load_gray(source)
    return _measure(*segment_ink(gray), MIN_COMPONENTS)


def analyse_strokes(samples, scale: float = 3.0) -> Analysis:
    """Measure writing captured on screen. ``samples`` uses ``pen_dynamics.COLUMNS``.

    The strokes are drawn as clean ink, so ink darkness and stroke width describe
    the drawing, not the writer, and should not be reported.
    """
    data = np.asarray(samples, float)
    if data.ndim != 2 or len(data) < 20:
        raise UnreadableImage("Too little writing to measure. Write a few words.")
    xy = data[:, :2] * scale
    xy = xy - xy.min(axis=0) + 20
    width, height = np.ceil(xy.max(axis=0) + 20).astype(int)
    page = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(page)
    down = data[:, 3] > 0
    for a, b, joined in zip(xy[:-1], xy[1:], down[:-1] & down[1:], strict=True):
        if joined:
            draw.line((*a, *b), fill=255, width=6)
    mask = np.asarray(page) > 0
    return _measure(mask, mask.astype(np.float32), 4)


def _measure(mask: np.ndarray, contrast: np.ndarray, minimum: int) -> Analysis:
    tilt = estimate_tilt(mask)
    if abs(tilt) > 0.3:
        turned = ndi.rotate(mask.astype(np.float32), -tilt, order=1, reshape=True) > 0.5
        contrast = ndi.rotate(contrast, -tilt, order=1, reshape=True)
        mask = turned

    labels, _ = ndi.label(mask, np.ones((3, 3)))
    boxes = ndi.find_objects(labels)
    top = np.array([b[0].start for b in boxes])
    bottom = np.array([b[0].stop for b in boxes])
    left = np.array([b[1].start for b in boxes])
    right = np.array([b[1].stop for b in boxes])
    h, w = bottom - top, right - left
    letters = h >= 6
    if letters.sum() < minimum:
        raise UnreadableImage("Too little handwriting to measure. Write a few more words.")
    unit = float(np.median(h[letters]))
    body = letters & (h > 0.5 * unit) & (h < 3 * unit)

    lines = find_lines(mask, unit)
    centre = (top + bottom) / 2
    slants, wobble, gaps = [], [], []
    for a, b in lines:
        slants.append(estimate_slant(mask[a:b]))
        on_line = np.flatnonzero(body & (centre >= a) & (centre < b))
        if on_line.size < 4:
            continue
        x = (left[on_line] + right[on_line]) / 2
        foot = bottom[on_line].astype(float)
        fit = np.polyfit(x, foot, 1)
        residual = foot - np.polyval(fit, x)
        wobble.append(np.median(np.abs(residual)) * 1.4826 / unit)
        columns = np.flatnonzero(mask[a:b].any(axis=0))
        step = np.diff(columns)
        gaps.extend((step[step > 1] - 1) / unit)

    centres = [(a + b) / 2 for a, b in lines]
    gaps = np.array(gaps)
    word_gaps = gaps[gaps > 0.45]

    depth = ndi.distance_transform_edt(mask)
    ridge = mask & (depth == ndi.maximum_filter(depth, 3))
    widths = 2 * depth[ridge] - 1
    darkness = contrast[ridge]

    features = {
        "slant_deg": float(np.nanmedian(slants)) if slants else float("nan"),
        "slant_sd_deg": float(np.nanstd(slants)) if len(slants) > 1 else float("nan"),
        "size_cv": _cv(h[body]),
        "line_spacing": float(np.median(np.diff(centres)) / unit) if len(lines) > 1 else np.nan,
        "baseline_wobble": float(np.median(wobble)) if wobble else float("nan"),
        "line_tilt_deg": tilt,
        "word_gap": float(np.median(word_gaps)) if word_gaps.size else float("nan"),
        "gap_cv": float(np.std(gaps) / np.mean(gaps)) if gaps.size > 3 else float("nan"),
        "stroke_width": float(widths.mean() / unit),
        "stroke_width_cv": float(widths.std() / widths.mean()),
        "ink_darkness": float(np.median(darkness)),
        "ink_darkness_cv": _cv(darkness),
        "connectedness": float(np.mean(w[body]) / unit),
    }
    warnings = []
    if unit < 12:
        warnings.append("Letters are small in this image; move closer for better accuracy.")
    if len(lines) < 2:
        warnings.append("Only one line found, so line spacing cannot be measured.")
    if features["ink_darkness"] < 0.15:
        warnings.append("The ink is faint; use a darker pen or better light.")
    return Analysis(features, mask, lines, unit, int(letters.sum()), warnings)


def overlay(result: Analysis) -> Image.Image:
    """Picture of what was measured: ink, text lines and the slant found."""
    mask = result.ink
    canvas = np.full((*mask.shape, 3), 255, np.uint8)
    for a, b in result.lines:
        canvas[a:b] = (232, 240, 251)
    canvas[mask] = (24, 32, 48)
    slant = np.tan(np.radians(np.nan_to_num(result.features["slant_deg"])))
    for a, b in result.lines:
        cols = np.flatnonzero(mask[a:b].any(axis=0))
        rows = np.arange(a, b)
        for x0 in np.linspace(cols[0], cols[-1], 9):
            xs = (x0 + (b - rows) * slant).astype(int)
            for dx in (0, 1):
                ok = (xs + dx >= 0) & (xs + dx < mask.shape[1])
                canvas[rows[ok], xs[ok] + dx] = (42, 120, 214)
    ys, xs = np.nonzero(mask)
    pad = int(result.letter_height)
    return Image.fromarray(
        canvas[max(ys.min() - pad, 0) : ys.max() + pad, max(xs.min() - pad, 0) : xs.max() + pad]
    )
