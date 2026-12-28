"""Measure handwriting style from a photo or scan.

Every feature is a ratio, an angle or a coefficient of variation, so it does not
depend on camera distance or image resolution. Pen pressure is *not* reported:
a photograph does not contain it. ``ink_darkness`` is only how dark the ink looks.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

MAX_SIDE = 1600
MIN_SIDE = 100
MAX_PIXELS = 60_000_000  # a small file can unpack to an enormous image
FORMATS = ("JPEG", "PNG")  # only these decoders ever see an upload
MAX_SAMPLES = 20_000  # several minutes of continuous writing on screen
MIN_COMPONENTS = 15

FEATURES: dict[str, str] = {
    "slant_deg": "Letter slant in degrees; positive leans right",
    "slant_sd_deg": "How much slant changes from line to line",
    "size_cv": "Variation in the height of letters and joined letters",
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
    problems: list[str] = field(default_factory=list)
    turn: int = 0
    n_word_gaps: int = 0


def load_gray(source) -> np.ndarray:
    """Load an image as float grayscale in [0, 1], upright and at a bounded size."""
    try:
        image = source if isinstance(source, Image.Image) else Image.open(source, formats=FORMATS)
        if image.width * image.height > MAX_PIXELS:
            raise UnreadableImage("The image has too many pixels.")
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


def paper_and_contrast(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local paper brightness, and darkness relative to it, which cancels shadows."""
    small = gray[::4, ::4]
    paper = ndi.percentile_filter(small, 80, size=15)
    paper = ndi.gaussian_filter(paper, 6)
    zoom = (gray.shape[0] / paper.shape[0], gray.shape[1] / paper.shape[1])
    paper = ndi.zoom(paper, zoom, order=1)[: gray.shape[0], : gray.shape[1]]
    return paper, np.clip(1 - gray / np.maximum(paper, 0.05), 0, 1)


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


def ink_threshold(contrast: np.ndarray) -> np.ndarray:
    """Per-pixel ink threshold: half the strength of nearby ink, but above the paper grain.

    One threshold for the whole page fails when a dark edge outshines faint writing.
    """
    step = 4
    rows, cols = (n // step * step for n in contrast.shape)
    tiles = contrast[:rows, :cols].reshape(rows // step, step, cols // step, step)
    peak = tiles.max(axis=(1, 3))
    nearby = ndi.gaussian_filter(ndi.percentile_filter(peak, 85, size=25), 6)
    # Most of a page is blank, so the middle of the distribution describes the grain.
    grain = np.percentile(contrast, 50) + 4 * np.percentile(contrast, 60)
    level = np.maximum(0.5 * nearby, np.clip(grain, 0.04, 0.12))
    zoom = (contrast.shape[0] / level.shape[0], contrast.shape[1] / level.shape[1])
    return ndi.zoom(level, zoom, order=1)[: contrast.shape[0], : contrast.shape[1]]


def _thresholds(contrast: np.ndarray) -> Iterator:
    """Ink thresholds to try, from the least to the most sensitive to faint writing.

    Each is worked out only when it is asked for, because most photos need just the first.
    """
    candidates = contrast[contrast > 0.04]
    if candidates.size < 100:
        raise UnreadableImage("No ink found. Is the page blank or very faint?")
    page = max(otsu(candidates), 0.07)
    yield page
    faint = candidates[candidates < page]
    if faint.size >= 100:
        yield max(otsu(faint), 0.05)
    yield ink_threshold(contrast)


def _contrast(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if min(gray.shape) < MIN_SIDE:
        raise UnreadableImage("The image is too small to measure.")
    paper, contrast = paper_and_contrast(gray)
    return paper, ndi.gaussian_filter(contrast, 0.7)


def segment_ink(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (ink mask, contrast map) with ruling, specks and background removed."""
    paper, contrast = _contrast(gray)
    problem = None
    for threshold in _thresholds(contrast):
        try:
            return _clean(contrast > threshold, paper), contrast
        except UnreadableImage as error:
            problem = error
    raise problem


def is_sideways(paper: np.ndarray, contrast: np.ndarray) -> bool:
    """Whether text lines run down the photo instead of across it."""
    try:
        mask = _clean(contrast > ink_threshold(contrast), paper)
    except UnreadableImage:
        return False
    return sideways_ratio(mask) > 1.1


def _clean(mask: np.ndarray, paper: np.ndarray) -> np.ndarray:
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

    # Writing sits on paper. Curtains, bags and tables around the page are far darker.
    row = np.array([(b[0].start + b[0].stop) // 2 for b in boxes])
    col = np.array([(b[1].start + b[1].stop) // 2 for b in boxes])
    behind = paper[row, col]
    keep &= behind > 0.5 * np.percentile(behind[letters], 75)
    # Spiral bindings and page edges are much thicker than pen strokes.
    depth = ndi.maximum(ndi.distance_transform_edt(mask), labels, np.arange(1, n + 1))
    keep &= depth <= 2.5 * np.median(depth[letters])
    letters &= keep
    if letters.sum() < MIN_COMPONENTS:
        raise UnreadableImage("Too little handwriting to measure. Write at least two lines.")
    mask = np.concatenate(([False], keep))[labels]

    # Group nearby components, then keep groups holding a fair share of the letters.
    step = max(int(typical // 6), 1)
    coarse = mask[::step, ::step]
    size = 2 * (max(int(typical * 1.5), 3) // step) + 1
    blocks, k = ndi.label(ndi.maximum_filter(coarse, size=size))
    cy, cx = row[letters] // step, col[letters] // step
    cy, cx = np.minimum(cy, blocks.shape[0] - 1), np.minimum(cx, blocks.shape[1] - 1)
    count = np.bincount(blocks[cy, cx], minlength=k + 1)
    count[0] = 0
    good = count >= max(0.25 * count.max(), 1)
    # A short last line can stand apart. Keep small groups close to a large one.
    reach = 2 * (int(4 * typical) // step) + 1
    near = np.unique(blocks[ndi.maximum_filter(good[blocks], size=reach)])
    good[near] |= count[near] >= 4
    good[0] = False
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


def _line_pitch(profile: np.ndarray, letter_height: float) -> float:
    """Distance between text lines, from how the row profile repeats."""
    wave = ndi.gaussian_filter1d(profile, 0.15 * letter_height)
    wave = wave - wave.mean()
    low, high = int(0.9 * letter_height), int(min(6 * letter_height, len(wave) - 1))
    if high - low < 5:
        return 2 * letter_height
    match = np.correlate(wave, wave, "full")[len(wave) - 1 :]
    match = match / max(match[0], 1e-9)
    lags = np.arange(low + 1, high)
    peak = lags[(match[lags] >= match[lags - 1]) & (match[lags] >= match[lags + 1])]
    peak = peak[match[peak] > 0.15]
    if peak.size == 0:
        return 2 * letter_height
    # Multiples of the pitch match too, so take the shortest that is nearly as good.
    return float(peak[match[peak] >= 0.7 * match[peak].max()][0])


def find_lines(mask: np.ndarray, letter_height: float) -> list[tuple[int, int]]:
    """Split a deskewed page into text lines at valleys of the row profile."""
    profile = mask.sum(axis=1).astype(float)
    pitch = _line_pitch(profile, letter_height)
    profile = ndi.gaussian_filter1d(profile, min(0.18 * pitch, 0.4 * letter_height))
    window = max(int(0.45 * pitch), 3)
    peaks = np.flatnonzero(
        (profile == ndi.maximum_filter1d(profile, 2 * window + 1))
        & (profile > 0.12 * profile.max())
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


def _main_lines(lines: list[tuple[int, int]], centres: np.ndarray) -> list[tuple[int, int]]:
    """Drop lines far from the main text, such as a logo at the foot of the page."""
    count = [int(((centres >= a) & (centres < b)).sum()) for a, b in lines]
    lines = [line for line, n in zip(lines, count, strict=True) if n >= 2]
    count = [n for n in count if n >= 2]
    if len(lines) < 3:
        return lines
    middle = np.array([(a + b) / 2 for a, b in lines])
    limit = 2.2 * np.median(np.diff(middle))
    first = last = int(np.argmax(count))
    while first > 0 and middle[first] - middle[first - 1] <= limit:
        first -= 1
    while last < len(lines) - 1 and middle[last + 1] - middle[last] <= limit:
        last += 1
    return lines[first : last + 1]


def _cv(values) -> float:
    """Robust coefficient of variation (IQR based)."""
    values = np.asarray(values, float)
    if values.size < 3:
        return float("nan")
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return float((q3 - q1) / 1.349 / q2) if q2 else float("nan")


def _line_modulation(y: np.ndarray, x: np.ndarray, unit: float) -> float:
    """How strongly points gather into rows, allowing for a tilted page."""
    best = 0.0
    for angle in np.arange(-12, 12.1, 2):
        r = y + x * np.tan(np.radians(angle))
        low, high = np.percentile(r, [2, 98])
        r = r[(r >= low) & (r <= high)] - low
        profile = np.bincount(r.astype(int)).astype(float)
        profile = ndi.gaussian_filter1d(profile, 0.4 * unit)
        best = max(best, float(profile.std() / profile.mean()))
    return best


def line_strengths(mask: np.ndarray) -> tuple[float, float]:
    """How clearly the ink forms (rows, columns)."""
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    size = [max(b[0].stop - b[0].start, b[1].stop - b[1].start) for b in ndi.find_objects(labels)]
    unit = float(np.median([s for s in size if s >= 6] or [6]))
    y, x = np.nonzero(mask)
    if y.size > 30_000:
        pick = np.random.default_rng(0).choice(y.size, 30_000, replace=False)
        y, x = y[pick], x[pick]
    return _line_modulation(y, x, unit), _line_modulation(x, y, unit)


def sideways_ratio(mask: np.ndarray) -> float:
    """Above 1 when the writing forms columns more clearly than rows."""
    rows, columns = line_strengths(mask)
    return columns / rows


def _keep_text_runs(mask: np.ndarray, unit: float) -> np.ndarray:
    """Drop ink with no neighbours to its side, such as bindings and margin lines."""
    reach = 2 * int(1.2 * unit) + 1
    joined = ndi.maximum_filter1d(mask, reach, axis=1)
    labels, n = ndi.label(joined)
    boxes = ndi.find_objects(labels)
    wide = [b[1].stop - b[1].start - reach >= 2.5 * unit for b in boxes]
    flat = [b[1].stop - b[1].start >= 0.8 * (b[0].stop - b[0].start) for b in boxes]
    keep = np.concatenate(([False], np.array(wide, bool) & np.array(flat, bool)))
    return mask & keep[labels]


def analyse(source, turn: int | None = None) -> Analysis:
    """Measure all features. Raises UnreadableImage when there is too little writing.

    ``turn`` is the anticlockwise rotation in degrees (0, 90, 180, 270) that makes the
    page upright; None detects sideways pages. An upside-down page is not detected, but a
    half turn leaves every feature except ``baseline_wobble`` essentially unchanged.
    """
    gray = source if isinstance(source, np.ndarray) else load_gray(source)
    paper, contrast = _contrast(gray)
    if turn is None:
        turn = 90 if is_sideways(paper, contrast) else 0
    paper, contrast = np.rot90(paper, turn // 90), np.rot90(contrast, turn // 90)

    # The page-wide threshold is right for most photos. When its result is implausible,
    # a dark edge has usually drowned out the writing, so look again for fainter ink.
    best, problem = None, None
    for threshold in _thresholds(contrast):
        try:
            result = _measure(_clean(contrast > threshold, paper), contrast, MIN_COMPONENTS)
        except UnreadableImage as error:
            problem = problem or error
            continue
        if best is None or len(result.problems) < len(best.problems):
            best = result
        if not best.problems:
            break
    if best is None:
        raise problem
    best.turn = turn
    if turn:
        best.warnings.append("The photo looked sideways, so it was turned before measuring.")
    return best


def find_problems(features: dict[str, float], lines: list[tuple[int, int]]) -> list[str]:
    """Signs that something other than handwriting was measured.

    The limits describe what is physically plausible on a page. They were not chosen
    using any label.
    """
    problems = []
    if len(lines) < 2:
        problems.append("Fewer than two lines of writing were found.")
    elif len(lines) > 2:
        step = np.diff([(a + b) / 2 for a, b in lines])
        if step.max() > 2 * step.min():
            problems.append("The lines found are very unevenly spaced.")
    if features["line_spacing"] > 7:
        problems.append("The lines found are implausibly far apart.")
    if features["baseline_wobble"] > 0.8:
        problems.append("The letters found do not sit on lines.")
    if features["word_gap"] > 3:
        problems.append("The gaps between words are implausibly wide.")
    return problems


def analyse_strokes(samples, scale: float = 3.0) -> Analysis:
    """Measure writing captured on screen. ``samples`` uses ``pen_dynamics.COLUMNS``.

    The strokes are drawn as clean ink, so ink darkness and stroke width describe
    the drawing, not the writer, and should not be reported.
    """
    data = np.asarray(samples, float)
    if data.ndim != 2 or len(data) < 20:
        raise UnreadableImage("Too little writing to measure. Write a few words.")
    # These numbers come from a browser, so nothing about them can be taken for granted.
    if data.shape[1] < 4 or len(data) > MAX_SAMPLES or not np.isfinite(data[:, :4]).all():
        raise UnreadableImage("The writing could not be read.")
    xy = data[:, :2] * scale
    xy = xy - xy.min(axis=0) + 20
    if xy.max() > 4 * MAX_SIDE:
        raise UnreadableImage("The writing could not be read.")
    width, height = np.ceil(xy.max(axis=0) + 20).astype(int)
    page = Image.new("L", (int(width), int(height)), 0)
    draw = ImageDraw.Draw(page)
    down = data[:, 3] > 0
    for a, b, joined in zip(xy[:-1], xy[1:], down[:-1] & down[1:], strict=True):
        if joined:
            draw.line((*a, *b), fill=255, width=6)
    mask = np.asarray(page) > 0
    return _measure(mask, mask.astype(np.float32), 4)


def _heights(mask: np.ndarray) -> np.ndarray:
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    heights = np.array([b[0].stop - b[0].start for b in ndi.find_objects(labels)])
    return heights[heights >= 6]


def _gaps(line: np.ndarray, slant: float) -> np.ndarray:
    """Blank widths along a line, after undoing the slant so letters do not overhang."""
    y, x = np.nonzero(line)
    upright = np.round(x + y * np.tan(np.radians(np.nan_to_num(slant)))).astype(int)
    step = np.diff(np.unique(upright))
    return step[step > 1] - 1


def word_gap_cut(gaps: np.ndarray) -> float:
    """The gap, in letter heights, that best separates letter gaps from word gaps.

    Otsu's criterion on the page's own gaps, kept within a plausible range.
    """
    if gaps.size < 4:
        return 0.45
    g = np.sort(np.minimum(gaps, 2))
    n = np.arange(1, g.size)
    below = np.cumsum(g)[:-1] / n
    above = (g.sum() - np.cumsum(g)[:-1]) / (g.size - n)
    k = int(np.argmax(n * (g.size - n) * (above - below) ** 2))
    return float(np.clip((g[k] + g[k + 1]) / 2, 0.3, 1.2))


def _measure(mask: np.ndarray, contrast: np.ndarray, minimum: int) -> Analysis:
    tilt = estimate_tilt(mask)
    if abs(tilt) > 0.3:
        turned = ndi.rotate(mask.astype(np.float32), -tilt, order=1, reshape=True) > 0.5
        contrast = ndi.rotate(contrast, -tilt, order=1, reshape=True)
        mask = turned

    if minimum == MIN_COMPONENTS:  # a photo, which can contain more than writing
        heights = _heights(mask)
        if heights.size:
            mask = _keep_text_runs(mask, float(np.median(heights)))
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

    centre = (top + bottom) / 2
    lines = _main_lines(find_lines(mask, unit), centre[body])
    if not lines:
        raise UnreadableImage("No lines of writing found.")
    outside = np.ones(mask.shape[0], bool)
    for a, b in lines:
        outside[a:b] = False
    mask = mask & ~outside[:, None]
    slants, wobble, gaps = [], [], []
    for a, b in lines:
        slants.append(estimate_slant(mask[a:b]))
        gaps.extend(_gaps(mask[a:b], slants[-1]) / unit)
        on_line = np.flatnonzero(body & (centre >= a) & (centre < b))
        if on_line.size < 4:
            continue
        x = (left[on_line] + right[on_line]) / 2
        foot = bottom[on_line].astype(float)
        fit = np.polyfit(x, foot, 1)
        residual = foot - np.polyval(fit, x)
        wobble.append(np.median(np.abs(residual)) * 1.4826 / unit)

    centres = [(a + b) / 2 for a, b in lines]
    gaps = np.array(gaps)
    word_gaps = gaps[gaps > word_gap_cut(gaps)]

    # Across a stroke of width w the mean distance to its edge is w / 4. Averaging over
    # all ink is steadier than reading the width at the centre line.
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
        "stroke_width": float(4 * depth[mask].mean() / unit),
        "stroke_width_cv": float(widths.std() / widths.mean()),
        "ink_darkness": float(np.median(darkness)),
        "ink_darkness_cv": _cv(darkness),
        "connectedness": float(np.mean(w[body]) / unit),
    }
    problems = find_problems(features, lines) if minimum == MIN_COMPONENTS else []
    warnings = []
    if unit < 12:
        warnings.append("Letters are small in this image; move closer for better accuracy.")
    if len(lines) < 2:
        warnings.append("Only one line found, so line spacing cannot be measured.")
    if features["ink_darkness"] < 0.15:
        warnings.append("The ink is faint; use a darker pen or better light.")
    return Analysis(
        features,
        mask,
        lines,
        unit,
        int(letters.sum()),
        warnings,
        problems,
        n_word_gaps=int(word_gaps.size),
    )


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
