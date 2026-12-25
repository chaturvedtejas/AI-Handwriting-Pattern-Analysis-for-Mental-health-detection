"""Draw the demo page. It is synthetic, so no real person's writing is published."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LINES = [
    "Every page of handwriting",
    "has a shape you can measure:",
    "slant, spacing and rhythm,",
    "line after line, by hand.",
]


def main(font_path: str, out: str = "data/sample.png") -> None:
    rng = np.random.default_rng(4)
    font = ImageFont.truetype(font_path, 64)
    page = Image.new("L", (1100, 620), 0)
    draw = ImageDraw.Draw(page)
    for i, line in enumerate(LINES):
        x = 90.0
        for char in line:
            draw.text((x, 80 + i * 118 + rng.normal(0, 2.5)), char, font=font, fill=255)
            x += draw.textlength(char, font=font) + rng.normal(0.5, 1.2)
    ink = np.asarray(page, float) / 255
    # Uneven light and paper grain, like a phone photo.
    light = np.linspace(238, 190, 1100)[None, :] + rng.normal(0, 2, ink.shape)
    photo = light * (1 - 0.72 * ink)
    Image.fromarray(photo.clip(0, 255).astype(np.uint8)).save(Path(out), optimize=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
