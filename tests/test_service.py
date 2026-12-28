import io
import json
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from hpa import image_features, service
from hpa.image_features import MAX_SAMPLES, UnreadableImage, analyse_strokes, load_gray


@pytest.fixture
def lines(monkeypatch):
    """Everything written to the log during a test, parsed."""
    out = io.StringIO()
    monkeypatch.setattr(service.LOG, "handlers", [])
    monkeypatch.setattr("sys.stderr", out)
    service.set_up_logging()
    service.set_up_logging()  # a second call must not double the lines
    return lambda: [json.loads(line) for line in out.getvalue().splitlines()]


def test_work_is_logged_with_its_time_and_outcome(lines):
    with service.Gate().measuring("photo") as fields:
        fields["outcome"] = "ok"
    (line,) = lines()
    assert (line["event"], line["kind"], line["outcome"]) == ("measured", "photo", "ok")
    assert line["took_ms"] >= 0


def test_errors_are_logged_without_their_message(lines):
    try:
        raise RuntimeError("private words from a user")
    except RuntimeError:
        code = service.log_error()
    (line,) = lines()
    assert line["code"] == code and line["error"] == "RuntimeError"
    assert "private" not in json.dumps(line)


def test_gate_turns_people_away_when_full_and_recovers(lines):
    gate = service.Gate(at_once=1, wait=0.05)
    inside, leave = threading.Event(), threading.Event()

    def hold():
        with gate.measuring("photo"):
            inside.set()
            leave.wait(5)

    worker = threading.Thread(target=hold)
    worker.start()
    assert inside.wait(5)
    with pytest.raises(service.Busy), gate.measuring("photo"):
        pass
    leave.set()
    worker.join()
    with pytest.raises(KeyError), gate.measuring("photo"):
        raise KeyError  # a crash must give the slot back
    with gate.measuring("photo"):
        pass


def picture(fmt, size=(200, 200)):
    data = io.BytesIO()
    Image.new("L", size, 255).save(data, fmt)
    data.seek(0)
    return data


def test_only_expected_image_formats_are_opened():
    assert load_gray(picture("PNG")).shape == (200, 200)
    for fmt in ("GIF", "TIFF", "BMP"):
        with pytest.raises(UnreadableImage):
            load_gray(picture(fmt))


def test_images_that_unpack_too_large_are_refused(monkeypatch):
    monkeypatch.setattr(image_features, "MAX_PIXELS", 10_000)
    with pytest.raises(UnreadableImage, match="too many pixels"):
        load_gray(picture("PNG"))


@pytest.mark.parametrize("bad", ["huge", "nan", "narrow", "long"])
def test_hostile_strokes_are_refused(bad):
    data = np.tile([10.0, 10.0, 0.0, 1.0], (50, 1))
    data[:, 0] = np.arange(50)
    if bad == "huge":
        data[-1, 0] = 1e9
    elif bad == "nan":
        data[3, 1] = np.nan
    elif bad == "narrow":
        data = data[:, :3]
    else:
        data = np.tile(data, (MAX_SAMPLES // 50 + 1, 1))
    with pytest.raises(UnreadableImage):
        analyse_strokes(data)


def test_vulnerable_pillow_feature_is_never_used():
    """CI ignores GHSA-rr9w-vmjp-9cg9 for as long as this holds."""
    root = Path(__file__).parents[1]
    code = [root / "app.py", *(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]
    assert not [p.name for p in code if "ImageMath" in p.read_text(encoding="utf-8")]
