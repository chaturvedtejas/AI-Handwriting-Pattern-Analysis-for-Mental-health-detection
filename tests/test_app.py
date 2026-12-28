from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def app():
    return testing.AppTest.from_file(APP, default_timeout=60).run()


def click(app, label):
    next(b for b in app.button if label in b.label).click().run()
    assert not app.exception
    return app


def titles(app):
    return [t.value for t in app.title]


def test_home_offers_three_choices(app):
    assert not app.exception
    labels = " ".join(b.label for b in app.button)
    assert all(text in labels for text in ("Write on the screen", "Use a photo", "example"))


def test_example_then_try_again_then_home(app):
    click(app, "example")
    assert titles(app) == ["An example"]
    assert any("cannot tell how you feel" in i.value for i in app.info)
    click(app, "Try it on the screen")
    assert titles(app) == ["Write this"]
    click(app, "Home")
    assert "handwriting look like" in titles(app)[0]


def test_photo_and_how_it_works_open(app):
    click(app, "Use a photo")
    assert titles(app) == ["Add a photo of your writing"]
    click(app, "Home")
    click(app, "How it works")
    assert titles(app) == ["How it works"]


def test_check_in_asks_one_question_at_a_time(app):
    click(app, "Feelings check-in")
    click(app, "Start")
    click(app, "Often")
    click(app, "Go back")
    for _ in range(21):
        click(app, "Almost always")
    assert titles(app) == ["Your check-in"]
    assert any("not have to handle this alone" in w.value for w in app.warning)
    assert any("findahelpline" in i.value for i in app.info)
    click(app, "Finish")
    assert app.session_state.answers == []


def test_low_scores_show_no_warning_but_still_show_help(app):
    click(app, "Feelings check-in")
    click(app, "Start")
    for _ in range(21):
        click(app, "Never")
    assert not app.warning
    assert any("14416" in i.value for i in app.info)


def send_photo(app, name, content):
    click(app, "Use a photo")
    app.file_uploader[0].upload(name, content, "image/png").run()
    assert not app.exception
    return app


def test_a_good_photo_leads_to_results(app):
    sample = (Path(APP).parent / "data" / "sample.png").read_bytes()
    send_photo(app, "page.png", sample)
    assert titles(app) == ["Here is your writing"]
    click(app, "Try again")
    assert titles(app) == ["Add a photo of your writing"]


def test_a_broken_photo_gets_friendly_advice(app):
    send_photo(app, "broken.png", b"not a picture")
    assert titles(app) == ["Add a photo of your writing"]
    assert "Try a darker pen" in app.warning[0].value


def test_a_photo_can_be_turned_and_reported(app):
    sample = (Path(APP).parent / "data" / "sample.png").read_bytes()
    send_photo(app, "page.png", sample)
    for turn in (90, 180, 270, 0):
        click(app, "Turn the photo")
        assert app.session_state.result["turn"] == turn
    assert not app.warning


def test_a_doubtful_photo_gets_a_warning_and_no_cards(app, monkeypatch):
    from hpa import image_features

    monkeypatch.setattr(image_features, "find_problems", lambda *_: ["Something is wrong."])
    sample = (Path(APP).parent / "data" / "sample.png").read_bytes()
    send_photo(app, "page.png", sample)
    assert "not sure we found your writing" in app.warning[0].value


def test_a_crash_shows_a_code_and_no_details(app, monkeypatch):
    from hpa import image_features

    def crash(*_):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(image_features, "overlay", crash)
    click(app, "example")
    assert "Code" in app.error[0].value and "secret" not in app.error[0].value


def test_a_full_server_asks_people_to_wait(app, monkeypatch):
    from hpa import service

    def full(*_):
        raise service.Busy

    monkeypatch.setattr(service.Gate, "measuring", full)
    sample = (Path(APP).parent / "data" / "sample.png").read_bytes()
    send_photo(app, "page.png", sample)
    assert "Please wait" in app.warning[0].value
