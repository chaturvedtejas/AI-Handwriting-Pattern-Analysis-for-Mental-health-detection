"""Streamlit app. Run with: streamlit run app.py

One question per screen. ``st.session_state.page`` says which screen is showing.
"""

import html
import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from hpa import dass21, explain, image_features, pen_dynamics  # noqa: E402
from hpa.canvas import writing_canvas  # noqa: E402

BLUE, INK, MUTED, GRID = "#2a78d6", "#0b0b0b", "#6b6a65", "#e1e0d9"
STYLE = """
<style>
.block-container { max-width: 760px; padding-top: 3.5rem; }
.stMarkdown p, .stMarkdown li { font-size: 1.15rem; }
.stButton button, .stFormSubmitButton button { min-height: 60px; border-radius: 16px; }
.stButton button p { font-size: 1.2rem; font-weight: 600; }
.st-key-home button { min-height: 84px; }
.st-key-home button p { font-size: 1.4rem; }
.st-key-footer button { min-height: 44px; }
.st-key-footer button p { font-size: 1rem; font-weight: 400; }
.card { background: #fff; border: 1px solid #e1e0d9; border-radius: 16px;
  padding: 18px 22px; margin-bottom: 14px; color: #0b0b0b; font-family: inherit; }
.card .name { color: #52514e; font-size: 1rem; }
.card .answer { font-size: 1.35rem; font-weight: 600; margin: 2px 0 16px; }
.card .track { position: relative; height: 8px; border-radius: 4px; background: #e1e0d9; }
.card .dot { position: absolute; top: -8px; width: 24px; height: 24px; margin-left: -12px;
  border-radius: 50%; background: #2a78d6; border: 3px solid #fff; box-shadow: 0 0 0 1px #2a78d6; }
.card .ends { display: flex; justify-content: space-between; color: #52514e; font-size: 1rem;
  margin-top: 14px; }
.card .note { color: #52514e; font-size: 1rem; margin-top: 8px; }
</style>
"""

st.set_page_config(page_title="My Handwriting", page_icon="✏️", layout="centered")


@st.cache_data
def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / name)


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((ROOT / "data" / name).read_text())


def style(chart: alt.Chart) -> alt.Chart:
    return chart.configure_view(stroke=None).configure_axis(
        labelColor=MUTED,
        titleColor=MUTED,
        gridColor=GRID,
        domain=False,
        ticks=False,
        labelFontSize=13,
        titleFontSize=13,
        titleFontWeight="normal",
        labelLimit=400,
    )


def go(page: str, **state) -> None:
    """Button callback: show another screen."""
    st.session_state.update(page=page, **state)


def new_try(page: str) -> None:
    """Open an input screen with an empty canvas and uploader."""
    st.session_state.attempt = st.session_state.get("attempt", 0) + 1
    go(page, result=None)


def show_card(card: explain.Card) -> None:
    note = f'<div class="note">{html.escape(card.note)}</div>' if card.note else ""
    st.html(
        f'<div class="card"><div class="name">{html.escape(card.title)}</div>'
        f'<div class="answer">{html.escape(card.answer)}</div>'
        f'<div class="track"><div class="dot" style="left:{card.position:.0f}%"></div></div>'
        f'<div class="ends"><span>{html.escape(card.low)}</span>'
        f"<span>{html.escape(card.high)}</span></div>{note}</div>"
    )


def home() -> None:
    st.title("What does your handwriting look like?")
    st.write("Write something. We will show you how your letters lean, line up and fit together.")
    with st.container(key="home"):
        st.button(
            "✏️ Write on the screen",
            on_click=new_try,
            args=["write"],
            type="primary",
            width="stretch",
        )
        st.button("📷 Use a photo", on_click=new_try, args=["photo"], width="stretch")
        st.button(
            "👀 Show me an example",
            on_click=go,
            args=["result"],
            kwargs={"result": {"kind": "example"}},
            width="stretch",
        )


def write() -> None:
    st.title("Write this")
    st.markdown("## “The happy dog ran to the park.”")
    samples = writing_canvas(f"pad_{st.session_state.get('attempt', 0)}")
    if samples:
        try:
            shape = image_features.analyse_strokes(samples)
        except ValueError:
            st.warning(
                "That was a bit too short to measure. Write a few more words, then tap "
                "**See my results** again."
            )
            return
        go("result", result={"kind": "screen", "samples": samples, "shape": shape})
        st.rerun()


def photo() -> None:
    st.title("Add a photo of your writing")
    st.write(
        "Write two or more lines on plain paper. Take the photo from straight above, in good light."
    )
    upload = st.file_uploader(
        "Choose or take a photo",
        type=["png", "jpg", "jpeg"],
        key=f"photo_{st.session_state.get('attempt', 0)}",
    )
    st.caption("Your photo is measured and then forgotten. It is not saved.")
    if upload:
        try:
            with st.spinner("Looking at your writing"):
                shape = image_features.analyse(upload)
        except image_features.UnreadableImage:
            st.warning(
                "We could not find enough writing in that photo. Try a darker pen, more "
                "light, and move closer so the writing fills the picture."
            )
            return
        go("result", result={"kind": "photo", "shape": shape})
        st.rerun()


@st.cache_data
def example() -> image_features.Analysis:
    return image_features.analyse(ROOT / "data" / "sample.png")


def result() -> None:
    found = st.session_state.get("result")
    if not found:
        home()
        return
    kind = found["kind"]
    shape = example() if kind == "example" else found["shape"]
    st.title("An example" if kind == "example" else "Here is your writing")
    if kind == "example":
        st.write("A computer drew this page. Now try it with your own writing!")
    st.image(image_features.overlay(shape), width="stretch")
    st.caption("The blue marks show which way the letters lean.")

    pen = None
    if kind == "screen":
        try:
            samples = np.array(found["samples"], float)
            pen = pen_dynamics.extract(samples, max_pressure=1.0)
        except ValueError:
            pass
        for card in explain.screen_cards(shape.features):
            show_card(card)
    else:
        reference = load_table("features.csv").query("readable")
        for card in explain.photo_cards(shape.features, reference):
            show_card(card)
    if pen:
        strokes = int(((samples[1:, 3] == 0) & (samples[:-1, 3] > 0)).sum())
        facts = explain.pen_facts(pen, strokes)
        for column, (text, number) in zip(st.columns(3), facts, strict=True):
            column.metric(text, number)

    st.info("This shows how you write. It cannot tell how you feel or what kind of person you are.")
    st.button(
        "✏️ Try it on the screen" if kind == "example" else "🔁 Try again",
        type="primary",
        on_click=new_try,
        args=["photo" if kind == "photo" else "write"],
        width="stretch",
    )
    with st.expander("See all the numbers"):
        numbers(shape, pen, kind == "screen")


def numbers(shape: image_features.Analysis, pen: dict | None, screen: bool) -> None:
    names = ["slant_deg", "line_tilt_deg"] if screen else list(image_features.FEATURES)
    rows = [(image_features.FEATURES[n], shape.features[n]) for n in names]
    rows += [(pen_dynamics.FEATURES[n], v) for n, v in (pen or {}).items()]
    st.dataframe(
        pd.DataFrame(
            [(t, f"{v:.2f}" if np.isfinite(v) else "not available") for t, v in rows],
            columns=["Measure", "Value"],
        ),
        hide_index=True,
        width="stretch",
    )


CHOICES = ("Never", "Sometimes", "Often", "Almost always")


def feelings() -> None:
    answers = st.session_state.setdefault("answers", [])
    if not st.session_state.get("feelings_started"):
        st.title("Feelings check-in")
        st.write(
            "This is for **adults and older teenagers**. If you are younger and something is "
            "bothering you, please talk to a parent, a teacher or another adult you trust."
        )
        st.write(
            "There are 21 short questions about the past week. It uses the DASS-21, a "
            "questionnaire about low mood, anxiety and stress. It is not a diagnosis, and "
            "your answers are not saved."
        )
        st.button(
            "Start",
            type="primary",
            width="stretch",
            on_click=go,
            args=["feelings"],
            kwargs={"feelings_started": True, "answers": []},
        )
        return
    if len(answers) < 21:
        i = len(answers)
        st.progress(i / 21, text=f"Question {i + 1} of 21")
        st.markdown(f"## {dass21.ITEMS[i]}")
        st.write("In the past week, how often was this true for you?")
        for value, label in enumerate(CHOICES):
            st.button(
                label,
                key=f"q{i}_{value}",
                width="stretch",
                on_click=go,
                args=["feelings"],
                kwargs={"answers": [*answers, value]},
            )
        if i:
            st.button(
                "← Go back one question",
                key=f"back{i}",
                type="tertiary",
                on_click=go,
                args=["feelings"],
                kwargs={"answers": answers[:-1]},
            )
        return
    st.title("Your check-in")
    scores = dass21.score(answers)
    names = {"depression": "Low mood (depression)", "anxiety": "Anxiety", "stress": "Stress"}
    for name, value in scores.items():
        show_card(
            explain.Card(
                names[name],
                value.band,
                "Lower",
                "Higher",
                float(np.clip(100 * value.score / dass21.MAX_SCORE, 3, 97)),
                f"Score {value.score} out of {dass21.MAX_SCORE}",
            )
        )
    if dass21.needs_support_message(scores):
        st.warning(
            "At least one score is high. You do not have to handle this alone. Please talk "
            "to a doctor, a counsellor or someone you trust."
        )
    st.info(
        "If you might hurt yourself, call your local emergency number now. In India, "
        "Tele-MANAS is free at any hour on **14416**. For other countries, see "
        "[findahelpline.com](https://findahelpline.com)."
    )
    st.caption(
        "DASS-21, Lovibond & Lovibond (1995). This measures the past week. It does not "
        "diagnose anything."
    )
    st.button(
        "Finish and clear my answers",
        type="primary",
        width="stretch",
        on_click=go,
        args=["home"],
        kwargs={"answers": [], "feelings_started": False},
    )


def how() -> None:
    st.title("How it works")
    st.markdown(
        "1. **Clean the picture.** We remove shadows and the lines printed on the paper.\n"
        "2. **Find the writing.** We find each line and each letter.\n"
        "3. **Measure it.** We measure the lean, the lines, the sizes and the gaps.\n"
        "4. **Compare it.** For photos, we compare with pages written by other people."
    )
    st.write(
        "Some websites say handwriting can show if a person is sad or stressed. We tested "
        "that idea with 248 photos. **We found no good evidence for it**, so this app never "
        "guesses how you feel from your writing."
    )
    with st.expander("For grown-ups and engineers: see the test"):
        evidence()


def evidence() -> None:
    audit, check = load_json("audit.json"), load_json("validation.json")
    st.subheader("Can these photos predict mental health? Nothing here supports that.")
    st.write(
        "The project's first version reported mental-health percentages. This audit asks "
        "whether its labels carry any signal. Each score is compared with the same model "
        "trained on shuffled labels."
    )
    names = {"label_set_a": "Label file A", "label_set_b": "Label file B"}
    kinds = {"logistic": "logistic", "logistic_no_ink": "logistic without ink", "forest": "forest"}
    rows = [
        {"Test": f"{names[k]}, {text}", **v[m]}
        for k, v in audit["labels"].items()
        for m, text in kinds.items()
    ]
    control = audit["positive_control"]
    rows.append({"Test": f"Control: {control['shear_deg']:.0f}° slant added", **control})
    data = pd.DataFrame(rows)
    data["times_chance"] = data.balanced_accuracy / data.chance
    data["shuffled"] = data.null_95 / data.chance
    y = alt.Y("Test:N", sort=None, title=None)
    x = alt.X(
        "times_chance:Q",
        title="Balanced accuracy, as a multiple of guessing",
        scale=alt.Scale(domain=[0, 2]),
        axis=alt.Axis(values=[0, 0.5, 1, 1.5, 2]),
    )
    tip = [
        "Test",
        alt.Tooltip("balanced_accuracy", format=".1%", title="Balanced accuracy"),
        alt.Tooltip("chance", format=".0%", title="Guessing"),
        alt.Tooltip("null_95", format=".1%", title="Shuffled labels, 95th percentile"),
        alt.Tooltip("p_value", format=".3f", title="p"),
    ]
    bars = (
        alt.Chart(data)
        .mark_bar(color=BLUE, height=16, cornerRadiusEnd=4)
        .encode(y=y, x=x, tooltip=tip)
    )
    ticks = (
        alt.Chart(data)
        .mark_tick(color=INK, thickness=2, height=26)
        .encode(y=y, x="shuffled:Q", tooltip=tip)
    )
    labels = (
        alt.Chart(data)
        .mark_text(align="left", dx=12, color=INK, fontSize=13)
        .encode(y=y, x=alt.X("edge:Q"), text=alt.Text("balanced_accuracy:Q", format=".0%"))
        .transform_calculate(edge="max(datum.times_chance, datum.shuffled)")
    )
    st.altair_chart(style((bars + ticks + labels).properties(height=310)), width="stretch")
    st.caption(
        "Black tick: 95% of shuffled-label runs score below it. A real effect must pass "
        "the tick. The control shows the method does find an effect that exists."
    )
    st.write(
        "One test passes: logistic regression on file A. It stops passing when the two ink "
        "darkness features are removed. Those depend on lighting and camera, so a "
        "likely explanation is how the photos were taken, not how people wrote."
    )
    a, b, c = st.columns(3)
    a.metric(
        "Label agreement",
        f"κ = {audit['agreement']['kappa']:.2f}",
        help="Between the two label files. 0 is chance, 1 is perfect.",
    )
    b.metric(
        "Training score",
        f"{audit['labels']['label_set_b']['forest_training_accuracy']:.0%}",
        help="Forest on the pages it learned from. On unseen pages the same model scores "
        f"{audit['labels']['label_set_b']['forest']['balanced_accuracy']:.0%}.",
    )
    c.metric(
        "Slant error",
        f"{check['slant_median_abs_error_deg']:.1f}°",
        help=f"Median over {check['pages']} real pages sheared by 5° and 10° each way.",
    )


PAGES = {
    "home": home,
    "write": write,
    "photo": photo,
    "result": result,
    "feelings": feelings,
    "how": how,
}

st.html(STYLE)
page = st.session_state.get("page", "home")
if page != "home":
    st.button("← Home", on_click=go, args=["home"], type="tertiary")
PAGES[page]()
if page in ("home", "result"):
    with st.container(key="footer"):
        st.divider()
        a, b = st.columns(2)
        a.button("How it works", on_click=go, args=["how"], width="stretch")
        b.button(
            "Feelings check-in (older teens and adults)",
            on_click=go,
            args=["feelings"],
            width="stretch",
        )
