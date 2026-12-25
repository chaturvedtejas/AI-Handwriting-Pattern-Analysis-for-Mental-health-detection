"""A writing canvas for Streamlit that records pen position, time and pressure."""

from __future__ import annotations

import streamlit as st

HTML = """
<div class="pad">
  <canvas aria-label="Writing area. Use a pen, finger or mouse."></canvas>
  <div class="row">
    <span class="status" role="status">Write with your finger, pen or mouse</span>
    <button class="clear" type="button">Start again</button>
    <button class="done" type="button">See my results</button>
  </div>
</div>
"""

CSS = """
.pad { font-family: var(--st-font); }
canvas { width: 100%; height: 300px; display: block; touch-action: none; cursor: crosshair;
  background-color: #fff;
  background-image: linear-gradient(#d5e3f5, #d5e3f5), linear-gradient(#d5e3f5, #d5e3f5);
  background-position: 0 42%, 0 84%; background-size: 100% 2px; background-repeat: no-repeat;
  border: 2px solid #c3c2b7; border-radius: 16px; }
.row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-top: 14px; }
.status { flex: 1 1 100%; color: #52514e; font-size: 16px; }
button { font: inherit; font-size: 18px; font-weight: 600; padding: 14px 10px; flex: 1;
  white-space: nowrap;
  min-height: 60px; border-radius: 16px; cursor: pointer;
  border: 1px solid #c3c2b7; background: #fff; color: #0b0b0b; }
button.done { background: #2a78d6; border-color: #2a78d6; color: #fff; }
button:focus-visible { outline: 2px solid #0b0b0b; outline-offset: 2px; }
"""

JS = """
export default function ({ parentElement, setStateValue }) {
  const canvas = parentElement.querySelector("canvas");
  if (canvas.dataset.ready) return;  // called again on every rerun: keep what was written
  canvas.dataset.ready = "1";
  const status = parentElement.querySelector(".status");
  const ctx = canvas.getContext("2d");
  let samples = [], active = null, start = 0;

  // Runs again when a hidden tab opens or the window changes size.
  function redraw() {
    const box = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    if (!box.width) return;
    canvas.width = box.width * dpr; canvas.height = box.height * dpr;
    ctx.scale(dpr, dpr);
    ctx.lineCap = "round"; ctx.strokeStyle = "#182030";
    for (let i = 1; i < samples.length; i++) segment(samples[i - 1], samples[i]);
  }
  function segment(a, b) {
    if (!a || !a[3] || !b[3]) return;
    ctx.lineWidth = 1.2 + 2.4 * (b[6] || 0.5);
    ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  }
  function reset() {
    samples = [];
    status.textContent = "Write with your finger, pen or mouse";
    redraw();
  }
  function add(e, down) {
    const box = canvas.getBoundingClientRect();
    if (!samples.length) start = e.timeStamp;
    samples.push([e.clientX - box.left, e.clientY - box.top, e.timeStamp - start, down, 0, 0,
      down ? e.pressure : 0]);
    segment(samples[samples.length - 2], samples[samples.length - 1]);
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (active !== null) return;
    active = e.pointerId;
    try { canvas.setPointerCapture(active); } catch (_) {}
    add(e, 1);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (e.pointerId !== active) return;
    const events = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
    (events.length ? events : [e]).forEach((p) => add(p, 1));
  });
  const lift = (e) => {
    if (e.pointerId !== active) return;
    active = null; add(e, 0);
    status.textContent = "Nice! Keep going, or tap See my results.";
  };
  canvas.addEventListener("pointerup", lift);
  canvas.addEventListener("pointercancel", lift);
  parentElement.querySelector(".clear").onclick = () => {
    reset(); setStateValue("samples", null);
  };
  parentElement.querySelector(".done").onclick = () => setStateValue("samples", samples.slice());
  new ResizeObserver(redraw).observe(canvas);
}
"""

_component = st.components.v2.component("hpa_canvas", html=HTML, css=CSS, js=JS)


def writing_canvas(key: str) -> list | None:
    """Show the canvas. Returns rows laid out as ``pen_dynamics.COLUMNS`` when submitted."""
    result = _component(key=key, on_samples_change=lambda: None)
    return result.samples
