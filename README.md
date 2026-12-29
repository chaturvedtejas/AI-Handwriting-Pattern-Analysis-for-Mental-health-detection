# Handwriting Pattern Analysis for Mental Health Research

[![CI](https://github.com/chaturvedtejas/AI-Handwriting-Pattern-Analysis-for-Mental-health-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/chaturvedtejas/AI-Handwriting-Pattern-Analysis-for-Mental-health-detection/actions/workflows/ci.yml)

Can a photo of someone's handwriting reveal depression, anxiety or stress? This project measures
handwriting from photos and live pen strokes, explains it in words a child can read, and tests the
question properly.

**This data cannot show that it can.** An earlier version of this project reported mental-health
percentages. When I audited it, the photos turned out to come from a text-recognition dataset, one
label file was a copy of a file named "random labels", and no model beat guessing reliably. The audit is
the most useful thing here.

![The app describing a page of handwriting](docs/app.png)

## Try the app

**[Open the live app](https://handwritingpatternanalysis.streamlit.app/)**. If it is asleep, wake it with the button and wait
a moment.

1. Write on the screen, use a photo, or look at an example.
2. Read what your writing looks like: its lean, its lines, its letter sizes and its gaps.
3. That is all. Uploads and answers are not saved.

It works on phones. A separate check-in for adults and older teenagers uses the DASS-21
questionnaire, one question at a time, and always shows where to find help.

## What the audit found

237 photos that passed a quality check, 5 models, 2 label files, 5-fold cross-validation and 500
label shuffles per test. Guessing scores 25% on the four classes.

| Test | Balanced accuracy | p | p, corrected for 10 tests |
|---|---|---|---|
| Label file A, best of 5 models | 31.5% | 0.04 | 0.36 |
| Label file B (random), best of 5 models | 28.7% | 0.12 | 1.0 |
| Control: detect an added 8° slant (guessing = 50%) | **65.5%** | 0.002 | |

- **The labels do not describe the writers.** File B is identical to a file named
  `hpa_random_labels_metadata.csv`, and no record was found of where file A came from. The two agree
  on 22.5% of pages, which is chance (Cohen's κ = −0.03).
- **Training accuracy hides this.** A random forest scores 96% on the file A pages it was trained on
  and 27% on pages it has not seen.
- **The method can find a real effect**, as the control shows. Small effects would be missed.
- **One loose end:** ink darkness alone is weakly linked to file A (33.6%, p = 0.004, exploratory). It
  may be luck. It says nothing about mental health, because nobody assessed the writers.
- **Correction:** version 1.0 reported one test above chance and blamed lighting. With better
  measurement that test no longer passes, and the lighting explanation has no support.

The [research notes](docs/research.md) cover the dataset, method, full results and limits.

## What it does

| Part | Detail |
|---|---|
| **Photo measurement** | 13 features such as slant, spacing and baseline. Handles shadows, ruled paper, clutter and sideways photos, and flags results that look wrong. |
| **Report** | Plain findings, typical ranges and a reliability rating for every number, saved as one HTML file. |
| **Pen dynamics** | 10 features such as pauses, fluency and pressure, from a browser canvas or EMOTHAW `.svc` tablet files. |
| **DASS-21** | Published scoring and severity bands, tested at every boundary. |
| **Evaluation** | Permutation tests, Holm correction, a positive control, a detection limit, and folds that never split one person's samples when the writer is known. |

How well it measures, on real photos:

| Check | Result |
|---|---|
| Text lines counted exactly, on 50 pages kept aside for testing | 46 of 50 |
| Median error when a page is sheared by a known angle | 0.8° |
| Sideways photos detected | 20 of 21, with 1 false alarm in 228 |

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker: `docker build -t hpa . && docker run -p 8501:8501 hpa`. The
[operations guide](docs/operations.md) covers hosting, limits, logs and updates.

The command line needs the package installed (`pip install -e ".[app,dev]"`):

```bash
hpa measure data/sample.png          # features for one image
hpa audit                            # repeat the audit above (about 40 minutes)
hpa extract path/to/images           # rebuild data/features.csv
hpa validate path/to/images          # repeat the measurement checks
hpa train-pen path/to/EMOTHAW labels.csv
pytest
```

## How it works

```mermaid
flowchart LR
  P[Photo] --> I[Remove shadow and clutter] --> S[Find lines and strokes] --> F[13 style features] --> Q[Quality check]
  T[Tablet or canvas] --> D[10 movement features]
  Q --> E[Permutation-tested evaluation]
  D --> E
  L[Labels or DASS scores] --> E
```

| File | Purpose |
|---|---|
| `src/hpa/image_features.py` | Photo to features |
| `src/hpa/pen_dynamics.py` | Pen samples to features |
| `src/hpa/dass21.py` | Questionnaire and scoring |
| `src/hpa/evaluation.py` | Cross-validation and permutation tests |
| `src/hpa/experiments.py` | The audit, the measurement checks and EMOTHAW training |
| `src/hpa/explain.py` | Measurements to plain sentences, with a test that bans health claims |
| `src/hpa/report.py` | Numbers table and HTML report |
| `src/hpa/service.py` | Logs without personal data, limits and error codes |
| `src/hpa/canvas.py`, `app.py` | Browser canvas and app screens |

Image processing uses only NumPy, SciPy and Pillow.

## Next step: better data

Published work in this area uses **EMOTHAW**, which pairs tablet recordings with real DASS scores.
It has to be requested from its authors. The pipeline for it is ready and tested on simulated
recordings, but **has not been run on EMOTHAW itself**, so no result is claimed.

`labels.csv` needs the columns `subject`, `depression`, `anxiety` and `stress`. `subject` is a
folder such as `Collection1/user00001`; every `.svc` file inside it belongs to that person.

## Limits

- This is a research demo. It is not a medical device and does not diagnose anyone.
- A photo contains no pen pressure or timing, so those are never estimated from one.
- It is unknown whether any writer contributed more than one page.
- The photos are not included because they are other people's handwriting. The measured features are
  in `data/features.csv`. The sample page is computer drawn.

## References

- Likforman-Sulem, L., Esposito, A., Faundez-Zanuy, M., Clémençon, S., & Cordasco, G. EMOTHAW: A
  novel database for emotional state recognition from handwriting.
  [arXiv:2202.12245](https://arxiv.org/abs/2202.12245)
- Lovibond, S. H., & Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales*
  (2nd ed.). Psychology Foundation.
