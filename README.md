# Handwriting Pattern Analysis for Mental Health Research

[![CI](https://github.com/chaturvedtejas/AI-Handwriting-Pattern-Analysis-for-Mental-health-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/chaturvedtejas/AI-Handwriting-Pattern-Analysis-for-Mental-health-detection/actions/workflows/ci.yml)

Can a photo of someone's handwriting reveal depression, anxiety or stress? This project measures
handwriting from photos and live pen strokes, explains it in words a child can read, and tests the
question properly.

**The answer from this data is no.** An earlier version of this project reported mental-health
percentages. When I audited it, the labels turned out to carry no usable signal, and the one
result that looked promising was a photography artefact. The audit is the most useful thing here.

![The app describing a page of handwriting](docs/app.png)

## Try the app

1. Write on the screen, use a photo, or look at an example.
2. Read what your writing looks like: its lean, its lines, its letter sizes and its gaps.
3. That is all. Uploads and answers are not saved.

It works on phones. A separate check-in for adults and older teenagers uses the DASS-21
questionnaire, one question at a time, and always shows where to find help.

## What the audit found

248 readable photos, two label files, 5-fold cross-validation, 200 label shuffles per test.
Guessing scores 25% on the four classes.

| Test | Balanced accuracy | Shuffled labels, 95th percentile | p |
|---|---|---|---|
| Label file A, logistic regression | **32.1%** | 29.0% | 0.005 |
| Label file A, without the ink darkness features | 25.9% | 28.9% | 0.36 |
| Label file A, random forest | 28.8% | 30.4% | 0.13 |
| Label file B, logistic regression | 27.6% | 29.7% | 0.19 |
| Label file B, without the ink darkness features | 28.0% | 30.1% | 0.17 |
| Label file B, random forest | 28.2% | 29.9% | 0.20 |
| Positive control: detect an added 8° slant (guessing = 50%) | **67.9%** | 55.2% | 0.005 |

- **The one hit is probably a confound.** File A beats chance only while the model can see how dark
  the ink looks, which depends on lighting and camera. I ran the no-ink check after seeing the
  first result, so treat it as an explanation to test, not a proven one.
- **The two label files contradict each other.** They agree on 22.6% of images (Cohen's κ = −0.03),
  which is chance level. At least one of them cannot describe the writers.
- **Training accuracy hides all of this.** The forest scores 98% on the file B pages it was trained
  on and 28% on pages it has not seen.
- **The method can find a real effect.** The positive control shows that. Effects much weaker than
  the control could still be missed with 248 pages.

## What it does

| Part | Detail |
|---|---|
| **Photo measurement** | 13 features such as slant, spacing and baseline. Handles shadows, ruled paper, clutter and tilt. 248 of 250 real phone photos were measurable. |
| **Pen dynamics** | 10 features such as pauses, fluency and pressure, from a browser canvas or EMOTHAW `.svc` tablet files. |
| **DASS-21** | Published scoring and severity bands, tested at every boundary. |
| **Evaluation** | Permutation tests, a positive control, and folds that never split one person's samples. |

Slant is checked against known answers. When real pages are sheared by 5° and 10° each way, the
median error is **1.0°**, and 69% of measurements land within 2°. On-screen writing is tested the same
way, but it is only compared by angle, because the reference pages are pen on paper.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The command line needs the package installed (`pip install -e ".[app,dev]"`):

```bash
hpa measure data/sample.png          # features for one image
hpa audit                            # repeat the audit above (several minutes)
hpa extract path/to/images           # rebuild data/features.csv
hpa validate path/to/images          # repeat the slant check
hpa train-pen path/to/EMOTHAW labels.csv
pytest
```

## How it works

```mermaid
flowchart LR
  P[Photo] --> I[Remove shadow and ruling] --> S[Find lines and strokes] --> F[13 style features]
  T[Tablet or canvas] --> D[10 movement features]
  F --> E[Permutation-tested evaluation]
  D --> E
  L[Labels or DASS scores] --> E
```

| File | Purpose |
|---|---|
| `src/hpa/image_features.py` | Photo to features |
| `src/hpa/pen_dynamics.py` | Pen samples to features |
| `src/hpa/dass21.py` | Questionnaire and scoring |
| `src/hpa/evaluation.py` | Cross-validation and permutation tests |
| `src/hpa/experiments.py` | The audit, the slant check and EMOTHAW training |
| `src/hpa/explain.py` | Measurements to plain sentences, with a test that bans health claims |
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
- The origin of both label files is undocumented, and it is unknown whether any writer contributed
  more than one page.
- The photos are not included because they are other people's handwriting. The measured features are
  in `data/features.csv`. The sample page is computer drawn.

## References

- Likforman-Sulem, L., Esposito, A., Faundez-Zanuy, M., Clémençon, S., & Cordasco, G. EMOTHAW: A
  novel database for emotional state recognition from handwriting.
  [arXiv:2202.12245](https://arxiv.org/abs/2202.12245)
- Lovibond, S. H., & Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales*
  (2nd ed.). Psychology Foundation.
