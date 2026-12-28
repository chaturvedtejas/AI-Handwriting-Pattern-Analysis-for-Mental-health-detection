# Research notes

How the project works, how it was tested, what was found and what that does not show.

## 1. Question

Can a photo of handwriting reveal depression, anxiety or stress? To answer yes, a project needs
three things: measurements that are correct, labels that describe the writers, and an evaluation
that cannot fool itself. This one builds the first and third, and shows that the second is missing.

## 2. Architecture

```mermaid
flowchart TB
  subgraph Measure
    P[Photo] --> C[Paper brightness and ink contrast] --> O{Sideways?} --> S[Find ink]
    S --> L[Find text lines] --> F[13 features] --> Q{Plausible?}
    Q -- no --> S2[Look for fainter ink] --> L
  end
  subgraph Pen
    W[Browser canvas or .svc file] --> D[10 movement features]
  end
  subgraph Test
    F --> V[Validation against known answers]
    F --> A[Label audit]
    D --> T[EMOTHAW training, not yet run on real data]
  end
  Q -- yes --> R[App cards and report]
```

The library in `src/hpa` never imports Streamlit, except for the canvas component. `app.py` only
shows results. Every number in this document comes from a file in `data/` that a command rebuilds.

## 3. Dataset

| | |
|---|---|
| Images | 250 phone photos and scans, from a dataset named `KAI_handwriting-ocr` |
| Text | Every page copies the same few sentences, which ask people to write clearly to help machines read text |
| Purpose | Handwriting recognition. The dataset's own metadata holds file names and text, and **no information about mental health** |
| Direction | 21 of 249 readable files are sideways (checked by eye, in `data/annotations.csv`) |
| Writers | Unknown. Repeated writers cannot be ruled out, so scores could be slightly optimistic |
| Exact duplicates | None (SHA-1) |

**Where the labels came from.** Two label files came with the earlier version of this project.

- **File B** is identical to a file named `hpa_random_labels_metadata.csv`. Going by that name, the
  labels were generated at random. The script that made them was not found.
- **File A:** no record was found of who assigned the labels or how.
- Nothing suggests that any writer was ever assessed, for example with a questionnaire.

So file B is best read as a negative control: a sound method should find nothing in it.

## 4. Measuring a page

1. **Paper brightness** is a local high percentile. Dividing by it cancels shadows.
2. **Direction.** Text gathers into rows. If ink gathers more clearly into columns, the page is
   turned. Upside-down pages are not detected, but a half turn leaves every feature except
   `baseline_wobble` essentially unchanged, and a test checks this for five of them.
3. **Ink** is separated with an Otsu threshold for the whole page.
4. **Clutter** is removed by rules about shape: ruling, solid blobs, strokes much thicker than the
   pen, anything on a background far darker than the paper, and ink with no neighbour beside it.
5. **Tilt** is the rotation that makes the row profile sharpest. **Slant** is the shear that makes
   the column profile sharpest.
6. **Lines** are split at valleys of the row profile. How often the profile repeats gives the
   page's own line spacing, which sets how close two lines may be.
7. **Word gaps.** The slant is undone so letters do not overhang, and Otsu's criterion on the page's
   own gaps separates letter gaps from word gaps.
8. **Stroke thickness** is four times the mean distance from ink to the edge of its stroke.
9. **Quality check.** Results that are physically implausible, such as lines more than seven letter
   heights apart, trigger a second look with more sensitive thresholds. If no attempt is
   plausible, the page is flagged. The app then shows no findings, and the audit leaves it out.

Lengths are divided by letter height, so distance from the camera cancels.

Two names need care. `size_cv` is the variation in the height of connected ink, so it mixes letter
size with ascenders and joined letters. `ink_darkness` is contrast in the photo, not pen pressure.

## 5. Evaluation design

- **Split:** 5-fold cross-validation, stratified by class and grouped by image hash. Imputing,
  scaling, feature selection and tuning are fitted inside the training part of each fold.
- **Score:** balanced accuracy, the mean recall over classes. Guessing scores 25%.
- **Null:** the same procedure on 500 shuffled copies of the labels.
- **Models:** logistic regression, the same with nested tuning and feature selection, an RBF
  support vector machine, a random forest and gradient boosting. Settings other than the tuned
  model's were fixed in advance and are conservative for about 60 pages per class. XGBoost and
  LightGBM are the same family as the gradient boosting used here, so they were not added.
- **Multiple tests:** the ten model and label combinations are Holm-corrected together.
- **Follow-ups** on feature groups are exploratory and are not corrected.
- **Positive control:** half of the pages are sheared by 8° and the model must tell which.
- **Detection limit:** how large a planted class difference the dataset could reveal.
- **No separate test set** is used for the labels. With 237 pages it would hold about 47 and be far
  noisier than cross-validation. The measurement rules were changed after version 1.0's scores were
  known, but by looking at pages and line counts, never at labels.

Line finding is different, because its rules were adjusted by looking at failures. It has 80 tuning
pages and a test set of 50 others. The test pages were counted by eye and the targets were set (90%
exact, 95% within one line) before any scoring, and the frozen code was scored once.

## 6. Results

### The labels

237 of 250 pages passed the quality check. One of them has no label in file A.

| Model | File A | p | File B (random) | p |
|---|---|---|---|---|
| Logistic regression | 23.5% | 0.66 | 28.3% | 0.16 |
| Logistic regression, tuned | 31.5% | 0.04 | 28.7% | 0.12 |
| Support vector machine | 25.7% | 0.41 | 26.7% | 0.29 |
| Random forest | 27.3% | 0.27 | 23.9% | 0.63 |
| Gradient boosting | 24.9% | 0.50 | 23.0% | 0.72 |

Guessing scores 25%, and 95% of shuffled-label runs stay below about 31%. **No test passes after Holm
correction** (the smallest corrected p is 0.36).

- **Positive control:** an added 8° slant is found with 65% balanced accuracy against 50% for
  guessing (p = 0.002), so the pipeline can detect an effect that exists.
- **Agreement:** the two files match on 22.5% of pages (Cohen's κ = −0.03), as chance would give.
- **Overfitting:** the random forest scores 96% to 98% on its own training pages and 24% to 27% on
  unseen ones.

### One unexplained association

In the exploratory follow-ups, the two ink darkness features alone score **33.6% on file A**
(p = 0.004). That survives correction for the ten follow-ups, barely (0.04), and the same features
leaned the same way in earlier versions of the measurements, on the same photos.

It should not be over-read or hidden:

- It is **not evidence about mental health**, because nobody assessed the writers.
- Lighting and camera features do not predict file A (22.9%, p = 0.71), so they do not explain it.
- It may be luck. The follow-ups were chosen after seeing earlier results, and these are always the
  same 250 photos.
- It may be real but dull, for example if whoever made file A looked at the pages. Without a record of
  how the file was made, this data cannot tell.

### Corrections to version 1.0

Version 1.0 reported that logistic regression beat chance on file A (32.1%, p = 0.005) and suggested
lighting as the cause. That version measured 21 sideways pages as if they were upright, accepted
implausible results without warning, and did not correct for running several tests. The same
test now scores 23.5% (p = 0.66), and the lighting explanation has no support.

### The measurements

All versions were scored on the same 50 test pages.

| Check | Version 1.1 | Now |
|---|---|---|
| Lines counted exactly, 50 test pages | 43 | **46** |
| Lines counted within one, 50 test pages | 49 | 48 |
| Median error of a known change in slant | 0.82° | 0.80° |
| Changes in slant measured within 2° | 76% | **82%** |

46 of 50 is 92%, and the uncertainty is wide: the 95% interval is about 81% to 97%, so the gain over
version 1.1 could be luck. The quality check passed all 50 pages, including the 4 with a wrong count,
so it catches gross failures and not small ones. A few test pages had been looked at, though not
scored, during earlier work.

**Word gaps** can be checked too, because every page holds the same 28 words. On test pages with the
right line count, the number of word gaps is off by 2.5 at the median, and within 3 on 59% of pages.
On the tuning pages the old rule was off by 10.

**The sideways detector** finds 20 of 21 sideways pages, with 1 false alarm among 228 others. Its
cut-off was chosen on these same photos, so expect somewhat worse on new ones.

**Reliability** is the rank correlation between a feature on 38 pages and on altered copies of them
(shadow, smaller, turned by 3°, blurred, noisy). The table shows the worst of the five.

| Rating | Features |
|---|---|
| High (0.8 or more) | line tilt 0.95, ink darkness 0.91, stroke thickness 0.87, slant 0.86 |
| Medium (0.5 to 0.8) | joined width 0.76, letter size variation 0.73, word gap 0.65, slant variation 0.65, line spacing 0.61 |
| Low (under 0.5) | ink variation 0.48, baseline 0.45, stroke thickness variation 0.43, gap variation 0.41 |

Stroke thickness was 0.41 and word gap 0.38 in version 1.1. With 38 pages these values are rough and
move between samples: baseline fell from 0.50 to 0.45. The app does not present low-rated features as
findings.

## 7. Limitations

1. **The labels cannot answer the question.** No finding here, positive or negative, says
   anything about handwriting and mental health in people.
2. **Only large effects could be found.** If one class differed from the rest by a full standard
   deviation in one feature, this design would notice about 60% of the time. At half a standard
   deviation it would notice about 15% of the time.
3. **Unknown writers.** Pages by the same person could not be kept in the same fold.
4. **One text, one task.** Reference ranges come from people copying the same sentences.
5. **Baseline and the variation features** marked low above are not reliable enough to compare
   people.
6. **The line counts were made by one annotator**, an AI assistant reading the page images, with no
   second annotator to check them.
7. **Pen dynamics** were tested on simulated recordings only.

## 8. What was considered and left out

| Idea | Reason |
|---|---|
| A neural network on the photos | 250 images with unverified labels would only teach it to memorise |
| SMOTE or synthetic labels | The classes are nearly balanced, and invented data cannot add evidence |
| A stress or personality score | Nothing here supports one |

## 9. Next steps

1. Request **EMOTHAW**, which pairs tablet recordings with DASS scores, and run `hpa train-pen`.
2. Or collect a small dataset with consent and ethics approval, with DASS-21 scores, known writers
   and at least two pages each. Repeat pages would show which features are stable in a person.
3. Before collecting, use the detection limit to choose the number of people.

## 10. Reproducing this

```bash
pip install -e ".[app,dev]"
hpa audit --out data/audit.json    # uses the published tables; about 40 minutes with 4 workers
```

These two need the photos, which are not published because they are other people's handwriting:

```bash
hpa extract path/to/images --annotations data/annotations.csv
hpa validate path/to/images --annotations data/annotations.csv --out data/validation.json
```

Seeds are fixed, and each result file records the package versions that made it.
