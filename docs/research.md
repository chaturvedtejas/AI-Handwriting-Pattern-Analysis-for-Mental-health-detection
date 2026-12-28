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
6. **Lines** are split at valleys of the row profile.
7. **Quality check.** Results that are physically implausible, such as lines more than seven letter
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
- **No separate test set** is used for the labels. With 236 pages it would hold about 47 and be far
  noisier than cross-validation. The measurement rules were changed after version 1.0's scores were
  known, but by looking at pages and line counts, never at labels.

Line finding is different, because its rules were adjusted by looking at failures. It therefore has
a tuning set of 40 pages and a test set of 40 others. The test pages were counted by eye before
scoring and were scored once, after the rules were frozen.

## 6. Results

### The labels

236 of 250 pages passed the quality check. One of them has no label in file A.

| Model | File A | p | File B (random) | p |
|---|---|---|---|---|
| Logistic regression | 26.1% | 0.38 | 25.8% | 0.46 |
| Logistic regression, tuned | 24.5% | 0.53 | 24.7% | 0.54 |
| Support vector machine | 25.6% | 0.42 | 28.2% | 0.18 |
| Random forest | 24.7% | 0.53 | 23.0% | 0.71 |
| Gradient boosting | 23.0% | 0.72 | 23.6% | 0.70 |

Guessing scores 25%, and 95% of shuffled-label runs stay below about 31%. No test passes before
or after Holm correction (every corrected p is 1.0).

- **Positive control:** an added 8° slant is found with 67% balanced accuracy against 50% for
  guessing (p = 0.002), so the pipeline can detect an effect that exists.
- **Agreement:** the two files match on 22.5% of pages (Cohen's κ = −0.03), as chance would give.
- **Overfitting:** the random forest scores 97% to 99% on its own training pages and 23% to 25% on
  unseen ones.
- **Follow-ups:** of ten uncorrected tests on feature groups, one is just below 0.05 (ink features
  on file A, 31.0%, p = 0.04). One in ten is unremarkable. Features of the photo itself, such as
  brightness and sharpness, do not predict either file.

### A correction to version 1.0

Version 1.0 reported that logistic regression beat chance on file A (32.1%, p = 0.005) and suggested
lighting as the cause. **Neither holds up.** That version measured 21 sideways pages as if they were
upright, accepted implausible results without warning, and did not correct for running several
tests. With those problems fixed the score is 26.1% (p = 0.38), and a direct test found no
sign that lighting or camera explains the labels.

### The measurements

| Check | Version 1.0 | Now |
|---|---|---|
| Lines counted exactly, 40 test pages | 22 | **31** |
| Lines counted exactly, 40 tuning pages | 29 | 34 |
| Median error of a known change in slant | 0.96° | **0.82°** |
| Changes in slant measured within 2° | 69% | **76%** |

On the test pages, 37 of 40 counts are within one line. The quality check rejected 3 of the 40, and 7
of the 37 it passed still have a wrong count, so it catches gross failures and not every error.

The sideways detector finds 20 of 21 sideways pages, with 2 false alarms among 228 others. Its
cut-off was chosen on these same photos, so expect somewhat worse on new ones.

**Reliability** is the rank correlation between a feature on 38 pages and on altered copies of them
(shadow, smaller, turned by 3°, blurred, noisy). The table shows the worst of the five.

| Rating | Features |
|---|---|
| High (0.8 or more) | slant 0.88, line tilt 0.96, ink darkness 0.89 |
| Medium (0.5 to 0.8) | letter size variation 0.79, joined width 0.79, slant variation 0.67, line spacing 0.61, gap variation 0.56, ink variation 0.53, baseline 0.50 |
| Low (under 0.5) | stroke thickness variation 0.46, stroke thickness 0.41, word gap 0.38 |

With 38 pages these values are rough. In another sample of pages, word gap scored 0.78 on the smaller
copies. The app does not present low-rated features as findings.

## 7. Limitations

1. **The labels cannot answer the question.** No finding here, positive or negative, says
   anything about handwriting and mental health in people.
2. **Only large effects could be found.** If one class differed from the rest by a full standard
   deviation in one feature, this design would notice about 60% of the time. At half a standard
   deviation it would notice about 20% of the time.
3. **Unknown writers.** Pages by the same person could not be kept in the same fold.
4. **One text, one task.** Reference ranges come from people copying the same sentences.
5. **Word gaps and stroke thickness** are not reliable enough to compare people.
6. **The line counts were made by one annotator**, an AI assistant reading the page images, with no
   second annotator to check them.
7. **Pen dynamics** were tested on simulated recordings only.

## 8. What was considered and left out

| Idea | Reason |
|---|---|
| A neural network on the photos | 250 images with unverified labels would only teach it to memorise |
| SMOTE or synthetic labels | The classes are nearly balanced, and invented data cannot add evidence |
| A stress or personality score | Nothing here supports one |
| An adaptive word gap cut-off | Tried on 34 pages and no more stable than the simple rule |

## 9. Next steps

1. Request **EMOTHAW**, which pairs tablet recordings with DASS scores, and run `hpa train-pen`.
2. Or collect a small dataset with consent and ethics approval, with DASS-21 scores, known writers
   and at least two pages each. Repeat pages would show which features are stable in a person.
3. Before collecting, use the detection limit to choose the number of people.

## 10. Reproducing this

```bash
pip install -e ".[app,dev]"
hpa audit --out data/audit.json    # uses the published tables; about 40 minutes on 4 cores
```

These two need the photos, which are not published because they are other people's handwriting:

```bash
hpa extract path/to/images --annotations data/annotations.csv
hpa validate path/to/images --annotations data/annotations.csv --out data/validation.json
```

Seeds are fixed, and each result file records the package versions that made it.
