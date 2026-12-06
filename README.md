# AI Photo Culling (DS340 Final Project)

Alex Bischof, Kazumasa Iinuma — Boston University, Fall 2026

**Try it in your browser: https://kazumasaiinuma.github.io/DS340-Project/** Drop in a folder of
burst photos. Everything runs on your own computer, and no photo is uploaded.

Photographers shoot many near-identical frames of the same moment and then sort through them by hand.
This project builds a tool that takes a folder of photos and:

1. **groups** the photos into bursts of the same moment,
2. **ranks** the photos within each group with a model trained on human preferences, and
3. **flags** obvious rejects (blurry, eyes closed, or clearly worse than the group's best) by copying
   them to a `review/` folder.

The tool never deletes anything, and it never flags the top photo of a group. On Photo Triage, keeping
only the top 2 photos of each group still loses the human favourite 22% of the time, so automatic
deletion would not be safe.

```
folder of photos ──► group (CLIP + clustering) ──► rank (CLIP + hand features, logistic ranker) ──► flag rejects
```

---

## Repository layout

```
notebooks/
  01_features_baseline.ipynb  Early version of the features + sharpest-photo baseline (superseded)
  AIPhotoCulling.ipynb   Photo Triage experiments: features, baselines, ranker, ablations, grouping
  finetune_clip.ipynb    Fine-tunes the last 2 CLIP blocks and compares them to the ranker
  eye_check.ipynb        Validates the eye-closure score on CEW + LFW and picks BLINK_ABS
  cull.ipynb             The culling tool: folder of photos in, sorted folders + results.csv out
docs/                    The same tool as a website, served by GitHub Pages (see "The website")
requirements.txt
```

All notebooks are written for Google Colab and read cached files from Google Drive at
`MyDrive/ds340/`. No photos or datasets are committed: Photo Triage is 13.65 GB, and the trial and
test photos show real people.

| Notebook | What it does | Needs |
|---|---|---|
| `01_features_baseline.ipynb` | First pass at the features and the sharpest-photo baseline, scored on the validation pairs. Kept for history; `AIPhotoCulling.ipynb` sections 1–3 replace it | Kaggle key |
| `AIPhotoCulling.ipynb` | Features, sharpest-photo baseline, CLIP + logistic ranker, ablations, McNemar tests, top-1 and retention, explanations, grouping (section 11) | Kaggle key on first run; after that, section 0 resumes from the Drive cache |
| `finetune_clip.ipynb` | Fine-tunes the last 2 blocks of CLIP ViT-B/32; McNemar test against the ranker; 50/50 ensemble | T4 GPU, about 45 min; re-downloads Photo Triage images |
| `eye_check.ipynb` | Runs the tool's eye-closure score on 1,157 closed-eye faces (CEW) and 299 open-eye faces (LFW); picks the threshold | CEW `.rar` in Drive, Kaggle key for LFW |
| `cull.ipynb` | The tool | Drive cache only; CPU is fine |

---

## The website

[kazumasaiinuma.github.io/DS340-Project](https://kazumasaiinuma.github.io/DS340-Project/) runs the
same pipeline as `cull.ipynb` inside the browser, using ONNX Runtime Web and MediaPipe. It needs no
install and uploads nothing.

- **Use it:** drop a folder (or choose photos), then step through each group with the arrow keys.
  Press `X` to send a photo to review or bring it back, and `P` to make it the group's pick. The
  shutter button saves `results.csv`, or a zip with the photos sorted into `keep/` and `review/`.
  **Menu** changes the grouping and flag thresholds.
- **First visit:** it downloads about 110 MB of models once. Photos then take about 2–4 seconds each
  on a laptop.
- **Formats:** JPG and PNG everywhere; HEIC only in Safari. Camera RAW files (`.ARW`, `.CR2`,
  `.CR3`, `.NEF`, `.RAF`, `.DNG` and others) are read from the JPEG preview the camera stores inside
  them, which on some cameras is smaller than the full photo. If a folder has a RAW and a JPEG of
  the same shot, the JPEG is used.
- **Same results as the notebook:** on a 29-photo check, groups, ranks, flags and reasons were
  identical to the Python code. CLIP is stored at 8 bits per weight to keep the download small, so
  ranker scores can differ by up to about 0.06, and two near-tied photos could swap places.
- **Source:** `docs/index.html` (interface) and `docs/core.js` (the pipeline arithmetic). Model
  files and their licenses are listed in `docs/README.md`.

---

## Using the photo culler (`cull.ipynb`)

### What you need once

The tool rebuilds the ranker each time from cached files, so it never downloads Photo Triage. Put
these five files in Google Drive under `MyDrive/ds340/`:

| File | Where it comes from |
|---|---|
| `features_v1.csv` | `AIPhotoCulling.ipynb` section 2 |
| `clip_b32.npy`, `clip_keys.csv` | `AIPhotoCulling.ipynb` section 4 |
| `train_pairlist.txt`, `val_pairlist.txt` | `AIPhotoCulling.ipynb` section 1 (copied from the Photo Triage download) |

If you have already run `AIPhotoCulling.ipynb`, they are in Drive already.

### Running it

1. **Open `notebooks/cull.ipynb` in Colab.** A GPU runtime makes the CLIP step faster, but a CPU
   works.
2. **Run section 1 (Setup).** It installs `open_clip_torch`, `mediapipe` and `pillow-heif`, downloads
   the MediaPipe and YuNet face models, and asks you to allow Drive access.
3. **Run section 2 (Rebuild the ranker).** It must print `test all=0.652`. Any other number means
   the cached files don't match the ones the results came from, so stop and check them.
4. **Choose the photos in section 3.** There are two options:
   - **Upload:** leave `SOURCE = "upload"`, run the cell and pick a `.zip` of the folder (or the photos
     themselves). Colab uploads are slow, so use Drive for anything over a few hundred MB.
   - **Drive:** set `SOURCE` to a folder path, e.g.
     `SOURCE = "/content/drive/MyDrive/ds340/test_photos"`.

   JPG, PNG and iPhone HEIC files are all read, and subfolders are included. Camera RAW files are
   **not** read by the notebook: export them to JPG first, or use the website.
5. **Run sections 4–10 in order.** Each one prints a one-line summary: how many photos were loaded and
   whether they were ordered by capture time or by filename, how many faces were found, how many groups
   were made, and how many photos were flagged and why.
6. **Get the output.** Section 10 downloads `cull_out.zip`. With `SAVE_TO_DRIVE = True` (the
   default), it also saves a copy as `MyDrive/ds340/cull_out_YYYYMMDD_HHMM.zip`.

### What comes out

```
cull_out/
  keep/group_01/rank1_IMG_0412.jpg      unflagged photos, best first, one folder per group
  keep/group_01/rank2_IMG_0413.jpg
  review/group_01_IMG_0415.jpg          flagged photos; the reason is in results.csv
  contact_sheets/group_01.jpg           one strip per group: green = best, red = flagged
  results.csv                           one row per photo
```

The files copied are the full-resolution originals; the smaller copies are only used for analysis.
Your original folder is never changed.

**`results.csv` columns**

| Column | Meaning |
|---|---|
| `file` | Path relative to the input folder |
| `group`, `group_size` | Which burst it belongs to, and how many photos the burst has |
| `rank` | 1 = the model's pick for the group |
| `flag` | Empty, or one or more of `blurry`, `eyes closed`, `weak vs best` |
| `main_reason` | The feature that cost this photo the most against the group's top photo: `sharpness`, `eyes`, `expression`, `face presence` or `overall look` |
| `p_beats_top` | The model's probability that this photo beats the group's top photo |
| `score` | Ranker score. Scores are only comparable within a group |
| `sharp`, `blink`, `smile`, `n_faces` | The hand-built features: log sharpness of the sharpest face, worst eye-closure score, mean smile, faces found |

### How it groups

Grouping is a fixed procedure, not a trained model.

1. **Put the photos in shooting order.** The tool uses the EXIF capture time. If any photo lacks one,
   as exported or messaged copies often do, it orders every photo by filename instead.
2. **Split the order wherever a burst can't continue:** the camera model changes, the orientation
   changes (portrait vs landscape), or the number of faces jumps by more than about half
   (e.g. 8 faces next to 19).
3. **Cluster within each run.** Each photo is described by its CLIP embedding, and agglomerative
   clustering (cosine distance, average linkage) merges photos closer than `T = 0.20`. A photo
   may only join photos within `K = 5` positions of it in shooting order.

### How it flags

| Flag | Rule | Default |
|---|---|---|
| `blurry` | Log sharpness more than `SHARP_DROP` below the group's sharpest photo (about 2.7× less edge detail) | `SHARP_DROP = 1.0` |
| `eyes closed` | Eye-closure score above `BLINK_ABS` **and** more than `BLINK_REL` above the most open-eyed shot in the group | `BLINK_ABS = 0.5`, `BLINK_REL = 0.3` |
| `weak vs best` | In groups of 3 or more, the model gives the photo less than a `P_WEAK` chance of beating the top photo | `P_WEAK = 0.2` |

`BLINK_ABS` was chosen in `eye_check.ipynb` with a rule fixed in advance: the lowest threshold that
wrongly flags at most 5% of open eyes. The other three are reasoned defaults, not tuned values.

### Settings you might change

| Setting | Section | When to change it |
|---|---|---|
| `SOURCE` | 3 | Always: `"upload"` or a Drive folder path |
| `USE_ORDER` | 7 | Set to `False` if the files were renamed and their filenames no longer follow shooting order. Grouping is then less reliable on large folders |
| `SHOW_PHOTOS` | 9 | Set to `True` to show the contact sheets in the notebook. Clear that cell's output before sharing or committing the notebook |
| `MAX_GROUPS` | 9 | Number of contact sheets drawn (default 15). The text summary always covers every group |
| `SAVE_TO_DRIVE` | 10 | Set to `False` to skip the Drive copy |

### Tips and known limits

- **Feed it unculled bursts, not finished selects.** On a folder of already-culled photos, most groups
  contain one photo, so there is nothing to choose between. That is the correct result, but it isn't a
  useful one.
- **Treat `review/` as suggestions.** Look through it before deleting anything.
- **Faces on posters or screens count** as faces.
- **People looking down** score as closing their eyes. The relative rule only flags them if they look
  more closed than in the group's best shot.
- **The face pipeline differs from training.** The tool finds faces with YuNet and then reads them with
  MediaPipe. The ranker was trained on MediaPipe-only features, which miss small faces, so the
  ranker's face weights were never fitted on small faces.
- **An unreadable face counts as fully open-eyed.** If a face is found but MediaPipe cannot read it
  (blurry, turned away), its eye-closure score is 0. That photo then sets the group's "most
  open-eyed" baseline and makes `BLINK_REL` easier to pass, so a sharp frame can be flagged
  `eyes closed` against a blurry one.
- **Privacy.** Never commit `cull_out/` or any input photos. With `SHOW_PHOTOS = False` the notebook
  shows filenames only, so it is safe to push with its outputs.

---

## Data

- **Photo Triage** (Chang et al., SIGGRAPH 2016), from the Kaggle mirror
  [`ericwolter/triage`](https://www.kaggle.com/datasets/ericwolter/triage). Only `train_val/` is used,
  because the official test set has no released labels. That gives 12,988 images, 12,075 training pairs
  and 483 validation pairs. **Our test split** holds out 15% of training *series*
  (`random_state=0`), split by series and never by pair: 1,905 pairs across 684 series, mean 2.7
  photos per series.
- **CEW** (Closed Eyes in the Wild): 1,157 closed-eye faces, used to validate the eye-closure score.
- **LFW** (Labeled Faces in the Wild), the source of CEW's open-eye half: 299 open-eye faces.

---

## Results

### Ranking (Photo Triage test split, 1,905 pairs)

"Confident" means at least 70% of annotators agreed. Top-1 is over the 684 test series.

| Model | All pairs | Confident | Top-1 | vs the tool's ranker (McNemar) |
|---|---|---|---|---|
| Chance | 0.500 | 0.500 | 0.373 | — |
| Sharpest photo (Laplacian variance) | 0.597 | 0.637 | 0.520 | — |
| Hand features only | 0.599 | 0.646 | — | — |
| Frozen CLIP, logistic regression | 0.641 | 0.718 | — | — |
| **Frozen CLIP + hand features, logistic regression (the tool)** | **0.652** | **0.726** | **0.575** | reference |
| CLIP, last 2 blocks fine-tuned | 0.649 | 0.731 | 0.566 | 246 fixes / 253 breaks, p = 0.79 |
| 50/50 ensemble (weight fixed in advance) | 0.667 | 0.758 | 0.598 | 129 / 101, p = 0.075 |
| Chang et al., best prior baseline (their split) | 0.57 | — | — | — |
| Chang et al., fine-tuned Siamese VGG (their split) | — | 0.73 | — | — |

The tool uses the frozen-CLIP logistic ranker. The rule, fixed before testing, was to switch only if
a model beat it at p < 0.05, and the logistic ranker also gives per-feature explanations.

- **Every individual model lands near 0.73 on confident pairs** (the ensemble reaches 0.758, not
  significantly better). About 45% of Photo Triage series have
  no clear favourite, so ambiguous labels limit accuracy more than the choice of model does.
- **Fine-tuning tied the simple model and overfit after epoch 2.** Validation went 0.683 → 0.687 →
  0.665 while training loss kept falling, and the best validation score did not carry over to test.
  This is one run with one seed.
- **Hand features don't significantly help overall.** McNemar gives 125 corrections against
  103 regressions, p = 0.164. On the 255 pairs where both photos have a face, accuracy rises from 0.635
  to 0.686 (p = 0.047), but that result does not survive correction for the several tests run on that
  subset.
- **CLIP already encodes sharpness but not eye state.** Ridge regression from the 32 CLIP dimensions
  predicts log sharpness at R² = 0.42, but eye closure at only R² = 0.08 on photos with a face. That
  is why the eye check is a separate step.
- **Only 13.8% of images have a face detected by MediaPipe.** Its short-range detector misses small
  faces, so this understates how many photos contain people.

### Keep or flag?

Retention on the 283 test series with three or more photos:

| Rule | Photos discarded | Favourite kept |
|---|---|---|
| Keep 1 | 73% | 0.435 |
| Keep 2 | 45% | 0.777 |
| Keep 3 | 18% | 0.933 |

Even keeping 3 per group, which discards only 18% of photos, still loses the favourite 7% of the time.
That is why the tool flags photos for review rather than deleting them.

### Grouping (Photo Triage)

| Threshold chosen on | T | Test ARI | Precision | Recall |
|---|---|---|---|---|
| Validation (195 series) | 0.25 | 0.763 | 0.667 | 0.892 |
| Test-like collection size (700 training series) | **0.20** | 0.815 | 0.828 | 0.802 |

At T = 0.25, precision falls from 0.965 to 0.696 as the collection grows from 100 to 700 series:
look-alike scenes from different moments get merged. This motivated the shooting-order restriction
and the camera, orientation and headcount splits.

### Eye-closure check (CEW + LFW)

AUC = 0.975 (1,157 closed, 299 open).

| Threshold | Closed eyes caught | Open eyes wrongly flagged |
|---|---|---|
| 0.4 | 0.965 | 0.090 |
| **0.5 (used)** | **0.894** | **0.043** |
| 0.6 | 0.721 | 0.027 |
| 0.7 | 0.396 | 0.010 |

A CEW-trained eye-state CNN was tested and dropped: its measured headroom over MediaPipe was about
0.4 points, and it misread narrow, smiling eyes as closed (it was trained on 24×24 single-eye crops,
which show no smile).

### Face detection (25 trial photos)

MediaPipe alone found 7 faces. YuNet, followed by MediaPipe on each face crop, found 185 and read
expressions for 178. Most trial photos are group shots taken from a distance.

### Self-collected test set

*Pending.* This will be raw bursts from Alex's shoots, with each group labelled separately by both
authors, and will report top-1, how often the favourite survives the filter, agreement between the
two labellers, and grouping quality.

---

## Not built

- **Personalization** (a core goal in the proposal) was dropped for time. The two labellers'
  disagreement rate on the test set shows how much room it would have had.
- **An occlusion feature** was proposed but dropped. Small-face detection and the eye flag cover the
  main people-photo cases.
- **Re-extracting Photo Triage features with YuNet** would mean redoing every result, so it is left
  as future work.

---

## Reproducing the numbers

Final numbers come from a clean run of each notebook: **Runtime → Disconnect and delete runtime →
Run all**. Seeds are fixed (`random_state=0` for the split and the PCA).

## Citation

Huiwen Chang, Fisher Yu, Jue Wang, Douglas Ashley, Adam Finkelstein. "Automatic Triage for a Photo
Series." *ACM Transactions on Graphics (Proc. SIGGRAPH)* 35(4), 2016.

Song, F., Tan, X., Liu, X., Chen, S. "Eyes closeness detection from still images with multi-scale
histograms of principal oriented gradients." *Pattern Recognition* 47(9), 2014. (CEW dataset)

Huang, G. B., Ramesh, M., Berg, T., Learned-Miller, E. "Labeled Faces in the Wild." UMass Amherst
Technical Report 07-49, 2007.

Radford, A. et al. "Learning Transferable Visual Models From Natural Language Supervision." *ICML*,
2021. (CLIP)

Cherti, M. et al. "Reproducible Scaling Laws for Contrastive Language-Image Learning." *CVPR*, 2023.
(OpenCLIP; the `laion2b_s34b_b79k` ViT-B/32 weights used here)

Schuhmann, C. et al. "LAION-5B: An Open Large-Scale Dataset for Training Next Generation Image-Text
Models." *NeurIPS Datasets and Benchmarks*, 2022.

Wu, W., Peng, H., Yu, S. "YuNet: A Tiny Millisecond-level Face Detector." *Machine Intelligence
Research* 20(5), 2023.

Lugaresi, C. et al. "MediaPipe: A Framework for Building Perception Pipelines." arXiv:1906.08172,
2019.
