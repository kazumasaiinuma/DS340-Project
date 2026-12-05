# Photo Culler

A camera-style web page that culls burst photos: it groups shots of the same moment, ranks each
group with a model trained on human preferences (Photo Triage benchmark), and flags blurry,
eyes-closed and clearly weaker frames. Everything runs in the visitor's browser, and photos are
never uploaded.

DS340 final project, Boston University, fall 2026. Alex Bischof and Kazumasa Iinuma.

## Put it online with GitHub Pages

This folder is a complete static site: no server code and no build step. It is laid out as the
`docs/` folder of the project repository, which GitHub Pages can serve directly.

1. On the repository page, choose **Add file → Upload files** and drag in this whole `docs`
   folder, so it lands at `docs/` next to `notebooks/`. Every file is under GitHub's 25 MB
   browser-upload limit.
2. Go to **Settings → Pages**, set *Source* to **Deploy from a branch**, choose `main` and
   `/docs`, and save.
3. After a minute or two the site is live at `https://<username>.github.io/<repository>/`.

Netlify and Cloudflare Pages also work: drag this folder onto their deploy page.

Opening `index.html` straight from your disk does not work, because browsers block model loading
from `file://`. To try it locally, run `python3 -m http.server` in this folder and open
<http://localhost:8000>.

## What visitors download

They download about 110 MB of models on the first visit; the browser caches them after that. Photos
take about 2–4 seconds each on a laptop. JPG and PNG work in every modern browser; HEIC works only in
Safari.

## How it matches the notebook

The browser code reproduces `notebooks/cull.ipynb`: the same Pillow resizing, OpenCV sharpness,
YuNet face detection, MediaPipe eye and smile scores, CLIP ViT-B/32 (LAION-2B) embeddings, grouping
(scikit-learn average linkage with the shooting-order limit), the same logistic ranker, and the
same flag rules. On a 29-photo check, groups, ranks, flags and reasons were identical to the Python
notebook. CLIP is stored at 8 bits per weight to keep the download small: embeddings match the
full model to cosine ≥ 0.9997, and ranker scores differ by at most about 0.06.

## Files

| Path | What it is |
|---|---|
| `index.html` | The page and interface |
| `core.js` | Resizing, sharpness, face-box decoding, clustering, ranking and flags |
| `ranker.json` | The trained ranker: PCA mean and components, and 36 weights (test accuracy 0.652) |
| `models/clip.*.bin` | CLIP ViT-B/32 image encoder (ONNX, 8-bit weights), split into parts |
| `models/yunet.onnx` | YuNet face detector |
| `models/face_landmarker.bin` | MediaPipe face landmarker (eye and smile blendshapes) |
| `ort/`, `mp/` | ONNX Runtime Web 1.31.1 and MediaPipe Tasks Vision 0.10.32 runtimes |

## Credits and licenses

- CLIP ViT-B/32 weights `laion2b_s34b_b79k`, from OpenCLIP (MIT).
- YuNet face detector, from OpenCV Zoo (MIT).
- MediaPipe Face Landmarker and Tasks Vision (Apache 2.0).
- ONNX Runtime Web (MIT), exifr (MIT) and JSZip (MIT or GPLv3), loaded from public CDNs.
- Photo Triage: Chang et al., "Automatic Triage for a Photo Series", SIGGRAPH 2016.
