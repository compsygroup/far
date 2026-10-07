# Face Analysis Readiness (FAR) Score

Scores how analysis-ready (visible / unoccluded) a face is, in [0, 1]
(1 = fully visible, 0 = fully occluded). The model is a frozen DINOv3 ViT-B/16
backbone (mean of the last four blocks) with a small trained per-region head that
rates six face regions: left/right brow, left/right eye, nose, mouth.

Two entry points:

- **frame + rect → score** (`far.score` / the `FAR` class) — no detection or
  tracking here; you pass in the face rectangle, for example from the facetrack
  pipeline or bitbox rects.
- **video list → per-video FAR csv** (`python -m far.video`) — runs a bundled
  yolov8n-face detector per sampled frame and aggregates per video.

## The FAR score

Per frame, the six region visibilities are combined as a **weighted geometric
mean** (mouth 3, each eye 2, nose 1, each brow 0.5), so a covered mouth cannot be
masked by otherwise-visible regions. This is the primary score; the plain
(equal-weight) mean is available everywhere as the unweighted variant.

Caveat: beards read as sustained mouth occlusion, so the unweighted score is the
fairer number for heavily bearded subjects.

## Install

```bash
pip install -r requirements.txt      # install torch for your CUDA first
```

The trained head (`weights/occ_dinov3_D_alldata.pt`, about 0.9 MB) is in the repo.
On first run, timm downloads the DINOv3 ViT-B backbone (about 86 MB) from the
HuggingFace hub. `ultralytics` and `pandas` are only needed for `far.video`.

## Usage

Python (frame + rect):

```python
import cv2
from far import FAR

m = FAR()                                   # loads the model once
frame = cv2.imread("frame.jpg")             # full frame (may contain many faces)
s = m.score(frame, x, y, w, h)              # bitbox rect -> weighted FAR in [0,1]
s = m.score(frame, x, y, w, h, weighted=False)   # plain region mean

regions = m.regions_score(frame, x, y, w, h)
# {'lbrow':.., 'rbrow':.., 'leye':.., 'reye':.., 'nose':.., 'mouth':..}
```

One-shot convenience (cached model):

```python
from far import score
s = score(frame, x, y, w, h)
```

No rect yet? The bundled detector can find one (needs `ultralytics`):

```python
from far import detect_face, detect_faces

rect = detect_face(frame)            # best face as (x, y, w, h), or None
if rect:
    s = m.score(frame, *rect)

detect_faces(frame)                  # all faces, best first: [(x, y, w, h, conf), ...]
```

Command line, one face:

```bash
python -m far.cli frame.jpg 641 61 275 435
python -m far.cli frame.jpg 641 61 275 435 --regions --unweighted
```

Whole videos:

```bash
python -m far.video --list videos.txt --out output/
```

`--list` is a txt file with one video path per line (or a csv with a `path`
column). Frames are sampled every 10th frame by default (`--step`); ~830 samples
on a 5-min 25 fps video is plenty for a stable per-video mean. Resumable (existing
npz are skipped); `--shard i --nshard n` with `DEV=<gpu>` for multi-GPU.

Output per video: an npz with per-frame scores, plus `far_scores.csv`:

| column | meaning |
|---|---|
| `video` | video filename (no extension) |
| `pct_no_face` | % of sampled frames with no detected face (excluded from FAR columns) |
| `FAR_weighted` | per-video mean of the frame-level weighted score (**primary**) |
| `FAR_unweighted` | per-video mean of the plain equal-weight region average |
| `FAR_median` | per-video median of the frame-level weighted score |
| `far_lbrow` … `far_mouth` | per-video mean visibility of each region |

## Model

- Backbone: `vit_base_patch16_dinov3.lvd1689m`, frozen, mean of the last four blocks.
- Head: per-region spatial attention over the token grid, 6 region outputs.
- Training: 10,098 human-annotated face crops (infants, parents, adolescents;
  317 participants). Held-out GroupKFold accuracy vs human annotators:
  MAE 0.042, Spearman rho 0.89.
- Cropping is done internally (square box with a 20% margin, black-padded,
  resized to 256px), so the rect does not need to be the exact crop.
- Normalisation: ImageNet mean/std, stored in the checkpoint.

## Layout

```
face-analysis-readiness/
├── far/
│   ├── model.py     # DINOv3 backbone + attention head
│   ├── scorer.py    # FAR: crop + forward -> score (weighted_far aggregate)
│   ├── video.py     # video list -> per-video far_scores.csv (YOLO detection)
│   └── cli.py       # command-line entry, one face
├── weights/
│   ├── occ_dinov3_D_alldata.pt   # trained head
│   └── yolov8n-face.pt           # face detector for far.video
└── requirements.txt
```

Formerly published as `face-visibility` (FV); `from far import FaceVisibility`
still works as an alias of `FAR`.
