# face-visibility (FV)

A face-visibility scorer: given a video frame and one face rectangle, it returns a
single **FV score in `[0, 1]`** (1 = fully visible, 0 = fully occluded). It is a
DINOv3 occlusion model — the frozen `DINOv3 ViT-B/16` backbone (variant-D:
mean of the last-4 blocks) with a small trained per-region head.

One frame in, one score out. There is no detection or tracking here — you supply
the face rectangle (e.g. from the `facetrack` pipeline / bitbox rects).

## Install

```bash
pip install -r requirements.txt      # install torch for your CUDA first
```

The trained head (`weights/occ_dinov3_D_alldata.pt`, ~0.8 MB) ships with the repo.
On first run, `timm` downloads the frozen DINOv3 ViT-B backbone (~86 MB) from the
HuggingFace hub.

## Usage

Python:

```python
import cv2
from facevis import FaceVisibility

fv = FaceVisibility()                       # loads the model once
frame = cv2.imread("frame.jpg")             # full frame (may contain many faces)
s = fv.score(frame, x, y, w, h)             # bitbox rect -> float in [0,1]

# optional per-region breakdown
regions = fv.regions_score(frame, x, y, w, h)
# {'lbrow':.., 'rbrow':.., 'leye':.., 'reye':.., 'nose':.., 'mouth':..}
```

One-shot convenience (cached model):

```python
from facevis import score
s = score(frame, x, y, w, h)
```

Command line:

```bash
python -m facevis.cli frame.jpg 641 61 275 435
python -m facevis.cli frame.jpg 641 61 275 435 --regions
```

## Interface

| | |
|---|---|
| **Input** | full frame (BGR ndarray) + one face rect `x, y, w, h` (bitbox format) |
| **Output** | single float in `[0, 1]` (mean of 6 region visibilities); `nan` if the rect is fully off-frame |
| **Cropping** | done internally — square box + **20% margin**, resized to 256px. The rect need not be the exact crop. |
| **Multiple faces** | fine — the frame may contain several faces; only the region under the rect is scored |

## Model

- Backbone: `vit_base_patch16_dinov3.lvd1689m` (frozen), tap = mean of last-4 blocks.
- Head: per-region spatial attention → 6 region-visibility outputs (`lbrow, rbrow,
  leye, reye, nose, mouth`); the reported score is their mean.
- Normalisation: ImageNet mean/std (stored in the checkpoint).

## Layout

```
face-visibility/
├── facevis/
│   ├── model.py     # DINOv3 occlusion net (backbone + attention head)
│   ├── scorer.py    # FaceVisibility: crop + forward -> score
│   └── cli.py       # command-line entry
├── weights/
│   └── occ_dinov3_D_alldata.pt   # trained head (committed)
└── requirements.txt
```
