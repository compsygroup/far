"""FAR (Face Analysis Readiness) scorer: (frame, face rect) -> score in [0, 1]."""
import os
import threading

import cv2
import numpy as np
import torch

from far.model import DinoV3OcclusionNet, REGIONS

_HERE = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_CKPT = os.environ.get(
    "FAR_CKPT",
    os.path.join(os.path.dirname(_HERE), "weights", "occ_dinov3_D_alldata.pt"))

MARGIN, SIZE = 0.20, 256

# Region weights for the primary (weighted) FAR score: a weighted geometric mean,
# so a covered mouth cannot be masked by otherwise-visible regions.
# Order matches REGIONS: lbrow, rbrow, leye, reye, nose, mouth.
WEIGHTS = np.array([0.5, 0.5, 2.0, 2.0, 1.0, 3.0], np.float32)
WEIGHTS /= WEIGHTS.sum()
EPS = 0.01


def weighted_far(region_scores):
    """Weighted geometric mean over the 6 region visibilities -> scalar in [0, 1]."""
    v = np.clip(np.asarray(region_scores, np.float32), 0.0, 1.0)
    return float(np.exp((np.log(v + EPS) * WEIGHTS).sum(-1)) - EPS)


def _square_crop(img, x1, y1, x2, y2, margin=MARGIN, size=SIZE):
    """Square crop around the face with a margin, black-padded past the frame edge."""
    H, W = img.shape[:2]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(x2 - x1, y2 - y1) * (1 + 2 * margin) / 2.0
    sx1, sy1 = int(round(cx - half)), int(round(cy - half))
    sx2, sy2 = int(round(cx + half)), int(round(cy + half))
    pl, pt = max(0, -sx1), max(0, -sy1)
    pr, pb = max(0, sx2 - W), max(0, sy2 - H)
    patch = img[max(0, sy1):min(H, sy2), max(0, sx1):min(W, sx2)]
    if patch.size == 0:
        return None
    if pl or pt or pr or pb:
        patch = cv2.copyMakeBorder(patch, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


class FAR:
    """Loads the model once; call score()/regions_score() per face rect (x, y, w, h)."""

    def __init__(self, ckpt=_DEFAULT_CKPT, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.net = DinoV3OcclusionNet(model_name=ck["model_name"], tap=ck["tap"]).to(self.device)
        self.net.load_state_dict(ck["head_state"], strict=False)
        self.net.eval()
        self.mean = np.array(ck["mean"], np.float32) * 255.0
        self.std = np.array(ck["std"], np.float32) * 255.0
        self.regions = ck.get("regions", REGIONS)

    def _prep(self, crop_bgr):
        im = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        return torch.from_numpy((im - self.mean) / self.std).permute(2, 0, 1)

    @torch.no_grad()
    def _forward(self, frame_bgr, x, y, w, h):
        crop = _square_crop(frame_bgr, x, y, x + w, y + h)
        if crop is None:
            return None
        t = self._prep(crop)
        return torch.sigmoid(self.net(t.unsqueeze(0).to(self.device))).cpu().numpy()[0]

    @torch.no_grad()
    def forward_crops(self, crops_bgr):
        """Batch of prepared 256px crops -> (N, 6) region visibilities."""
        batch = torch.stack([self._prep(c) for c in crops_bgr])
        return torch.sigmoid(self.net(batch.to(self.device))).cpu().numpy()

    def score(self, frame_bgr, x, y, w, h, weighted=True):
        """FAR score in [0, 1] for the face at (x, y, w, h); nan if rect is off-frame.

        weighted=True (default): weighted geometric mean over regions (mouth 3,
        eyes 2, nose 1, brows 0.5). weighted=False: plain mean of the 6 regions.
        """
        o = self._forward(frame_bgr, x, y, w, h)
        if o is None:
            return float("nan")
        return weighted_far(o) if weighted else float(o.mean())

    def regions_score(self, frame_bgr, x, y, w, h):
        """Per-region visibility dict, or None."""
        o = self._forward(frame_bgr, x, y, w, h)
        if o is None:
            return None
        return {r: float(v) for r, v in zip(self.regions, o)}


# Backwards-compatible alias for the old facevis API.
FaceVisibility = FAR

_default = None
_lock = threading.Lock()


def score(frame_bgr, x, y, w, h, weighted=True, ckpt=None, device=None):
    """Convenience wrapper over a single cached FAR instance."""
    global _default
    with _lock:
        if _default is None:
            _default = FAR(ckpt or _DEFAULT_CKPT, device)
    return _default.score(frame_bgr, x, y, w, h, weighted=weighted)
