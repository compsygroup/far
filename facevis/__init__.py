"""facevis — DINOv3 face-visibility (FV) scorer.

Score how visible a single face is, given the frame and a bitbox rectangle:

    from facevis import FaceVisibility
    fv = FaceVisibility()                       # loads the model once
    s = fv.score(frame_bgr, x, y, w, h)         # -> float in [0, 1]

or the one-shot convenience (cached model):

    from facevis import score
    s = score(frame_bgr, x, y, w, h)
"""
from facevis.scorer import FaceVisibility, score  # noqa: F401

__version__ = "0.1.0"
__all__ = ["FaceVisibility", "score"]
