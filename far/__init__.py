"""far — FAR (Face Analysis Readiness) scorer.

Score how analysis-ready (visible / unoccluded) a single face is, given the frame
and a bitbox rectangle:

    from far import FAR
    m = FAR()                                   # loads the model once
    s = m.score(frame_bgr, x, y, w, h)          # -> float in [0, 1], weighted FAR
    s = m.score(frame_bgr, x, y, w, h, weighted=False)   # plain region mean

or the one-shot convenience (cached model):

    from far import score
    s = score(frame_bgr, x, y, w, h)

No rect yet? The bundled detector can find one (needs ultralytics):

    from far import detect_face
    s = m.score(frame_bgr, *detect_face(frame_bgr))

Whole videos (YOLO face detection per sampled frame):

    python -m far.video --list videos.txt --out output/
"""
from far.scorer import FAR, FaceVisibility, score, weighted_far  # noqa: F401
from far.detect import detect_face, detect_faces  # noqa: F401

__version__ = "1.1.0"
__all__ = ["FAR", "FaceVisibility", "score", "weighted_far",
           "detect_face", "detect_faces"]
