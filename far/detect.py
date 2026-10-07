"""Face-rect utility: find face rectangles to feed into FAR.score().

Uses the bundled yolov8n-face detector (lazy-loaded, cached). Needs the optional
`ultralytics` dependency; the core scorer stays detection-free without it.

    from far import detect_face, FAR
    m = FAR()
    rect = detect_face(frame)            # (x, y, w, h) of the best face, or None
    if rect:
        s = m.score(frame, *rect)
"""
import os
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_PT = os.environ.get(
    "FAR_YOLO", os.path.join(os.path.dirname(_HERE), "weights", "yolov8n-face.pt"))

_det = None
_lock = threading.Lock()


def _detector(device=None):
    global _det
    with _lock:
        if _det is None:
            from ultralytics import YOLO
            _det = YOLO(YOLO_PT)
    return _det


def detect_faces(frame_bgr, conf=0.25, device=None):
    """All face rects in the frame, best first: list of (x, y, w, h, confidence)."""
    r = _detector()(frame_bgr, conf=conf, verbose=False, device=device)[0]
    out = []
    for box, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = box
        out.append((int(x1), int(y1), int(x2 - x1), int(y2 - y1), float(c)))
    return sorted(out, key=lambda t: -t[4])


def detect_face(frame_bgr, conf=0.25, device=None):
    """Highest-confidence face rect as (x, y, w, h), or None. Unpacks into score():

        s = m.score(frame, *detect_face(frame))
    """
    faces = detect_faces(frame_bgr, conf=conf, device=device)
    return faces[0][:4] if faces else None
