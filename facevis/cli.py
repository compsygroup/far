"""FV score for one face in an image: python -m facevis.cli IMAGE X Y W H [--regions]"""
import argparse
import sys

import cv2

from facevis.scorer import FaceVisibility


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="facevis", description="Face-visibility score for one face (frame + x y w h).")
    ap.add_argument("image", help="path to an image frame (may contain multiple faces)")
    ap.add_argument("x", type=int)
    ap.add_argument("y", type=int)
    ap.add_argument("w", type=int)
    ap.add_argument("h", type=int)
    ap.add_argument("--regions", action="store_true", help="also print per-region visibility")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    args = ap.parse_args(argv)

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"error: could not read image {args.image}", file=sys.stderr)
        return 1

    fv = FaceVisibility(device=args.device)
    print(f"{fv.score(frame, args.x, args.y, args.w, args.h):.6f}")
    if args.regions:
        r = fv.regions_score(frame, args.x, args.y, args.w, args.h)
        if r:
            print(" ".join(f"{k}={v:.3f}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
