"""FAR score for one face in an image: python -m far.cli IMAGE X Y W H [--regions]"""
import argparse
import sys

import cv2

from far.scorer import FAR


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="far", description="FAR (Face Analysis Readiness) score for one face (frame + x y w h).")
    ap.add_argument("image", help="path to an image frame (may contain multiple faces)")
    ap.add_argument("x", type=int)
    ap.add_argument("y", type=int)
    ap.add_argument("w", type=int)
    ap.add_argument("h", type=int)
    ap.add_argument("--unweighted", action="store_true",
                    help="plain mean of the 6 regions instead of the weighted FAR")
    ap.add_argument("--regions", action="store_true", help="also print per-region visibility")
    ap.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    args = ap.parse_args(argv)

    frame = cv2.imread(args.image)
    if frame is None:
        print(f"error: could not read image {args.image}", file=sys.stderr)
        return 1

    m = FAR(device=args.device)
    print(f"{m.score(frame, args.x, args.y, args.w, args.h, weighted=not args.unweighted):.6f}")
    if args.regions:
        r = m.regions_score(frame, args.x, args.y, args.w, args.h)
        if r:
            print(" ".join(f"{k}={v:.3f}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
