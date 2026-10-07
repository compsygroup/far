"""Per-video FAR scoring for a list of videos, via YOLO face detection.

    python -m far.video --list videos.txt --out output/

Each sampled frame (every --step frames, default 10) gets a yolov8n-face pass
(max-confidence box); the crop policy is the same one the model was trained on
(square + 20% margin, black pad, 256px). Frames with no detected face are excluded
from the FAR columns and reported as pct_no_face.

Needs the optional video dependencies: ultralytics, pandas (see requirements.txt).

  --list PATH       txt file, one video path per line (or csv with a `path` column)
  --step N          frame stride (default 10 = 2.5 Hz at 25 fps)
  --out DIR         output dir
  --shard i --nshard n   video-level sharding for multi-GPU runs (set GPU via DEV=)

Per-video npz: frames, fv (plain region mean), fvr (6 regions), fv_w (weighted FAR),
det_conf. Resumable: an existing npz is skipped. Summary: <out>/far_scores.csv
(columns: video, pct_no_face, FAR_weighted, FAR_unweighted, FAR_median,
far_lbrow .. far_mouth), rebuilt from all npz present at the end of every run.
"""
import os
import sys
import argparse
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("DEV", "0"))

import cv2
import numpy as np
import pandas as pd
import torch

from far.scorer import FAR, _square_crop, WEIGHTS, EPS
from far.model import REGIONS

cv2.setNumThreads(1)
torch.set_num_threads(4)

_HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_PT = os.environ.get(
    "FAR_YOLO", os.path.join(os.path.dirname(_HERE), "weights", "yolov8n-face.pt"))


def main(argv=None):
    from ultralytics import YOLO

    ap = argparse.ArgumentParser(prog="far.video")
    ap.add_argument("--list", required=True)
    ap.add_argument("--step", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--det-bs", type=int, default=32)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    m = FAR()
    det = YOLO(YOLO_PT)
    dev = m.device

    def detect_batch(frames):
        """Max-confidence face box per frame, or None."""
        res = det(frames, conf=a.conf, verbose=False, device=dev)
        out = []
        for r in res:
            if len(r.boxes) == 0:
                out.append(None)
                continue
            i = int(r.boxes.conf.argmax())
            out.append((r.boxes.xyxy[i].cpu().numpy(), float(r.boxes.conf[i])))
        return out

    def score_video(path, step):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return None
        frames_idx, fv_rows, confs = [], [], []
        fbuf, ibuf, cbuf = [], [], []   # pending FAR crops
        dframes, didx = [], []          # pending detection frames
        n_sampled = 0

        def flush_det():
            nonlocal dframes, didx
            if not dframes:
                return
            for j, r in enumerate(detect_batch(dframes)):
                if r is None:
                    continue
                (x1, y1, x2, y2), cf = r
                c = _square_crop(dframes[j], int(x1), int(y1), int(x2), int(y2))
                if c is not None:
                    fbuf.append(c)
                    ibuf.append(didx[j])
                    cbuf.append(cf)
            dframes, didx = [], []

        def flush_far():
            nonlocal fbuf, ibuf, cbuf
            if fbuf:
                fv_rows.append(m.forward_crops(fbuf))
                frames_idx.extend(ibuf)
                confs.extend(cbuf)
            fbuf, ibuf, cbuf = [], [], []

        fi = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if fi % step == 0:
                n_sampled += 1
                dframes.append(fr)
                didx.append(fi)
                if len(dframes) >= a.det_bs:
                    flush_det()
                if len(fbuf) >= a.bs:
                    flush_far()
            fi += 1
        cap.release()
        flush_det()
        flush_far()
        if not fv_rows:
            return n_sampled, None
        P = np.concatenate(fv_rows).astype(np.float32)
        return n_sampled, (np.array(frames_idx, np.int32), P, np.array(confs, np.float32))

    if a.list.endswith(".csv"):
        paths = pd.read_csv(a.list)["path"].dropna().astype(str).tolist()
    else:
        paths = [l.strip() for l in open(a.list) if l.strip()]
    mine = [p for i, p in enumerate(paths) if i % a.nshard == a.shard]
    print(f"[scope] {len(paths)} videos | shard {a.shard}/{a.nshard} = {len(mine)}", flush=True)

    t0, nf, done, skip = time.time(), 0, 0, 0
    for k, p in enumerate(mine):
        stem = os.path.basename(p).rsplit(".", 1)[0]
        dst = f"{a.out}/{stem}.npz"
        if os.path.exists(dst):
            skip += 1
            continue
        r = score_video(p, a.step)
        if r is None:
            print(f"  !! unreadable {p}", flush=True)
            continue
        n_sampled, payload = r
        if payload is None:
            np.savez_compressed(dst, frames=np.array([], np.int32),
                                fv=np.array([], np.float32), fvr=np.zeros((0, 6), np.float32),
                                fv_w=np.array([], np.float32),
                                det_conf=np.array([], np.float32),
                                n_sampled=n_sampled, path=p)
            print(f"  [{k+1}/{len(mine)}] {stem}: NO FACE in {n_sampled} sampled frames",
                  flush=True)
            continue
        frames, P, confs = payload
        fv_w = np.exp((np.log(np.clip(P, 0, 1) + EPS) * WEIGHTS).sum(1)) - EPS
        np.savez_compressed(dst, frames=frames, fv=P.mean(axis=1), fvr=P, fv_w=fv_w,
                            det_conf=confs, n_sampled=n_sampled, path=p,
                            regions=np.array(REGIONS))
        nf += len(frames)
        done += 1
        el = time.time() - t0
        print(f"  [{k+1}/{len(mine)}] {stem} {len(frames):5d}/{n_sampled} fr | "
              f"FAR {fv_w.mean():.3f} | {nf/max(el,1):.0f} f/s | {el/60:.1f} min", flush=True)
    print(f"[done] {done} scored, {skip} already present | {nf:,} frames in "
          f"{(time.time()-t0)/60:.1f} min -> {a.out}", flush=True)

    # rebuild summary from every npz present
    rows = []
    for f in sorted(os.listdir(a.out)):
        if not f.endswith(".npz"):
            continue
        z = np.load(f"{a.out}/{f}", allow_pickle=True)
        n_sc, n_sa = len(z["fv"]), int(z["n_sampled"])
        row = dict(video=f[:-4],
                   pct_no_face=round(100 * (1 - n_sc / max(n_sa, 1)), 1))
        if n_sc:
            row.update(FAR_weighted=round(float(z["fv_w"].mean()), 4),
                       FAR_unweighted=round(float(z["fv"].mean()), 4),
                       FAR_median=round(float(np.median(z["fv_w"])), 4))
            for j, r in enumerate(REGIONS):
                row[f"far_{r}"] = round(float(z["fvr"][:, j].mean()), 4)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(f"{a.out}/far_scores.csv", index=False)
    print(f"[summary] {len(s)} videos -> {a.out}/far_scores.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
