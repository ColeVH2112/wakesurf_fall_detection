"""Save one full-resolution frame of a CWSA pass, for a closer look than the contact sheets give.

usage: python scripts/cwsa/grab.py <id> <t_seconds> <out.jpg> [--crop x1 y1 x2 y2] [--videos data/raw/cwsa] [--no-label]

t_seconds is the ABSOLUTE video time printed on the contact-sheet tiles; the frame saved is round(t * fps), the same
frame the tile shows. --crop takes full-resolution pixel coordinates (1920x1080 for most passes) and the crop is saved
at native resolution. The time and frame number are written in the top-left corner unless --no-label.
"""
import argparse, sys
from pathlib import Path
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("t", type=float)
    ap.add_argument("out")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--videos", default="data/raw/cwsa")
    ap.add_argument("--no-label", action="store_true")
    a = ap.parse_args()
    path = Path(a.videos) / f"{a.id}.mp4"
    if not path.exists():
        sys.exit(f"no video {path}")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    f = int(round(a.t * fps))
    if not 0 <= f < n:
        sys.exit(f"t={a.t} is frame {f}, outside 0..{n - 1}")
    # seek to a little before the target, then read forward, so the frame is exact even if seeking lands on a keyframe
    start = max(f - 90, 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    if pos != start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0); pos = 0
    frame = None
    for _ in range(pos, f + 1):
        ok, frame = cap.read()
        if not ok:
            sys.exit(f"could not decode frame {f}")
    cap.release()
    if a.crop:
        x1, y1, x2, y2 = a.crop
        h, w = frame.shape[:2]
        x1, x2 = max(0, min(x1, w)), max(0, min(x2, w)); y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            sys.exit("empty crop")
        frame = frame[y1:y2, x1:x2].copy()
    if not a.no_label:
        label = f"{a.id} {f / fps:.2f}s f{f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(frame, (0, 0), (tw + 12, th + 16), (0, 0, 0), -1)
        cv2.putText(frame, label, (6, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(a.out, f"frame {f} ({f / fps:.3f} s)", frame.shape[1], "x", frame.shape[0])


if __name__ == "__main__":
    main()
