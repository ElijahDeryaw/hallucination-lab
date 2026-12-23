"""Details at full size. Most faults are invisible in a study and obvious here.
  python -m lab peek footsteps 7,14,35 460 1120 860 1420 1.6"""
import runpy
import sys
import cv2, numpy as np
import lab
from lab import kit


def main():
    key, poses, *v = sys.argv[1:]; x0, y0, x1, y1 = map(int, v[:4]); z = float(v[4]) if len(v) > 4 else 1.0
    folder = lab.find(key); sys.path.insert(0, str(folder)); frame = runpy.run_path(str(folder / "piece.py"), run_name="peek")["frame"]
    T = [cv2.resize(frame(int(p))[y0:y1, x0:x1], None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) for p in poses.split(",")]; cols = min(len(T), 3)
    while len(T) % cols: T.append(np.zeros_like(T[0]))
    p = lab.SCRATCH / f"peek-{x0}-{y0}.jpg"; kit.save(np.clip(np.vstack([np.hstack(T[i:i + cols]) for i in range(0, len(T), cols)]), 0, 1), p); print(p)
