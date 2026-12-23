"""A loop laid out as a strip, because a still tells you nothing about how it arrives and leaves.
  python -m lab strip piece [every=2] [cell=300] [columns=8]"""
import sys
import cv2, numpy as np
import lab


def poses(folder, every_third=True):
    """The poses of a finished loop. The film holds each one for three frames; take the middle one."""
    v = cv2.VideoCapture(str(folder / "loop.mp4")); F = []
    while True:
        ok, f = v.read()
        if not ok: break
        F.append(f)
    return F[1::3] if every_third else F


def main():
    key, *rest = sys.argv[1:]; st, cell, cols = [int(x) for x in rest] + [2, 300, 8][len(rest):]
    folder = lab.find(key); F = poses(folder)
    T = [cv2.resize(F[i], (cell, cell * F[i].shape[0] // F[i].shape[1]), interpolation=cv2.INTER_AREA) for i in range(0, len(F), st)]
    for i, t in zip(range(0, len(F), st), T): cv2.putText(t, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3); cv2.putText(t, str(i), (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    while len(T) % cols: T.append(np.zeros_like(T[0]))
    p = lab.SCRATCH / f"{folder.name}-strip.jpg"; cv2.imwrite(str(p), np.vstack([np.hstack(T[j:j + cols]) for j in range(0, len(T), cols)])); print(len(F), "poses ->", p)


if __name__ == "__main__": main()
