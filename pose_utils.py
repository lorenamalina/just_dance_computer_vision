"""Pose geometry, comparison, rating and drawing helpers."""
import cv2
import numpy as np

from config import (EDGES, EDGE_SEG, GREEN, N_SEG, RED, SEGMENTS, SEG_W, WHITE,
                    YELLOW)


def features(kp, thr=0.35):
    """Unit vectors for body segments plus a validity mask."""
    vecs = np.zeros((N_SEG, 2), dtype=np.float32)
    ok = np.zeros(N_SEG, dtype=bool)
    for i, (a, b) in enumerate(SEGMENTS):
        if kp[a, 2] > thr and kp[b, 2] > thr:
            v = kp[b, :2] - kp[a, :2]
            n = np.linalg.norm(v)
            if n > 1e-3:
                vecs[i], ok[i] = v / n, True
    if all(kp[j, 2] > thr for j in (5, 6, 11, 12)):
        v = (kp[11, :2] + kp[12, :2]) / 2 - (kp[5, :2] + kp[6, :2]) / 2
        n = np.linalg.norm(v)
        if n > 1e-3:
            vecs[8], ok[8] = v / n, True
    return vecs, ok


def compare(fu, fr, filt):
    """Score 0..1 between the user pose and a dancer pose, plus per-segment scores."""
    (vu, ou), (vr, orf) = fu, fr
    m = ou & orf
    seg = np.full(N_SEG, np.nan)
    if m.sum() < 3:
        return None, seg
    dots = np.clip((vu * vr).sum(1), -1, 1)
    ang = np.degrees(np.arccos(dots))
    span = filt.angle_zero - filt.angle_tol
    s = np.clip(1 - (ang - filt.angle_tol) / span, 0, 1)
    seg[m] = s[m]
    total = float((s[m] * SEG_W[m]).sum() / SEG_W[m].sum())
    return total, seg


def seg_color(s):
    if s is None or np.isnan(s):
        return WHITE
    return GREEN if s > 0.75 else YELLOW if s > 0.45 else RED


def draw_pose(img, kp, seg_scores=None, color=WHITE, th=3, thr=0.35):
    for e, (a, b) in enumerate(EDGES):
        if kp[a, 2] > thr and kp[b, 2] > thr:
            col = color
            if seg_scores is not None and EDGE_SEG[e] is not None:
                col = seg_color(seg_scores[EDGE_SEG[e]])
            cv2.line(img, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)),
                     col, th, cv2.LINE_AA)
    for j in range(5, 17):
        if kp[j, 2] > thr:
            cv2.circle(img, tuple(kp[j, :2].astype(int)), th + 1, WHITE, -1, cv2.LINE_AA)


def text(img, s, pos, scale=0.7, col=WHITE, th=2):
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def rating_of(avg):
    if avg >= 0.85:
        return "PERFECT", GREEN
    if avg >= 0.70:
        return "SUPER", (80, 255, 160)
    if avg >= 0.55:
        return "GOOD", YELLOW
    if avg >= 0.40:
        return "OK", (0, 160, 255)
    return "X", RED


def stars_of(pct):
    return 5 if pct >= 85 else 4 if pct >= 70 else 3 if pct >= 55 else 2 if pct >= 40 else 1


def result_arr(res):
    """Extract numpy arrays from an Ultralytics result."""
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3)), None
    boxes = res.boxes.xyxy.cpu().numpy()
    conf = res.boxes.conf.cpu().numpy()
    kps = res.keypoints.data.cpu().numpy()
    ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else None
    return boxes, conf, kps, ids
