"""Rendering: video panel, camera panel, multiplayer scoreboard and final screen."""
import time

import cv2
import numpy as np

from config import (DISP_H, GRAY, GREEN, RED, WHITE, YELLOW)
from pose_utils import draw_pose, text


def blank_panel(vw, vh, disp_h):
    return np.zeros((disp_h, max(1, int(vw * disp_h / max(1, vh))), 3), np.uint8)


def draw_video_panel(vframe, dancers, noise, followed, vw, vh, disp_h=DISP_H):
    if vframe is None:
        vis = blank_panel(vw, vh, disp_h)
    else:
        vis = vframe.copy()
        th = max(2, vh // 220)
        for nb in noise:
            x1, y1, x2, y2 = nb.astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), GRAY, 1)
            text(vis, "zgomot", (x1, max(15, y1 - 4)), 0.45, GRAY, 1)
        for num, box, kp, col in dancers:
            x1, y1, x2, y2 = box.astype(int)
            is_f = num in followed
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, th + (2 if is_f else 0))
            draw_pose(vis, kp, None, col, th)
            text(vis, f"DANSATOR {num}" + (" <-" if is_f else ""),
                 (x1, max(25, y1 - 8)), 0.8, col)
        vis = cv2.resize(vis, (int(vw * disp_h / vh), disp_h))

    text(vis, f"Dansatori: {len(dancers)}   Zgomot ignorat: {len(noise)}", (10, 28), 0.65, YELLOW)
    text(vis, "TAB = jucator | 1-9 = dansator | SPACE = pauza | S = scor acum | Q = iesire",
         (10, disp_h - 12), 0.52, WHITE, 1)
    return vis


def draw_pause(canvas):
    """Pause overlay on top of the last frame."""
    img = canvas.copy()
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    h, w = img.shape[:2]
    text(img, "PAUZA", (w // 2 - 130, h // 2 - 15), 2.6, YELLOW, 6)
    text(img, "SPACE = continua   |   S = scor pana acum (0-100)   |   Q = iesire",
         (w // 2 - 440, h // 2 + 55), 0.8, WHITE, 2)
    return img


def draw_snapshot(canvas, rows, now, until):
    """0..100 score at the moment S was pressed; shown for a few seconds."""
    if not rows or now >= until:
        return canvas
    img = canvas.copy()
    h, w = img.shape[:2]
    bw, bh = 700, 100 + 46 * len(rows)
    x0, y0 = (w - bw) // 2, max(20, (h - bh) // 2)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + bw, y0 + bh), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    text(img, "SCOR PANA ACUM (0-100)", (x0 + 28, y0 + 42), 0.9, YELLOW, 2)
    bar_x, bar_w = x0 + 90, bw - 330
    for i, (num, pct, color) in enumerate(rows):
        y = y0 + 88 + i * 46
        text(img, f"J{num}", (x0 + 30, y), 0.8, color, 2)
        cv2.rectangle(img, (bar_x, y - 18), (bar_x + bar_w, y), (60, 60, 60), -1)
        fill = int(bar_w * max(0, min(100, pct)) / 100)
        if fill > 0:
            cv2.rectangle(img, (bar_x, y - 18), (bar_x + fill, y), color, -1)
        text(img, f"{pct:3d}/100", (bar_x + bar_w + 16, y), 0.7, WHITE, 2)
    return img


def draw_camera_panel(cf, players, active_num, disp_h=DISP_H, mirror=True, now=None):
    now = time.time() if now is None else now
    cv = cv2.flip(cf, 1) if mirror else cf.copy()
    h, w = cf.shape[:2]

    for p in players:
        if not p.detected or p.box is None or p.kp_disp is None:
            continue
        box = p.box.copy()
        if mirror:
            box[[0, 2]] = w - box[[2, 0]]
        x1, y1, x2, y2 = box.astype(int)
        active = p.num == active_num
        cv2.rectangle(cv, (x1, y1), (x2, y2), p.color, 4 if active else 2)
        draw_pose(cv, p.kp_disp, p.seg, WHITE, 4 if active else 3)
        label = f"J{p.num} -> D{p.follow}" + ("  *" if active else "")
        text(cv, label, (x1, max(25, y1 - 8)), 0.75, p.color)

    if not any(p.detected for p in players):
        text(cv, "Nu va vad - toti jucatorii in cadru, cu tot corpul", (20, 60), 0.7, RED)

    cv = cv2.resize(cv, (int(w * disp_h / h), disp_h))

    n = len(players)
    if n:
        row_h = 22
        top = disp_h - (n * row_h + 8)
        overlay = cv.copy()
        cv2.rectangle(overlay, (0, top), (cv.shape[1], disp_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, cv, 0.45, 0, cv)
        bar_x = 104
        bar_w = max(80, cv.shape[1] - bar_x - 170)
        for i, p in enumerate(players):
            y = top + 18 + i * row_h
            active = p.num == active_num
            text(cv, f"J{p.num} D{p.follow}", (8, y), 0.5, p.color, 1)
            cv2.rectangle(cv, (bar_x, y - 12), (bar_x + bar_w, y), (60, 60, 60), -1)
            fill = int(bar_w * float(np.clip(p.smooth, 0, 1)))
            if fill > 0:
                col = GREEN if p.smooth > 0.75 else YELLOW if p.smooth > 0.45 else RED
                cv2.rectangle(cv, (bar_x, y - 12), (bar_x + fill, y), col, -1)
            text(cv, f"{p.pct}/100" + ("  *" if active else ""),
                 (bar_x + bar_w + 10, y), 0.5, WHITE, 1)

    active = next((p for p in players if p.num == active_num), None)
    if active and active.last_rating[0] and now - active.rating_t < 1.2:
        text(cv, active.last_rating[0], (cv.shape[1] // 2 - 90, 60), 1.8, active.last_rating[1], 4)
    return cv


def draw_result(players, disp_h=DISP_H):
    w = 1100
    img = np.zeros((disp_h, w, 3), np.uint8)
    text(img, "SCOR FINAL (0-100)", (w // 2 - 235, 90), 2, WHITE, 4)
    if not players:
        text(img, "Niciun jucator detectat", (w // 2 - 260, 260), 1.2, RED, 3)
        return img

    ranked = sorted(players, key=lambda p: p.score_pct, reverse=True)
    for i, p in enumerate(ranked):
        y = 175 + i * 58
        col = YELLOW if i == 0 else WHITE
        medal = "  (castigator)" if i == 0 else ""
        text(img, f"J{p.num}   scor {p.pct:>3}/100   "
                  f"{'*' * p.stars}{'-' * (5 - p.stars)}{medal}",
             (110, y), 1.0, col, 2)
    return img
