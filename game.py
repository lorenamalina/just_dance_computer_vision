"""Main multiplayer game loop.

"https://www.youtube.com/watch?v=fCv5q2yoqAY"

cu toleranta: python just_dance.py "https://www.youtube.com/watch?v=fCv5q2yoqAY" --players 1 --dancers 1 --imgsz 480 --imgsz-cam 640 --tolerance 1.0 --angle-tolerance 30 --angle-zero 100 --smooth 0.15 --speed 0.75

venv: source ~/projects/just_dance/.venv/bin/activate

2 players: https://www.youtube.com/watch?v=zhmuZ1Lxz0s&list=PL6BHyGoq5yjz27rvMs0X20NoCSBiWPYpy&index=3
"""
import time
from collections import deque

import cv2
import numpy as np

from config import DISP_H, L_R_SWAP, N_SEG
from filters import from_args, select_dancers, select_players
from players import PlayerManager
from pose_utils import compare, features, result_arr, text
from ui import (draw_camera_panel, draw_pause, draw_result, draw_snapshot,
                draw_video_panel)
from video_source import (get_video, pause_audio, pick_device, resume_audio,
                          start_audio, stop_audio)

SNAPSHOT_SECONDS = 4.0


def countdown(cam, win, no_mirror):
    t_end = time.time() + 4
    while time.time() < t_end:
        ok, frame = cam.read()
        if not ok:
            continue
        if not no_mirror:
            frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (int(frame.shape[1] * DISP_H / frame.shape[0]), DISP_H))
        text(frame, "Pregateste-te! Toti jucatorii in cadru, cu tot corpul vizibil",
             (20, 40), 0.8, (0, 220, 255))
        text(frame, str(int(t_end - time.time()) + 1),
             (frame.shape[1] // 2 - 30, DISP_H // 2 + 40), 4, (255, 255, 255), 6)
        cv2.imshow(win, frame)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return False
    return True


def log_line(sec_idx, dancers, noise, players):
    parts = [f"J{p.num}:{int(p.smooth * 100)}%->D{p.follow}" for p in players]
    body = " | ".join(parts) if parts else "niciun jucator"
    print(f"t={sec_idx:4d}s | dansatori: {len(dancers)} | zgomot ignorat: {len(noise)} | {body}")


def take_snapshot(players):
    """0..100 score for each player at this moment."""
    return [(p.num, p.pct, p.color) for p in players]


def print_snapshot(rows, sec_idx):
    if not rows:
        print(f"[*] Scor pana acum la t={sec_idx}s: niciun jucator detectat")
        return
    body = " | ".join(f"J{num}: {pct}/100" for num, pct, _ in rows)
    print(f"[*] Scor pana acum la t={sec_idx}s (0-100): {body}")


def run(args):
    filt = from_args(args)
    dev = pick_device()
    print(f"[*] Dispozitiv: {dev}")
    video_path = get_video(args.source)

    print("[*] Incarc modelele (la prima rulare se descarca automat)...")
    from ultralytics import YOLO
    vmodel = YOLO(args.model_video)
    cmodel = YOLO(args.model_cam)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("Nu pot deschide videoclipul.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vw, vh = int(cap.get(3)), int(cap.get(4))

    cam = cv2.VideoCapture(args.camera)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    if not cam.isOpened():
        raise SystemExit("Nu pot deschide camera.")

    win = "Just Dance AI - Multiplayer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    if not countdown(cam, win, args.no_mirror):
        cap.release()
        cam.release()
        cv2.destroyAllWindows()
        return

    audio = start_audio(video_path, args.start)
    cur = int(args.start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
    t0 = time.time()

    vframe = None
    dancers, noise = [], []
    id2num = {}
    slot_box = {}               # dancer slot -> last box
    histories = {}              # dancer number -> deque[(time, features)]
    pm = PlayerManager(filt.max_players)
    active_num = 1
    sec_start = 0.0
    last_log = -1

    def ref_num(follow):
        """Fall back to the first available dancer if the followed one is gone."""
        if histories.get(follow):
            return follow
        return min(histories) if histories else None

    players = []
    last_canvas = None
    paused = False
    pause_start = 0.0
    paused_total = 0.0
    snapshot = None
    snapshot_t = 0.0

    while True:
        if paused:
            base = last_canvas if last_canvas is not None else np.zeros((DISP_H, 960, 3), np.uint8)
            canvas = draw_pause(base)
            if snapshot and time.time() < snapshot_t + SNAPSHOT_SECONDS:
                canvas = draw_snapshot(canvas, snapshot, time.time(), snapshot_t + SNAPSHOT_SECONDS)
            cv2.imshow(win, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = False
                paused_total += time.time() - pause_start
                resume_audio(audio)
            elif key == ord("s"):
                snapshot = take_snapshot(players)
                snapshot_t = time.time()
                print_snapshot(snapshot, int(time.time() - t0 - paused_total))
            continue

        now = time.time() - t0 - paused_total
        vt = args.start + now
        target = int(vt * fps)
        if target >= nframes - 1:
            break

        # Video frame synced to real time.
        new_frame = False
        if target > cur:
            while cur < target - 1:
                cap.grab()
                cur += 1
            ok, frame = cap.read()
            cur += 1
            if not ok:
                break
            vframe, new_frame = frame, True

        if new_frame:
            res = vmodel.track(vframe, persist=True, imgsz=args.imgsz, conf=filt.track_conf,
                               verbose=False, device=dev, tracker="bytetrack.yaml")[0]
            boxes, conf, kps, ids = result_arr(res)
            dancers, noise = select_dancers(boxes, conf, kps, ids, vh, filt, id2num, slot_box)

            present = set()
            for num, _, kp, _ in dancers:
                present.add(num)
                histories.setdefault(num, deque()).append((now, features(kp, filt.kp_thr)))
            for num, hist in list(histories.items()):
                while hist and now - hist[0][0] > filt.time_tolerance:
                    hist.popleft()
                if num not in present and not hist:
                    del histories[num]

        # Camera players.
        okc, cf = cam.read()
        if not okc:
            continue
        ch, cw = cf.shape[:2]
        cres = cmodel.track(cf, persist=True, imgsz=480, conf=filt.detect_conf,
                            verbose=False, device=dev, tracker="bytetrack.yaml")[0]
        cb, cc, ck, cids = result_arr(cres)
        players = pm.sync(select_players(cb, cc, ck, cids, ch, filt), now)
        if players and active_num not in pm.players:
            active_num = players[0].num

        refs = {p.num: ref_num(p.follow) for p in players}
        followed = {n for n in refs.values() if n is not None}

        for p in players:
            ref = refs[p.num]
            p.score = None
            p.seg = np.full(N_SEG, np.nan)
            if not p.detected or p.box is None:
                if ref is not None:
                    p.update(None, now, filt)
                continue

            kp = p.kp_disp.copy()
            if args.swap_sides:
                kp[:, 0] = cw - kp[:, 0]
                kp = kp[L_R_SWAP]
            kp_disp = p.kp_disp.copy()
            if not args.no_mirror:
                kp_disp[:, 0] = cw - kp_disp[:, 0]
            p.kp_disp = kp_disp

            fu = features(kp, filt.kp_thr)
            best, best_seg = None, np.full(N_SEG, np.nan)
            if ref is not None:
                for _, ref_feat in histories.get(ref, ()):
                    score, seg = compare(fu, ref_feat, filt)
                    if score is not None and (best is None or score > best):
                        best, best_seg = score, seg
                p.update(best, now, filt)
            p.score, p.seg = best, best_seg

        if now - sec_start >= filt.score_second:
            for p in players:
                p.close_second(now)
            sec_start = now

        sec_idx = int(vt)
        if sec_idx != last_log:
            last_log = sec_idx
            log_line(sec_idx, dancers, noise, players)

        # Drawing.
        vis = draw_video_panel(vframe, dancers, noise, followed, vw, vh)
        cvp = draw_camera_panel(cf, players, active_num, mirror=not args.no_mirror, now=now)
        canvas = cv2.hconcat([vis, cvp])
        last_canvas = canvas
        if snapshot and time.time() < snapshot_t + SNAPSHOT_SECONDS:
            canvas = draw_snapshot(canvas, snapshot, time.time(), snapshot_t + SNAPSHOT_SECONDS)
        cv2.imshow(win, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord(" "):
            paused = True
            pause_start = time.time()
            pause_audio(audio)
        elif key == ord("s"):
            snapshot = take_snapshot(players)
            snapshot_t = time.time()
            print_snapshot(snapshot, sec_idx)
        elif key == 9:  # TAB
            nums = sorted(pm.players)
            if nums:
                idx = nums.index(active_num) if active_num in nums else -1
                active_num = nums[(idx + 1) % len(nums)]
        elif ord("1") <= key <= ord("9"):
            player = pm.get(active_num)
            if player is not None:
                player.follow = key - ord("0")

    # Final results.
    stop_audio(audio)
    cap.release()
    cam.release()

    players = pm.sorted()
    end_now = time.time() - t0 - paused_total
    for p in players:
        p.close_second(end_now)

    print("\n=== SCOR FINAL (0-100) ===")
    if players:
        for p in sorted(players, key=lambda x: x.score_pct, reverse=True):
            print(f"J{p.num}: scor {p.pct}/100 | {p.stars} stele | "
                  f"a urmarit dansatorul {p.follow}")
        best = max(players, key=lambda x: x.score_pct)
        print(f"Castigator: J{best.num} cu scorul {best.pct}/100")
    else:
        print("Niciun jucator detectat.")

    cv2.imshow(win, draw_result(players))
    cv2.waitKey(5000)
    cv2.destroyAllWindows()
