"""Detection filters and scoring thresholds in one place."""
from dataclasses import dataclass

from config import DANCER_COLORS, MAX_DANCERS, MAX_PLAYERS


@dataclass
class Filters:
    # Video dancer detection.
    min_height: float = 0.18      # minimum box height / frame height; below = noise
    detect_conf: float = 0.4      # minimum YOLO confidence for a person
    track_conf: float = 0.3       # minimum confidence for video tracking
    max_dancers: int = MAX_DANCERS

    # Camera player detection.
    player_min_height: float = 0.12
    max_players: int = MAX_PLAYERS

    # Keypoints below this confidence are ignored.
    kp_thr: float = 0.35

    # Pose matching.
    angle_tol: float = 10.0       # degrees with full score
    angle_zero: float = 60.0      # degrees with zero score

    # Timing and smoothing.
    time_tolerance: float = 0.4   # accepted lag behind the dancer, seconds
    smooth: float = 0.3           # 0..1; high = fast reaction, low = stable score
    score_second: float = 1.0     # how often points are accumulated


def from_args(args) -> Filters:
    filt = Filters(
        min_height=args.min_height,
        detect_conf=args.conf,
        track_conf=args.track_conf,
        max_dancers=args.dancers if args.dancers > 0 else MAX_DANCERS,
        max_players=args.players,
        kp_thr=args.kp_thr,
        angle_tol=args.angle_tolerance,
        angle_zero=args.angle_zero,
        time_tolerance=args.tolerance,
        smooth=args.smooth,
    )
    if filt.angle_zero <= filt.angle_tol:
        raise SystemExit("--angle-zero trebuie sa fie mai mare decat --angle-tolerance.")
    if not 0.0 < filt.smooth <= 1.0:
        raise SystemExit("--smooth trebuie sa fie in (0, 1].")
    if filt.max_players > 6 or filt.max_players < 1:
        raise SystemExit("--players trebuie sa fie intre 1 si 6.")
    return filt


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def select_dancers(boxes, conf, kps, ids, frame_h, filt: Filters, id2num: dict, slot_box: dict):
    """Filter video detections and keep dancer numbers stable across track ID switches."""
    cand, noise = [], []
    for i in range(len(boxes)):
        h = boxes[i, 3] - boxes[i, 1]
        if h >= filt.min_height * frame_h and conf[i] >= filt.detect_conf:
            cand.append((h * (boxes[i, 2] - boxes[i, 0]), i))
        else:
            noise.append(boxes[i])

    cand.sort(reverse=True)
    for _, i in cand[filt.max_dancers:]:
        noise.append(boxes[i])
    selected = cand[:filt.max_dancers]

    assigned = {}
    used = set()
    pending = []
    for _, i in selected:
        tid = int(ids[i]) if ids is not None else i
        num = id2num.get(tid)
        if num is not None and num not in used:
            assigned[i] = num
            used.add(num)
        else:
            pending.append(i)

    for i in pending:
        tid = int(ids[i]) if ids is not None else i
        best_num, best_iou = None, 0.0
        for num, last in slot_box.items():
            if num in used:
                continue
            iou = _iou(boxes[i], last)
            if iou > best_iou:
                best_num, best_iou = num, iou
        if best_iou < 0.25:
            best_num = next((n for n in range(1, filt.max_dancers + 1) if n not in used), None)
        if best_num is None:
            continue
        id2num[tid] = best_num
        assigned[i] = best_num
        used.add(best_num)

    dancers = []
    for _, i in selected:
        num = assigned.get(i)
        if num is None:
            continue
        slot_box[num] = boxes[i]
        dancers.append((num, boxes[i], kps[i], DANCER_COLORS[(num - 1) % len(DANCER_COLORS)]))
    dancers.sort(key=lambda d: d[0])
    return dancers, noise


def select_players(boxes, conf, kps, ids, frame_h, filt: Filters):
    """Camera detections that pass the thresholds; the manager limits their count."""
    dets = []
    for i in range(len(boxes)):
        h = boxes[i, 3] - boxes[i, 1]
        if h >= filt.player_min_height * frame_h and conf[i] >= filt.detect_conf:
            tid = int(ids[i]) if ids is not None else i
            dets.append((tid, boxes[i], kps[i]))
    return dets
