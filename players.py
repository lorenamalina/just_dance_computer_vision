"""Per-player state (score, followed dancer) and the player manager."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import PLAYER_COLORS, WHITE
from pose_utils import rating_of, stars_of


@dataclass
class Player:
    num: int
    track_id: int
    color: tuple
    follow: int = 1

    smooth: float = 0.0
    sec_scores: list = field(default_factory=list)
    all_avgs: list = field(default_factory=list)
    last_rating: tuple = ("", WHITE)
    rating_t: float = 0.0

    box: Optional[np.ndarray] = None
    kp_disp: Optional[np.ndarray] = None
    seg: Optional[np.ndarray] = None
    score: Optional[float] = None
    detected: bool = False
    last_seen: float = 0.0

    @property
    def score_pct(self):
        """Single 0..100 score: mean of per-second scores, plus the current second."""
        vals = list(self.all_avgs)
        if self.sec_scores:
            vals.append(float(np.mean(self.sec_scores)))
        return float(np.mean(vals) * 100) if vals else 0.0

    @property
    def pct(self):
        return int(round(self.score_pct))

    @property
    def stars(self):
        return stars_of(self.pct)

    def observe(self, box, kp, now):
        self.box = box
        self.kp_disp = kp
        self.detected = True
        self.last_seen = now

    def update(self, score, now, filt):
        """Add one frame score and update the exponential average."""
        val = score if score is not None else 0.0
        self.smooth = (1.0 - filt.smooth) * self.smooth + filt.smooth * val
        self.sec_scores.append(val)

    def close_second(self, now):
        """Close one second: per-second score and rating."""
        if not self.sec_scores:
            return
        avg = float(np.mean(self.sec_scores))
        self.all_avgs.append(avg)
        self.last_rating = rating_of(avg)
        self.rating_t = now
        self.sec_scores = []


class PlayerManager:
    """Map camera tracking IDs to stable player numbers 1..N."""

    def __init__(self, max_players):
        self.max_players = max_players
        self.players = {}     # num -> Player
        self.by_track = {}    # track_id -> num

    def sorted(self):
        return [self.players[n] for n in sorted(self.players)]

    def get(self, num):
        return self.players.get(num)

    def _free_num(self):
        for n in range(1, self.max_players + 1):
            if n not in self.players:
                return n
        return None

    def sync(self, detections, now):
        """Update players from current detections and return them sorted."""
        for p in self.players.values():
            p.detected = False
            p.box = None
            p.kp_disp = None

        ordered = sorted(detections, key=lambda d: (d[1][3] - d[1][1]) * (d[1][2] - d[1][0]),
                         reverse=True)[:self.max_players]
        seen = set()
        for tid, box, kp in ordered:
            seen.add(tid)
            num = self.by_track.get(tid)
            if num is not None:
                self.players[num].observe(box, kp, now)
                continue
            num = self._free_num()
            if num is None:
                continue
            player = Player(num=num, track_id=tid, color=PLAYER_COLORS[(num - 1) % len(PLAYER_COLORS)])
            player.observe(box, kp, now)
            self.players[num] = player
            self.by_track[tid] = num

        for tid, num in list(self.by_track.items()):
            player = self.players[num]
            if tid not in seen and now - player.last_seen > 3.0:
                del self.by_track[tid]
                del self.players[num]

        return self.sorted()
