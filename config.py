"""Shared constants: COCO keypoints, body segments, colors and UI sizes."""
import numpy as np

# COCO keypoints: arms (shoulder->elbow, elbow->wrist) and legs (hip->knee, knee->ankle)
SEGMENTS = [(5, 7), (7, 9), (6, 8), (8, 10),
            (11, 13), (13, 15), (12, 14), (14, 16)]

N_SEG = 9
EDGES = SEGMENTS + [(5, 6), (11, 12), (5, 11), (6, 12)]
EDGE_SEG = list(range(8)) + [None, None, 8, 8]
L_R_SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

# Segment weights in the total score (last one is the torso).
SEG_W = np.array([1.3, 1.3, 1.3, 1.3, 1.0, 1.0, 1.0, 1.0, 0.8])

GREEN, YELLOW, RED = (80, 220, 80), (0, 220, 255), (60, 60, 255)
WHITE, GRAY = (255, 255, 255), (140, 140, 140)

DANCER_COLORS = [(255, 160, 40), (60, 200, 255), (255, 80, 200), (120, 255, 120),
                 (255, 255, 80), (200, 120, 255), (80, 255, 255), (160, 160, 255), (255, 120, 120)]

PLAYER_COLORS = [(80, 220, 80), (255, 160, 40), (60, 200, 255), (255, 80, 200),
                 (255, 255, 80), (200, 120, 255)]

DISP_H = 540
MAX_DANCERS = 6
MAX_PLAYERS = 4
