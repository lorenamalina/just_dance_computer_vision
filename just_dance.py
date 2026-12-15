#!/usr/bin/env python3
"""Just Dance AI multiplayer entry point."""
import argparse

from game import run


def build_parser():
    ap = argparse.ArgumentParser(description="Just Dance AI multiplayer")
    ap.add_argument("source", help="link YouTube sau fisier video local")
    ap.add_argument("--dancers", type=int, default=0,
                    help="nr. maxim de dansatori din video (0 = automat, max 6)")
    ap.add_argument("--players", type=int, default=4,
                    help="nr. maxim de jucatori simultan din camera (1..6)")
    ap.add_argument("--min-height", type=float, default=0.18,
                    help="inaltimea minima a unui dansator ca fractie din ecran")
    ap.add_argument("--camera", type=int, default=0, help="indexul camerei")
    ap.add_argument("--start", type=float, default=0.0, help="secunda de start a videoclipului")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="viteza videoclipului (1 = normal, 0.75 = mai incet, 1.25 = mai repede)")
    ap.add_argument("--tolerance", type=float, default=0.4,
                    help="secunde de intarziere acceptate fata de dansator")
    ap.add_argument("--angle-tolerance", type=float, default=10.0,
                    help="grade in care pozitia e considerata perfecta")
    ap.add_argument("--angle-zero", type=float, default=60.0,
                    help="grade la care un segment primeste 0 puncte")
    ap.add_argument("--smooth", type=float, default=0.3,
                    help="netezirea scorului (0..1; mare = reactie rapida)")
    ap.add_argument("--conf", type=float, default=0.4,
                    help="increderea minima YOLO pentru o persoana")
    ap.add_argument("--track-conf", type=float, default=0.3,
                    help="increderea minima la tracking-ul din video")
    ap.add_argument("--kp-thr", type=float, default=0.35,
                    help="increderea minima pentru un keypoint")
    ap.add_argument("--model-video", default="yolo11s-pose.pt")
    ap.add_argument("--model-cam", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--imgsz-cam", type=int, default=480,
                    help="rezolutia de inferenta pentru camera; mai mare = mai exact la maini, mai lent")
    ap.add_argument("--swap-sides", action="store_true",
                    help="foloseste daca vrei sa te misti in oglinda fata de dansator")
    ap.add_argument("--no-mirror", action="store_true", help="nu oglindi imaginea camerei")
    return ap


if __name__ == "__main__":
    run(build_parser().parse_args())
