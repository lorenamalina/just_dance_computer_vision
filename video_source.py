"""Video source: YouTube download, device selection and audio playback."""
import hashlib
import os
import shutil
import signal
import subprocess
import sys
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse


def pick_device():
    try:
        import torch
        if torch.cuda.is_available():
            return 0
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _clean_youtube_url(source):
    """Keep only the video id so playlist/index parameters are ignored."""
    try:
        parsed = urlparse(source)
    except ValueError:
        return source
    host = parsed.netloc.lower()
    if host.endswith("youtu.be"):
        vid = parsed.path.strip("/").split("/")[0]
        return f"https://youtu.be/{vid}" if vid else source
    if "youtube.com" in host:
        vid = dict(parse_qsl(parsed.query)).get("v")
        if vid:
            return urlunparse(parsed._replace(query=urlencode({"v": vid}), fragment=""))
    return source


def _js_runtime():
    for name in ("deno", "node"):
        if shutil.which(name):
            return name
    return None


def get_video(source, cache_dir="videos"):
    """Return a local video path, downloading the source from YouTube if needed."""
    if os.path.exists(source):
        return source
    source = _clean_youtube_url(source)
    os.makedirs(cache_dir, exist_ok=True)
    key = hashlib.md5(source.encode()).hexdigest()[:10]
    out = os.path.join(cache_dir, f"yt_{key}.mp4")
    if os.path.exists(out):
        return out
    print("[*] Descarc videoclipul de pe YouTube...")
    base = [sys.executable, "-m", "yt_dlp", "--no-playlist", "-o", out]
    js = _js_runtime()
    if js:
        base += ["--js-runtimes", js]
    attempts = [
        ["-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]",
         "--merge-output-format", "mp4"],
        ["-f", "b[ext=mp4]/b"],
        ["-f", "bv*+ba/b", "--merge-output-format", "mp4"],
    ]
    for extra in attempts:
        if subprocess.call(base + extra + [source]) == 0 and os.path.exists(out):
            return out
    sys.exit("Nu am putut descarca videoclipul. Verifica linkul / instaleaza ffmpeg si yt-dlp.")


def _atempo_filter(speed):
    """Build an atempo chain; each stage accepts 0.5..2.0."""
    parts, s = [], float(speed)
    while s < 0.5:
        parts.append("atempo=0.5")
        s /= 0.5
    while s > 2.0:
        parts.append("atempo=2.0")
        s /= 2.0
    parts.append(f"atempo={s:.6f}")
    return ",".join(parts)


def start_audio(video_path, start, speed=1.0):
    """Start ffplay at `start`, optionally at a playback speed; None if ffplay is missing."""
    if not shutil.which("ffplay"):
        print("[!] ffplay nu e instalat -> video fara sunet (instaleaza ffmpeg pentru muzica).")
        return None
    cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-ss", str(start)]
    if speed != 1.0:
        cmd += ["-af", _atempo_filter(speed)]
    cmd.append(video_path)
    return subprocess.Popen(cmd)


def pause_audio(proc):
    """Suspend ffplay while the game is paused."""
    if proc is not None and hasattr(signal, "SIGSTOP"):
        try:
            proc.send_signal(signal.SIGSTOP)
        except OSError:
            pass


def resume_audio(proc):
    """Resume ffplay from where it was suspended."""
    if proc is not None and hasattr(signal, "SIGCONT"):
        try:
            proc.send_signal(signal.SIGCONT)
        except OSError:
            pass


def stop_audio(proc):
    if proc is not None:
        resume_audio(proc)
        proc.terminate()
