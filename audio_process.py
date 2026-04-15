"""Обработка голоса через FFmpeg (должен быть в PATH)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def process_voice_file(input_path: Path, output_path: Path) -> None:
    """
    Цепочка для «ясности» речи: лёгкий high-pass, небольшой presence-EQ,
    мягкий лимитер. Выход — Ogg Opus (как у Telegram voice).
    """
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError(
            "FFmpeg не найден в PATH. Установите FFmpeg и перезапустите терминал."
        )

    # Ясность речи + мягкая выравнивка громкости + лимитер
    af = (
        "highpass=f=90,"
        "equalizer=f=3500:width_type=h:width=600:g=3.5,"
        "dynaudnorm=f=200:g=9,"
        "alimiter=limit=0.95:attack=5:release=50.0"
    )

    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-af",
        af,
        "-c:a",
        "libopus",
        "-b:a",
        "64k",
        "-vbr",
        "on",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip() or "неизвестная ошибка FFmpeg"
        raise RuntimeError(f"FFmpeg завершился с ошибкой: {err}")
