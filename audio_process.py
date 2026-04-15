"""Обработка голоса через FFmpeg (должен быть в PATH)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np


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


def decode_to_wav(input_path: Path, wav_path: Path, *, sr: int = 16000) -> None:
    """Декодирует любые telegram voice форматы в mono wav для анализа."""
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError("FFmpeg не найден в PATH.")

    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sr),
        str(wav_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip() or "неизвестная ошибка FFmpeg"
        raise RuntimeError(f"FFmpeg завершился с ошибкой при декодировании: {err}")


def analyze_voice(input_path: Path) -> dict:
    """
    Быстрый акустический анализ: высота (F0), громкость, паузы/темп (прибл.).
    Возвращает метрики, пригодные для подсказок.
    """
    tmp_wav = input_path.with_suffix(".analysis.wav")
    sr = 16000
    decode_to_wav(input_path, tmp_wav, sr=sr)

    try:
        y, _sr = librosa.load(tmp_wav, sr=sr, mono=True)
        if y.size == 0:
            raise RuntimeError("Пустой аудиофайл.")

        duration_s = float(len(y) / sr)

        # RMS (громкость) в dBFS приближённо относительно max(|y|)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=256)[0]
        rms = np.maximum(rms, 1e-8)
        rms_db = 20.0 * np.log10(rms)
        rms_db_mean = float(np.mean(rms_db))
        rms_db_p5 = float(np.percentile(rms_db, 5))
        rms_db_p95 = float(np.percentile(rms_db, 95))
        dyn_range_db = float(rms_db_p95 - rms_db_p5)

        # Паузы: считаем "тишину" по порогу энергии относительно 90 перцентиля
        thr = float(np.percentile(rms, 90) * 0.15)
        silent_mask = rms < thr
        silence_ratio = float(np.mean(silent_mask))

        # Pitch (F0) по YIN на участке голоса
        f0 = librosa.yin(
            y,
            fmin=70,
            fmax=300,
            sr=sr,
            frame_length=2048,
            hop_length=256,
        )
        # Фреймы "голос" там, где энергия выше порога
        voiced = ~silent_mask[: f0.shape[0]]
        f0_voiced = f0[voiced]
        f0_voiced = f0_voiced[np.isfinite(f0_voiced)]
        if f0_voiced.size < 10:
            f0_hz_median = None
            f0_hz_std = None
            f0_hz_p10 = None
            f0_hz_p90 = None
        else:
            f0_hz_median = float(np.median(f0_voiced))
            f0_hz_std = float(np.std(f0_voiced))
            f0_hz_p10 = float(np.percentile(f0_voiced, 10))
            f0_hz_p90 = float(np.percentile(f0_voiced, 90))

        # Приближённый "темп": средняя длина пауз и число пауз/сек
        silent = silent_mask.astype(np.int8)
        changes = np.diff(silent)
        pause_starts = np.where(changes == 1)[0]
        pause_ends = np.where(changes == -1)[0]
        # выравниваем пары
        if pause_ends.size and pause_starts.size:
            if pause_ends[0] < pause_starts[0]:
                pause_ends = pause_ends[1:]
            if pause_starts.size > pause_ends.size:
                pause_starts = pause_starts[: pause_ends.size]
        pause_count = int(min(pause_starts.size, pause_ends.size))
        pause_durations = []
        hop_s = 256.0 / sr
        for i in range(pause_count):
            pause_durations.append(float((pause_ends[i] - pause_starts[i]) * hop_s))
        pause_mean_s = float(np.mean(pause_durations)) if pause_durations else 0.0
        pauses_per_min = float(pause_count / max(duration_s, 1e-3) * 60.0)

        return {
            "duration_s": duration_s,
            "rms_db_mean": rms_db_mean,
            "dyn_range_db": dyn_range_db,
            "silence_ratio": silence_ratio,
            "pause_mean_s": pause_mean_s,
            "pauses_per_min": pauses_per_min,
            "f0_hz_median": f0_hz_median,
            "f0_hz_std": f0_hz_std,
            "f0_hz_p10": f0_hz_p10,
            "f0_hz_p90": f0_hz_p90,
        }
    finally:
        try:
            tmp_wav.unlink(missing_ok=True)
        except Exception:
            pass
