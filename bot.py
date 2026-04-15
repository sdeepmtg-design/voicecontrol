"""
Telegram-бот: принимает голосовое сообщение и отвечает обработанной версией.

Запуск:
  1) Установите FFmpeg (https://ffmpeg.org) и добавьте в PATH.
  2) pip install -r requirements.txt
  3) Скопируйте .env.example в .env и укажите BOT_TOKEN от @BotFather.
  4) python bot.py
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import asyncio

from audio_process import analyze_voice, ffmpeg_path, process_voice_file
from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.request import HTTPXRequest

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("voiceboost_bot")

GoalId = str

GOALS: dict[GoalId, dict[str, str]] = {
    "confidence": {"title": "Увереннее", "hint": "опора + паузы + чёткая подача"},
    "lower": {"title": "Ниже/глубже", "hint": "грудной резонанс + расслабление гортани"},
    "harder": {"title": "Жёстче/твёрже", "hint": "акценты + стабильный выдох"},
    "clear": {"title": "Чётче/дикция", "hint": "артикуляция + темп"},
    "louder": {"title": "Громче", "hint": "опора + контроль динамики"},
}

# Храним выбор цели в памяти процесса (на Render переживёт до рестарта).
USER_GOAL: dict[int, GoalId] = {}

TTS_ENABLED = (os.getenv("TTS_ENABLED") or "1").strip().lower() not in ("0", "false", "no", "off")
TTS_VOICE = (os.getenv("TTS_VOICE") or "ru-RU-DmitryNeural").strip()


def goal_keyboard(selected: GoalId | None) -> InlineKeyboardMarkup:
    rows = [
        [
            InlineKeyboardButton(
                ("✅ " if selected == "confidence" else "") + "Увереннее",
                callback_data="goal:confidence",
            ),
            InlineKeyboardButton(
                ("✅ " if selected == "lower" else "") + "Ниже",
                callback_data="goal:lower",
            ),
        ],
        [
            InlineKeyboardButton(
                ("✅ " if selected == "harder" else "") + "Жёстче",
                callback_data="goal:harder",
            ),
            InlineKeyboardButton(
                ("✅ " if selected == "clear" else "") + "Дикция",
                callback_data="goal:clear",
            ),
        ],
        [
            InlineKeyboardButton(
                ("✅ " if selected == "louder" else "") + "Громче",
                callback_data="goal:louder",
            ),
        ],
    ]
    return InlineKeyboardMarkup(rows)


def maybe_start_render_port_listener() -> None:
    """
    Render Web Service требует слушать порт из переменной PORT.
    Для polling-бота порт не нужен, поэтому поднимаем лёгкий HTTP 200.
    """
    port_raw = (os.getenv("PORT") or "").strip()
    if not port_raw:
        return

    try:
        port = int(port_raw)
    except ValueError:
        log.warning("Некорректный PORT=%r, пропускаю HTTP listener", port_raw)
        return

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            # не шумим в логах на healthcheck
            return

    def _serve() -> None:
        httpd = ThreadingHTTPServer(("0.0.0.0", port), _Handler)
        log.info("HTTP listener запущен на порту %s (Render healthcheck)", port)
        httpd.serve_forever()

    threading.Thread(target=_serve, name="render-http", daemon=True).start()


def verify_telegram_connectivity(token: str, proxy: str | None) -> None:
    """Падает с понятным сообщением, если до api.telegram.org нет доступа или токен неверный."""
    client_kw: dict = {"timeout": 30.0, "trust_env": True}
    if proxy:
        client_kw["proxy"] = proxy
    try:
        with httpx.Client(**client_kw) as client:
            resp = client.get(f"https://api.telegram.org/bot{token}/getMe")
    except httpx.RequestError as e:
        raise SystemExit(
            "Не удаётся подключиться к api.telegram.org (Telegram Bot API). "
            "Без этого бот не получит ни /start, ни другие сообщения. "
            "Включите VPN или укажите HTTPS_PROXY в .env (см. .env.example).\n"
            f"Ошибка: {e}"
        ) from e
    data = resp.json()
    if not data.get("ok"):
        raise SystemExit(
            "Telegram отклонил запрос getMe. Проверьте BOT_TOKEN в .env.\n"
            f"Ответ: {data}"
        )
    uname = (data.get("result") or {}).get("username")
    if uname:
        log.info("Токен верный, бот @%s", uname)


async def on_app_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.exception("Ошибка при обработке update: %s", context.error)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message:
        return
    uid = update.effective_user.id if update.effective_user else 0
    selected = USER_GOAL.get(uid)
    selected_title = GOALS.get(selected, {}).get("title") if selected else None
    await update.message.reply_text(
        "Пришлите голосовое сообщение — я сделаю акустический разбор и подскажу, "
        "что тренировать, чтобы голос звучал лучше.\n\n"
        f"Текущая цель: {selected_title or 'не выбрана'}\n"
        "Выберите цель кнопками ниже (можно менять в любой момент).",
        reply_markup=goal_keyboard(selected),
    )


async def on_goal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Обработчик нажатий на inline-кнопки выбора цели."""
    if not update.callback_query:
        return
    q = update.callback_query
    await q.answer()
    data = (q.data or "").strip()
    if not data.startswith("goal:"):
        return
    goal = data.split(":", 1)[1]
    if goal not in GOALS:
        await q.edit_message_text("Неизвестная цель. Нажмите /start и выберите снова.")
        return

    uid = update.effective_user.id if update.effective_user else 0
    if uid:
        USER_GOAL[uid] = goal

    title = GOALS[goal]["title"]
    hint = GOALS[goal]["hint"]
    # Пытаемся обновить клавиатуру в том же сообщении
    try:
        await q.edit_message_text(
            f"Цель выбрана: {title}\nПодсказка: {hint}\n\nПришлите голосовое для разбора.",
            reply_markup=goal_keyboard(goal),
        )
    except Exception:
        # fallback если edit не сработал (например, сообщение уже изменилось)
        await q.message.reply_text(
            f"Цель выбрана: {title}\nПодсказка: {hint}\n\nПришлите голосовое для разбора.",
            reply_markup=goal_keyboard(goal),
        )


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.voice:
        return

    voice = update.message.voice
    status = await update.message.reply_text("Анализирую голос…")

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        suffix = Path(tg_file.file_path or "voice.oga").suffix or ".oga"

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / f"in{suffix}"
            await tg_file.download_to_drive(custom_path=str(in_path))
            if not ffmpeg_path():
                await update.message.reply_text(
                    "На сервере не найден FFmpeg — без него я не смогу декодировать voice для анализа."
                )
                return

            m = analyze_voice(in_path)

            uid = update.effective_user.id if update.effective_user else 0
            goal = USER_GOAL.get(uid, "confidence")
            tips = build_voice_tips(m, goal)
            await update.message.reply_text(tips)

            if TTS_ENABLED:
                try:
                    tts_text = build_voice_exercise_script(goal)
                    with tempfile.TemporaryDirectory() as ttmp:
                        mp3_path = Path(ttmp) / "tts.mp3"
                        ogg_path = Path(ttmp) / "tts.ogg"
                        await synthesize_tts_mp3(tts_text, mp3_path)
                        mp3_to_telegram_voice(mp3_path, ogg_path)
                        with ogg_path.open("rb") as f:
                            await update.message.reply_voice(
                                voice=f,
                                read_timeout=120,
                                write_timeout=120,
                                connect_timeout=60,
                            )
                except Exception:
                    log.exception("TTS failed; continuing with text only")
    except Exception as e:  # noqa: BLE001 — показываем пользователю кратко
        log.exception("voice processing failed")
        await update.message.reply_text(f"Не получилось обработать: {e}")
    finally:
        try:
            await status.delete()
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    token = os.getenv("BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("Укажите BOT_TOKEN в файле .env (см. .env.example).")

    maybe_start_render_port_listener()

    proxy = (os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or os.getenv("ALL_PROXY") or "").strip() or None

    verify_telegram_connectivity(token, proxy)

    # Defaults in HTTPXRequest are 5s; slow or distant links to api.telegram.org often need more.
    request = HTTPXRequest(
        connect_timeout=30.0,
        read_timeout=30.0,
        write_timeout=30.0,
        pool_timeout=10.0,
        proxy=proxy,
        httpx_kwargs={"trust_env": True},
    )
    app = Application.builder().token(token).request(request).build()
    app.add_error_handler(on_app_error)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CallbackQueryHandler(on_goal, pattern=r"^goal:"))
    app.add_handler(MessageHandler(filters.VOICE, on_voice))

    log.info("Бот запущен, ожидаю обновления…")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


def _fmt_hz(x: float | None) -> str:
    return "н/д" if x is None else f"{x:.0f} Гц"


async def synthesize_tts_mp3(text: str, out_mp3: Path) -> None:
    """
    Синтез речи без ключей через Edge TTS.
    Работает при наличии исходящего доступа в интернет.
    """
    try:
        import edge_tts  # type: ignore
    except Exception as e:
        raise RuntimeError("edge-tts не установлен") from e

    communicate = edge_tts.Communicate(text=text, voice=TTS_VOICE)
    await communicate.save(str(out_mp3))


def mp3_to_telegram_voice(mp3_path: Path, ogg_path: Path) -> None:
    """Конвертирует mp3 в ogg/opus, чтобы Telegram принял как voice."""
    ff = ffmpeg_path()
    if not ff:
        raise RuntimeError("FFmpeg не найден в PATH.")
    import subprocess

    cmd = [
        ff,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(mp3_path),
        "-c:a",
        "libopus",
        "-b:a",
        "48k",
        "-vbr",
        "on",
        str(ogg_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip() or "неизвестная ошибка FFmpeg"
        raise RuntimeError(f"FFmpeg завершился с ошибкой при конвертации TTS: {err}")


def build_voice_exercise_script(goal: GoalId) -> str:
    """Короткий голосовой сценарий (пример выполнения упражнений)."""
    title = GOALS.get(goal, GOALS["confidence"])["title"]
    if goal in ("lower", "confidence"):
        return (
            f"Пример тренировки. Цель: {title}. "
            "Первое. Опора дыхания. Вдох носом. На выдохе ровное с-с-с-с в течение двадцати секунд. "
            "Повторите пять раз. "
            "Второе. Грудной резонанс. Скажите м-м-м на комфортной низкой ноте, мягко, без давления. "
            "Держите пять секунд. Повторите восемь раз. "
            "Третье. Подача. Сделайте короткую паузу и скажите фразу на ровном выдохе: "
            "«Я говорю спокойно и уверенно». Повторите десять раз."
        )
    if goal == "harder":
        return (
            f"Пример тренировки. Цель: {title}. "
            "Первое. Опора дыхания. Вдох носом. Ровное с-с-с-с двадцать секунд, пять повторов. "
            "Второе. Акценты. Произнесите фразу, выделяя ключевое слово: "
            "«Сделаем ЭТО сегодня». Затем: «Сделаем это СЕГОДНЯ». Десять повторов. "
            "Третье. Пауза и удар. Пауза три десятых секунды. Ключевое слово. Продолжение. "
            "Десять фраз."
        )
    if goal == "clear":
        return (
            f"Пример тренировки. Цель: {title}. "
            "Первое. Опора дыхания. Ровное с-с-с-с пятнадцать–двадцать секунд, пять раз. "
            "Второе. Артикуляция. Па-та-ка. Медленно и чётко. Двадцать секунд. Шесть подходов. "
            "Третье. Скороговорка. Сначала медленно, потом быстрее, сохраняя чёткость."
        )
    if goal == "louder":
        return (
            f"Пример тренировки. Цель: {title}. "
            "Первое. Опора дыхания. Ровное с-с-с-с двадцать секунд, пять повторов. "
            "Второе. Громко без крика. Читайте одну фразу чуть громче обычного, "
            "но без напряжения шеи. Десять повторов. "
            "Третье. Контроль динамики. Одна и та же фраза: тихо, нормально, громче. Три круга."
        )
    return (
        f"Пример тренировки. Цель: {title}. "
        "Сделайте опору дыхания, затем грудной резонанс, затем потренируйте паузы перед ключевыми словами."
    )


def build_voice_tips(m: dict, goal: GoalId) -> str:
    """
    Генерирует русскоязычный отчёт и упражнения.
    Это MVP: без распознавания речи, только акустика + практики.
    """
    dur = m.get("duration_s", 0.0)
    f0 = m.get("f0_hz_median")
    f0_p10 = m.get("f0_hz_p10")
    f0_p90 = m.get("f0_hz_p90")
    f0_std = m.get("f0_hz_std")
    rms_db = m.get("rms_db_mean")
    dyn = m.get("dyn_range_db")
    silence = m.get("silence_ratio")
    pause_mean = m.get("pause_mean_s")

    lines: list[str] = []
    lines.append("Разбор голоса (быстрый акустический анализ):")
    lines.append(f"- Длина: {dur:.1f} c")
    lines.append(f"- Средняя высота тона (примерно): {_fmt_hz(f0)}")
    if f0_p10 is not None and f0_p90 is not None:
        lines.append(f"- Диапазон (10–90 перцентиль): {_fmt_hz(f0_p10)} – {_fmt_hz(f0_p90)}")
    if f0_std is not None:
        lines.append(f"- Стабильность высоты (std): {f0_std:.0f} Гц")
    if isinstance(rms_db, (int, float)):
        lines.append(f"- Средняя громкость (условно): {rms_db:.1f} dB")
    if isinstance(dyn, (int, float)):
        lines.append(f"- Динамический диапазон: {dyn:.1f} dB")
    if isinstance(silence, (int, float)):
        lines.append(f"- Доля пауз/тишины: {silence*100:.0f}%")
    if isinstance(pause_mean, (int, float)) and pause_mean > 0:
        lines.append(f"- Средняя пауза: {pause_mean:.2f} c")

    lines.append("")
    goal_title = GOALS.get(goal, GOALS["confidence"])["title"]
    lines.append(f"Фокус (цель): {goal_title}")
    lines.append("Что можно улучшить:")

    # базовые эвристики по акустике
    if f0 is not None and f0 > 190:
        lines.append("- Голос звучит относительно высоко: для «увереннее/ниже» чаще всего помогает опора + грудной резонанс (без зажима).")
    elif f0 is not None and f0 < 120:
        lines.append("- Высота тона уже низкая: «твёрдость» чаще добавляют паузы, акценты и чёткая артикуляция.")
    else:
        lines.append("- База: опора + стабильный выдох + паузы (даёт ощущение уверенности).")

    if isinstance(silence, (int, float)) and silence < 0.12:
        lines.append("- Паузы короткие: добавьте микропаузу перед ключевыми словами — уверенность часто слышна в темпе.")
    if isinstance(dyn, (int, float)) and dyn < 6.0:
        lines.append("- Динамика ровная: потренируйте акценты (слегка сильнее ударные слова), но без крика.")

    lines.append("")
    lines.append("Упражнения (10 минут в день, 7–10 дней):")
    lines.append("1) Опора дыхания (2 мин): вдох носом, на выдохе ровное «сссс» 15–25 сек, 4–6 повторов.")

    if goal in ("lower", "confidence"):
        lines.append("2) Грудной резонанс (2 мин): «ммм» на комфортной низкой ноте, вибрация в груди, 6–8 повторов по 5–7 сек.")
        lines.append("3) «Низкая подача» (3 мин): 5 фраз на спокойном выдохе, не давите вниз, держите горло расслабленным.")
        lines.append("4) Паузы (3 мин): пауза 0.3–0.6 сек перед ключевыми словами, затем фраза на ровном выдохе.")
    elif goal == "harder":
        lines.append("2) Акценты (2 мин): прочитайте 10 коротких фраз, делая 1–2 слова чуть сильнее (не повышая высоту).")
        lines.append("3) «Команда» (3 мин): скажите 10 раз одну фразу (например: «Сделаем это сегодня»), каждый раз — чёткий старт на выдохе.")
        lines.append("4) Пауза-удар (3 мин): пауза 0.3 сек → ключевое слово → продолжение, 10 повторов.")
    elif goal == "clear":
        lines.append("2) Артикуляция (2 мин): «па-та-ка» в темпе 60–80 bpm, 6 подходов по 20–30 сек.")
        lines.append("3) Скороговорка (3 мин): медленно и чётко 3 раза, затем быстрее 3 раза (без повышения высоты).")
        lines.append("4) Окончания (3 мин): 10 фраз, намеренно проговаривая окончания и согласные.")
    elif goal == "louder":
        lines.append("2) «Громко без крика» (2 мин): чтение на ровном выдохе, громкость +10–20%, без напряжения шеи.")
        lines.append("3) Контроль динамики (3 мин): 5 фраз тихо → нормально → громче, 3 круга.")
        lines.append("4) Паузы (3 мин): пауза помогает говорить громче без зажима — 10 фраз с микропаузой перед ключевым словом.")
    else:
        lines.append("2) Грудной резонанс (2 мин): «ммм» на комфортной ноте, 6–8 повторов по 5–7 сек.")
        lines.append("3) Паузы (3 мин): микропаузы перед ключевыми словами, 10 фраз.")
        lines.append("4) Артикуляция (3 мин): скороговорка медленно + чётко, затем чуть быстрее.")

    lines.append("")
    lines.append("Цель можно переключать кнопками в /start и присылать новое голосовое.")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
