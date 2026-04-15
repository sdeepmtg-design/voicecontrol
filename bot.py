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

from audio_process import ffmpeg_path, process_voice_file
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

load_dotenv()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    level=logging.INFO,
)
log = logging.getLogger("voiceboost_bot")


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
    await update.message.reply_text(
        "Пришлите голосовое сообщение — я верну версию с лёгкой обработкой "
        "(ясность, компрессия, лимитер). Нужны FFmpeg и токен бота в .env."
    )


async def on_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.voice:
        return

    if not ffmpeg_path():
        await update.message.reply_text(
            "На сервере не найден FFmpeg. Установите его и добавьте в PATH."
        )
        return

    voice = update.message.voice
    status = await update.message.reply_text("Обрабатываю…")

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        suffix = Path(tg_file.file_path or "voice.oga").suffix or ".oga"

        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / f"in{suffix}"
            out_path = Path(tmp) / "out.ogg"
            await tg_file.download_to_drive(custom_path=str(in_path))
            process_voice_file(in_path, out_path)

            with out_path.open("rb") as f:
                await update.message.reply_voice(
                    voice=f,
                    read_timeout=120,
                    write_timeout=120,
                    connect_timeout=60,
                )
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
    app.add_handler(MessageHandler(filters.VOICE, on_voice))

    log.info("Бот запущен, ожидаю обновления…")
    app.run_polling(allowed_updates=Update.ALL_TYPES, drop_pending_updates=True)


if __name__ == "__main__":
    main()
