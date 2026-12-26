"""Async single-user Telegram bot for Celine ('Soso'), powered by on-demand llama-cli."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import signal
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from telegram import ReactionTypeEmoji, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from brain import (
    BASE_DIR,
    BrainConfig,
    BrainEngine,
    ModelDecision,
    _is_pure_emoji,
    _parse_iso,
    _safe_float,
    _safe_int,
    load_state,
    refresh_circadian_and_events,
    save_message,
    save_state,
)

load_dotenv(BASE_DIR / "config.env")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
# Silence noisy HTTP polling logs so Termux terminal stays readable.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("telegram").setLevel(logging.WARNING)
logger = logging.getLogger("egf.bot")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _compute_typing_duration(text: str, energy: float) -> float:
    """Proportional typing duration based on bubble length and Celine's energy."""
    if _is_pure_emoji(text):
        return random.uniform(0.7, 1.4)
    char_count = len(text)
    # Tired (low energy) types slower than alert (high energy).
    energy_factor = 1.0 + max(0.0, (70.0 - energy) / 70.0) * 0.65
    chars_per_sec = random.uniform(6.2, 8.8) / energy_factor
    base = 0.8 + (char_count / max(2.0, chars_per_sec))
    return max(0.9, min(14.0, base))


class CompanionBot:
    """Coordinates Telegram updates, debounced replies, typing pacing, and proactive loop."""

    def __init__(self, allowed_user_id: int, cfg: BrainConfig) -> None:
        self.allowed_user_id = allowed_user_id
        self.cfg = cfg
        self.brain = BrainEngine(cfg)
        self.debounce_seconds = max(0.5, _safe_float(os.getenv("BURST_DEBOUNCE_SECONDS"), 2.5))
        self.max_delay_seconds = max(5, _safe_int(os.getenv("MAX_REPLY_DELAY_SECONDS"), 90))
        self.proactive_check_minutes = max(
            10.0, _safe_float(os.getenv("PROACTIVE_CHECK_MINUTES"), 35.0)
        )

        self._pending_task: asyncio.Task[None] | None = None
        self._proactive_task: asyncio.Task[None] | None = None
        self._generation_epoch: int = 0
        self._last_user_msg_id: int | None = None
        self._chat_id: int | None = allowed_user_id

    def _is_authorized(self, update: Update) -> bool:
        user = update.effective_user
        return bool(user and user.id == self.allowed_user_id)

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        self._chat_id = update.effective_chat.id if update.effective_chat else self.allowed_user_id
        await update.effective_message.reply_text("connected. send a message whenever.")

    async def cmd_ping(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        model_ok = os.path.isfile(self.cfg.model_path) if self.cfg.model_path else False
        await update.effective_message.reply_text(
            "alive." if model_ok else "alive, but MODEL_PATH file was not found."
        )

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._is_authorized(update) or not update.effective_message:
            return
        msg = update.effective_message
        text = (msg.text or msg.caption or "").strip()
        if not text:
            return

        now = _utcnow()
        self._chat_id = msg.chat_id
        self._last_user_msg_id = msg.message_id
        self._generation_epoch += 1
        my_epoch = self._generation_epoch

        save_message(
            self.cfg.db_path,
            role="user",
            content=text,
            telegram_message_id=msg.message_id,
            timestamp=now,
        )

        # Update activity tracking immediately.
        state = load_state(self.cfg.state_path)
        refresh_circadian_and_events(state, self.cfg.timezone_name, now)
        state["activity"]["last_user_message_at"] = now.isoformat()
        state["activity"]["unread_streak"] = int(state["activity"].get("unread_streak", 0)) + 1
        save_state(state, self.cfg.state_path)

        # Debounce rapid consecutive messages into a single llama-cli invocation.
        if self._pending_task and not self._pending_task.done():
            self._pending_task.cancel()

        self._pending_task = asyncio.create_task(
            self._debounced_respond(context.application, my_epoch, msg.message_id)
        )

    async def _send_typing_for(
        self, app: Application, chat_id: int, duration: float, epoch: int | None
    ) -> bool:
        """Send Telegram typing indicator continuously for duration seconds.

        Returns False if superseded by a newer incoming user message.
        """
        remaining = max(0.0, duration)
        while remaining > 0:
            if epoch is not None and epoch != self._generation_epoch:
                return False
            try:
                await app.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except TelegramError as exc:
                logger.debug("send_chat_action failed: %s", exc)
                break
            chunk = min(4.0, remaining)
            await asyncio.sleep(chunk)
            remaining -= chunk
        return epoch is None or epoch == self._generation_epoch

    async def _sleep_interruptible(self, seconds: float, epoch: int | None) -> bool:
        remaining = max(0.0, seconds)
        while remaining > 0:
            if epoch is not None and epoch != self._generation_epoch:
                return False
            step = min(1.0, remaining)
            await asyncio.sleep(step)
            remaining -= step
        return epoch is None or epoch == self._generation_epoch

    async def _react_to_message(
        self, app: Application, chat_id: int, message_id: int, emoji: str
    ) -> bool:
        try:
            await app.bot.set_message_reaction(
                chat_id=chat_id,
                message_id=message_id,
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
            return True
        except TelegramError as exc:
            logger.debug("Reaction rejected (%s): %s", emoji, exc)
            return False

    async def _execute_decision(
        self,
        app: Application,
        decision: ModelDecision,
        state_snapshot: dict,
        *,
        is_proactive: bool,
        target_msg_id: int | None,
        epoch: int | None,
    ) -> bool:
        """Execute a ModelDecision with natural pacing and typing.

        Returns True if the action was committed (so deltas should be persisted).
        """
        if decision.failed:
            return False

        chat_id = self._chat_id or self.allowed_user_id
        energy = float(state_snapshot.get("energy", 60.0))
        delay = min(float(self.max_delay_seconds), float(max(0, decision.delay_seconds)))

        if delay > 0:
            ok = await self._sleep_interruptible(delay, epoch)
            if not ok:
                return False

        action = decision.action

        if action == "ignore":
            if not is_proactive:
                save_message(
                    self.cfg.db_path,
                    role="assistant",
                    content="",
                    action="ignore",
                )
            logger.info("Action executed: ignore (proactive=%s)", is_proactive)
            return True

        if action == "fake_type_stop":
            # Hesitation duration scales gently with energy (slower/longer when tired or conflicted).
            hesitate = max(1.8, min(8.5, 3.0 + (75.0 - energy) / 25.0))
            ok = await self._send_typing_for(app, chat_id, hesitate, epoch)
            if not ok:
                return False
            save_message(
                self.cfg.db_path,
                role="assistant",
                content="",
                action="fake_type_stop",
            )
            logger.info("Action executed: fake_type_stop (proactive=%s)", is_proactive)
            return True

        reacted = False
        if action in {"react_only", "reply_and_react"} and decision.reaction and target_msg_id:
            reacted = await self._react_to_message(app, chat_id, target_msg_id, decision.reaction)
            if action == "react_only":
                save_message(
                    self.cfg.db_path,
                    role="assistant",
                    content="",
                    reaction=decision.reaction if reacted else None,
                    action="react_only",
                )
                logger.info("Action executed: react_only (ok=%s)", reacted)
                return True

        if action in {"reply", "reply_and_react"} and decision.messages:
            sent_any = False
            for idx, bubble in enumerate(decision.messages):
                typing_secs = _compute_typing_duration(bubble, energy)
                ok = await self._send_typing_for(app, chat_id, typing_secs, epoch)
                if not ok:
                    return sent_any
                try:
                    sent = await app.bot.send_message(chat_id=chat_id, text=bubble)
                    sent_any = True
                    save_message(
                        self.cfg.db_path,
                        role="assistant",
                        content=bubble,
                        telegram_message_id=sent.message_id,
                        reaction=(decision.reaction if (idx == 0 and reacted) else None),
                        action=action,
                    )
                except TelegramError as exc:
                    logger.warning("Failed to send Telegram message: %s", exc)
                    break
                # Brief natural pause between multi-bubble texts.
                if idx < len(decision.messages) - 1:
                    pause = random.uniform(0.35, 1.35)
                    if not await self._sleep_interruptible(pause, epoch):
                        return sent_any
            logger.info(
                "Action executed: %s (%d bubbles, proactive=%s)",
                action,
                len(decision.messages),
                is_proactive,
            )
            return sent_any

        return False

    async def _debounced_respond(
        self, app: Application, epoch: int, target_msg_id: int
    ) -> None:
        try:
            await asyncio.sleep(self.debounce_seconds)
            if epoch != self._generation_epoch:
                return

            decision, state_snapshot = await self.brain.decide(is_proactive=False)
            if epoch != self._generation_epoch:
                return

            committed = await self._execute_decision(
                app,
                decision,
                state_snapshot,
                is_proactive=False,
                target_msg_id=target_msg_id,
                epoch=epoch,
            )
            if committed:
                self.brain.commit_outcome(decision, is_proactive=False)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Error handling message turn")

    def _should_consider_proactive(self, state: dict, now: datetime) -> bool:
        """Lightweight gate before waking llama-cli to preserve battery and avoid spam.

        Does NOT force when to text — only prevents unnecessary CPU wakeups when she is
        actively mid-chat, far above natural daily closeness pacing, or mid-cooldown.
        """
        activity = state["activity"]
        rel = state["relationship"]
        hidden = state["hidden"]

        last_user = _parse_iso(activity.get("last_user_message_at"))
        last_bot = _parse_iso(activity.get("last_bot_message_at"))
        last_proactive = _parse_iso(activity.get("last_proactive_at"))

        # Need at least one prior interaction before initiating spontaneously.
        if last_user is None and last_bot is None:
            return False

        # Never interrupt active back-and-forth chatter.
        if last_user and (now - last_user).total_seconds() < 35 * 60:
            return False
        if last_bot and (now - last_bot).total_seconds() < 60 * 60:
            return False
        if last_proactive and (now - last_proactive).total_seconds() < 2.5 * 3600:
            return False

        # Respect cooling-off silence after major friction.
        cd_dt = _parse_iso(hidden.get("conflict_cooldown_until"))
        if cd_dt and cd_dt > now:
            return False

        # Soft ceiling scaled smoothly by affection, familiarity, energy, and discomfort.
        closeness = (
            float(rel.get("affection", 0.0)) * 0.45
            + float(rel.get("familiarity", 0.0)) * 0.35
            + float(rel.get("trust", 0.0)) * 0.20
        )
        energy = float(state.get("energy", 60.0))
        fear = float(rel.get("fear_or_discomfort", 0.0))
        if fear >= 40.0 or energy < 18.0:
            return False

        daily_ceiling = 1
        if closeness >= 72.0:
            daily_ceiling = 4
        elif closeness >= 50.0:
            daily_ceiling = 3
        elif closeness >= 28.0:
            daily_ceiling = 2

        if int(activity.get("proactive_today_count", 0)) >= daily_ceiling:
            return False

        return True

    async def proactive_loop(self, app: Application) -> None:
        """Periodically run memory decay and let Celine decide whether to text first."""
        try:
            # Small initial settle after Termux launch.
            await asyncio.sleep(20)
            while True:
                now = _utcnow()
                try:
                    self.brain.maybe_run_decay(now)
                    state = load_state(self.cfg.state_path)
                    refresh_circadian_and_events(state, self.cfg.timezone_name, now)
                    state["activity"]["last_proactive_check_at"] = now.isoformat()
                    save_state(state, self.cfg.state_path)

                    if self._should_consider_proactive(state, now):
                        epoch_before = self._generation_epoch
                        decision, state_snapshot = await self.brain.decide(
                            is_proactive=True, now_utc=now
                        )
                        if (
                            epoch_before == self._generation_epoch
                            and not decision.failed
                            and decision.action in {"reply", "fake_type_stop"}
                        ):
                            committed = await self._execute_decision(
                                app,
                                decision,
                                state_snapshot,
                                is_proactive=True,
                                target_msg_id=None,
                                epoch=epoch_before,
                            )
                            if committed:
                                self.brain.commit_outcome(decision, is_proactive=True)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("Error in proactive loop")

                # Jitter around configured interval so checks never feel robotic.
                jitter = random.uniform(0.75, 1.30)
                await asyncio.sleep(self.proactive_check_minutes * 60.0 * jitter)
        except asyncio.CancelledError:
            return

    async def post_init(self, app: Application) -> None:
        await self.brain.probe_capabilities()
        self._proactive_task = asyncio.create_task(self.proactive_loop(app))
        logger.info("Companion bot started (on-demand llama-cli mode, zero idle RAM)")

    async def post_shutdown(self, app: Application) -> None:
        for task in (self._pending_task, self._proactive_task):
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        logger.info("Companion bot shut down cleanly")


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    allowed_user_id = _safe_int(os.getenv("ALLOWED_USER_ID"), 0)

    if not token or token == "your_telegram_bot_token_here":
        raise SystemExit("Please set TELEGRAM_BOT_TOKEN in ~/egf/config.env")
    if allowed_user_id <= 0:
        raise SystemExit("Please set your numeric ALLOWED_USER_ID in ~/egf/config.env")

    cfg = BrainConfig.from_env()
    companion = CompanionBot(allowed_user_id=allowed_user_id, cfg=cfg)

    app = (
        Application.builder()
        .token(token)
        .post_init(companion.post_init)
        .post_shutdown(companion.post_shutdown)
        .build()
    )

    app.add_handler(CommandHandler("start", companion.cmd_start))
    app.add_handler(CommandHandler("ping", companion.cmd_ping))
    app.add_handler(
        MessageHandler((filters.TEXT | filters.CAPTION) & ~filters.COMMAND, companion.handle_message)
    )

    app.run_polling(
        drop_pending_updates=False,
        stop_signals=(signal.SIGINT, signal.SIGTERM),
    )


if __name__ == "__main__":
    main()
