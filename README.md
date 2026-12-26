# Celine ("Soso") — Lightweight Termux Telegram Companion

A single-user Telegram AI companion bot designed for **Termux on Android** (tuned for Snapdragon 8 Gen 3, 12GB RAM) using Python, SQLite, and on-demand `llama-cli`. Each response launches `llama-cli`, generates a strict JSON decision, exits immediately, and holds **zero model RAM while idle**.

## Folder Structure

```text
~/egf/
├── bot.py       # Async Telegram bot, burst debounce, typing pacing, reactions, proactive loop
├── brain.py     # Persona prompt, hidden internal dynamics, SQLite memory store, llama-cli runner
├── config.env   # Bot token, allowed user ID, GGUF model path, tuning flags
├── state.json   # Persistent mood, energy, evolving life events, continuous relationship floats
├── memory.db    # SQLite chat history (messages) and decaying long-term facts (memories)
└── README.md    # Setup & launch instructions
```

## Termux Setup

1. **Update packages and install Python + `llama-cpp`:**
   ```bash
   pkg update && pkg upgrade -y
   pkg install python llama-cpp -y
   ```

2. **Install Python dependencies:**
   ```bash
   pip install python-telegram-bot python-dotenv
   ```

3. **Download a 3B–4B `Q4_K_M` GGUF model** into `~/models/` (for example: Qwen2.5-3B-Instruct, Qwen3-4B, or Llama-3.2-3B-Instruct quantized to `Q4_K_M`).

4. **Edit `~/egf/config.env`:**
   - `TELEGRAM_BOT_TOKEN` — token from `@BotFather`
   - `ALLOWED_USER_ID` — your numeric Telegram ID from `@userinfobot`
   - `MODEL_PATH` — absolute path to your `.gguf` model file
   - Optional: adjust `LLAMA_THREADS` (`6` is usually optimal on Snapdragon 8 Gen 3 for speed without heavy thermal throttling).

5. **Run the bot:**
   ```bash
   cd ~/egf
   python bot.py
   ```

   To keep it running reliably in the background on Android:
   ```bash
   termux-wake-lock
   python bot.py
   ```
   *(Optionally run it inside `tmux` or `screen` and disable Android battery optimization for Termux.)*

## Notes

- **Zero idle RAM:** `llama-cli` runs as a short-lived subprocess per decision and exits immediately afterward. An async lock ensures rapid messages never spawn two model processes at once.
- **Flag auto-detection:** At startup, `brain.py` inspects `llama-cli --help` once and automatically picks the JSON constraint and single-turn flags supported by your installed Termux `llama-cpp` build (`--json-schema` or `--grammar-file` fallback, `--single-turn` or `-no-cnv`, `--system-prompt-file` when supported).
- **Privacy & immersion:** Only `ALLOWED_USER_ID` can interact with the bot; hidden persona traits and internal repair/cooldown variables are never sent to Telegram or printed in logs.
- **Resetting:** To start completely fresh, stop the bot, delete `memory.db`, and restore the initial `state.json`.
