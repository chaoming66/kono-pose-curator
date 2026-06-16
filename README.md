# Kono Pose Agent

A personal AI curator that fetches visual references, learns your taste, and gets better over time — running entirely on your own hardware.

No OpenAI key. No Anthropic key. No cloud LLM in the loop.
Your data, your models, your taste profile — stays on your machine.

## What it does

1. Fetches images from Pixiv on a rotating set of tags
2. Pushes them to you via a Telegram bot
3. Records your 👍 / 👎 with optional explicit reasons ("the hips are off", "background is too busy", etc.)
4. Periodically analyzes your feedback with a local reasoning model to refine its understanding of what you want
5. Adjusts future searches based on what it learned

## Why local

Most "personal AI" tools today are thin wrappers around OpenAI or Anthropic — your data, your taste, your conversations flow through someone else's machines.

This project is a bet on the opposite direction: that you can build a useful, personalized agent using **models you run yourself**, on consumer hardware, with no API-key dependencies.

The full pipeline — image understanding, feature extraction, pattern recognition over your feedback — happens on `localhost`. Nothing about your taste profile is ever transmitted.

## Stack

| Component | Tool | Why |
|---|---|---|
| Vision LLM | Qwen3-VL-8B (GGUF Q4_K_M) | Image judging + feature extraction, fits ~6 GB VRAM |
| Reasoning LLM | Qwen3.5-35B-A3B MoE | Pattern analysis over accumulated feedback |
| LLM runtime | llama.cpp / LM Studio | OpenAI-compatible local server |
| Bot UI | Telegram | Cross-device, no UI to build |
| Image source | Pixiv via pixivpy3 | Tag-based discovery with pagination |
| State | SQLite + JSON | Zero external dependencies |

All LLM calls go to `localhost`. The only outbound traffic is to Pixiv (image source) and Telegram (UI).

## Architecture

```
                /run command
                     │
                     ▼
         ┌── Pixiv search ──┐    shuffled tags
         │  per-tag offset   │    paginated to avoid repeats
         └────────┬──────────┘
                  │
                  ▼
         ┌── Local Vision LLM ──┐
         │  scores + extracts    │
         │  pose features        │
         └────────┬──────────────┘
                  │
                  ▼
         ┌── Telegram push ──┐
         │  + 👍/👎 buttons   │
         │  + reason picker   │
         └────────┬──────────┘
                  │ user clicks
                  ▼
         ┌── Feedback log ───┐
         │  judge_result      │
         │  + explicit reason │
         └────────┬──────────┘
                  │ every N feedbacks
                  ▼
         ┌── Taste update ────┐
         │  local reasoning   │
         │  LLM finds patterns │
         └────────────────────┘
```

## Setup

Prerequisites:
- Python 3.10+
- GPU with at least 8 GB VRAM
- LM Studio (easiest) or llama.cpp built with vision support
- Telegram bot token + your chat ID
- Pixiv refresh token (see [pixivpy3 auth docs](https://github.com/upbit/pixivpy))

Install:
```bash
git clone <this repo>
cd kono_pose_agent
conda create -n kono_pose python=3.11
conda activate kono_pose
pip install -r requirements.txt
cp .env.example .env
# fill in .env with your tokens
```

Start the local LLM server:
- **LM Studio**: load Qwen3-VL-8B, start the local server (port 1234 by default), set `LLM_BASE_URL` in `.env` to match
- **llama.cpp**: edit paths in `start_server.bat` and run it

Start the bot:
```bash
python agent.py
```

Send `/run` to your bot in Telegram.

## Commands

| Command | Effect |
|---|---|
| `/run [tag1] [tag2] ...` | Fetch and judge a batch. Without args, uses learned tags. |
| `/taste` | Show current taste profile and feedback stats. |
| `/reset_taste` | Wipe taste profile and feedback history. |

## Roadmap

- [ ] Move per-image description to background (don't block `/run`)
- [ ] Semantic similarity search with local embeddings (nomic-embed-text)
- [ ] SQLite for all state (replace JSON files, eliminate race conditions)
- [ ] Optional web UI (drop the Telegram dependency for fully air-gapped use)

## Privacy notes

- **LLM inference**: all `localhost`. Nothing is sent to OpenAI, Anthropic, Google, etc.
- **Image bytes**: downloaded from Pixiv to local disk, processed by local vision model, never re-uploaded.
- **Taste profile and feedback history**: local JSON files.
- **Telegram**: messages between you and your bot go through Telegram's infrastructure — this is unavoidable for the Telegram UI. Image bytes are pushed only to your own chat. If you need zero third-party UI, the bot layer is ~200 lines and can be swapped for a local web UI.

## License

MIT.
