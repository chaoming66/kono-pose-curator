"""
agent.py — Main orchestrator

Flow per /run:
  1. Load taste profile
  2. Fetch Pixiv images
  3. Qwen judges each image → filter low quality
  4. Qwen generates 5 differentiated prompts per image
  5. GPT Image 2 generates variants
  6. Push to Telegram
  7. On 👍👎 feedback → update taste profile via Qwen
"""

import os
import json
import random
import asyncio
import logging
import aiohttp
from functools import wraps
from pathlib import Path
from datetime import datetime
import sqlite3
from datetime import datetime, timedelta

from pixivpy3 import AppPixivAPI
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters
from openai import AsyncOpenAI
from dotenv import load_dotenv
load_dotenv()


from llm_judge import judge_image, update_taste

# ─────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────
CONFIG = {
    "PIXIV_REFRESH_TOKEN": os.getenv("PIXIV_REFRESH_TOKEN", "YOUR_PIXIV_REFRESH_TOKEN"),
    "TELEGRAM_BOT_TOKEN":  os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN"),
    "TELEGRAM_CHAT_ID":    os.getenv("TELEGRAM_CHAT_ID", "YOUR_CHAT_ID"),
    "OPENAI_API_KEY":      os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_KEY"),

    "BATCH_SIZE": 5,
    "MAX_PAGES_PER_ILLUST": 3,
    "MIN_YEAR": 2023,

    "SAVE_DIR":         Path("./reference_approved"),
    "TEMP_DIR":         Path("./reference_temp"),
    "STATE_FILE":       Path("./agent_state.json"),
    "TASTE_FILE":       Path("./taste_profile.json"),
    "FEEDBACK_LOG":     Path("./feedback_history.json"),
    "PIXIV_OFFSETS":    Path("./pixiv_offsets.json"),
    "PIXIV_OFFSET_STEP": 30,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

def authorized_only(handler):
    @wraps(handler)
    async def wrapper(update, context, *args, **kwargs):
        chat = update.effective_chat
        if chat is None or str(chat.id) != str(CONFIG["TELEGRAM_CHAT_ID"]):
            log.warning(f"Unauthorized access from chat_id={chat.id if chat else 'None'}")
            return
        return await handler(update, context, *args, **kwargs)
    return wrapper

# ─────────────────────────────────────────
# PERSISTENCE
# ─────────────────────────────────────────
def load_json(path: Path, default: dict | list) -> dict | list:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default

def save_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

DEFAULT_TAGS = ["セクシー", "色気", "ポーズ集", "フェティッシュ", "撫媚"]

def load_taste() -> dict:
    return load_json(CONFIG["TASTE_FILE"], {
        "liked_elements": [],
        "disliked_elements": [],
        "suggested_tags": DEFAULT_TAGS,
        "style_notes": "",
        "min_score_threshold": 6,
        "preferences": {}
    })

def load_state() -> dict:
    return load_json(CONFIG["STATE_FILE"], {"pending": {}})

def load_feedback() -> list:
    return load_json(CONFIG["FEEDBACK_LOG"], [])

# ─────────────────────────────────────────
# PIXIV FETCHER
# ─────────────────────────────────────────
SEEN_DB = Path("./seen_ids.db")

def init_seen_db():
    conn = sqlite3.connect(SEEN_DB)
    conn.execute("CREATE TABLE IF NOT EXISTS seen (illust_id TEXT PRIMARY KEY, seen_at TIMESTAMP)")
    conn.commit()
    conn.close()

def is_seen(illust_id: int) -> bool:
    conn = sqlite3.connect(SEEN_DB)
    row = conn.execute("SELECT 1 FROM seen WHERE illust_id=?", (illust_id,)).fetchone()
    conn.close()
    return row is not None

def mark_seen(illust_id: int):
    conn = sqlite3.connect(SEEN_DB)
    conn.execute("INSERT OR IGNORE INTO seen VALUES (?, CURRENT_TIMESTAMP)", (illust_id,))
    conn.commit()
    conn.close()

def cleanup_seen(days: int = 90):
    conn = sqlite3.connect(SEEN_DB)
    cutoff = (datetime.now() - timedelta(days=days)).isoformat()
    deleted = conn.execute("DELETE FROM seen WHERE seen_at < ?", (cutoff,)).rowcount
    conn.commit()
    conn.close()
    if deleted:
        log.info(f"Cleaned up {deleted} old seen_ids (older than {days} days)")

def _try_download_illust(api, illust, collected: list, prefix: str = "pixiv") -> bool:
    """Download all pages of an illust into collected. Returns True if at least one page added."""
    if illust.x_restrict != 0:
        return False
    if datetime.fromisoformat(illust.create_date).year < CONFIG["MIN_YEAR"]:
        return False
    if is_seen(illust.id):
        log.info(f"Skipping seen: {illust.id}")
        return False

    pages = illust.meta_pages or []
    mark_seen(illust.id)
    added = False

    if pages:
        for page_idx, page in enumerate(pages[:CONFIG["MAX_PAGES_PER_ILLUST"]]):
            if len(collected) >= CONFIG["BATCH_SIZE"]:
                break
            path = CONFIG["TEMP_DIR"] / f"{prefix}_{illust.id}_p{page_idx}.jpg"
            if path.exists():
                collected.append(path)
                added = True
                continue
            url = page.image_urls.large or page.image_urls.medium
            api.download(url, path=str(CONFIG["TEMP_DIR"]), name=path.name)
            collected.append(path)
            added = True
    else:
        path = CONFIG["TEMP_DIR"] / f"{prefix}_{illust.id}.jpg"
        if path.exists():
            collected.append(path)
            added = True
        else:
            url = illust.meta_single_page.get("original_image_url") or \
                  illust.image_urls.large or illust.image_urls.medium
            api.download(url, path=str(CONFIG["TEMP_DIR"]), name=path.name)
            collected.append(path)
            added = True

    if added:
        log.info(f"Fetched {prefix} id={illust.id} pages={max(1, min(len(pages), CONFIG['MAX_PAGES_PER_ILLUST']))}")
    return added


def fetch_pixiv_images(tags: list[str]) -> list[Path]:
    init_seen_db()
    api = AppPixivAPI()
    api.auth(refresh_token=CONFIG["PIXIV_REFRESH_TOKEN"])
    CONFIG["TEMP_DIR"].mkdir(parents=True, exist_ok=True)

    offsets = load_json(CONFIG["PIXIV_OFFSETS"], {})
    collected = []

    # Shuffle tags so we don't always start with the same one,
    # and cap per-tag pulls so multiple tags contribute to each run.
    shuffled_tags = list(tags)
    random.shuffle(shuffled_tags)
    per_tag_limit = max(1, -(-CONFIG["BATCH_SIZE"] // max(1, len(shuffled_tags))))

    for tag in shuffled_tags:
        if len(collected) >= CONFIG["BATCH_SIZE"]:
            break
        tag_start_count = len(collected)
        try:
            offset = offsets.get(tag, 0)
            result = api.search_illust(
                tag,
                search_target="partial_match_for_tags",
                sort="popular_desc",
                offset=offset,
            )

            illusts = result.illusts or []
            if not illusts:
                # Wrap around to top — we ran off the end
                log.info(f"Tag '{tag}' offset={offset} empty, resetting to 0")
                offsets[tag] = 0
                continue

            for illust in illusts:
                if len(collected) - tag_start_count >= per_tag_limit:
                    break
                if len(collected) >= CONFIG["BATCH_SIZE"]:
                    break
                _try_download_illust(api, illust, collected, prefix="pixiv")

            offsets[tag] = offset + CONFIG["PIXIV_OFFSET_STEP"]
        except Exception as e:
            log.warning(f"Tag '{tag}' fetch failed: {e}")

    if len(collected) < CONFIG["BATCH_SIZE"]:
        try:
            rank_offset = offsets.get("__ranking__", 0)
            result = api.illust_ranking(mode="day", offset=rank_offset)
            illusts = result.illusts or []
            if not illusts:
                log.info(f"Ranking offset={rank_offset} empty, resetting to 0")
                offsets["__ranking__"] = 0
            else:
                for illust in illusts:
                    if len(collected) >= CONFIG["BATCH_SIZE"]:
                        break
                    _try_download_illust(api, illust, collected, prefix="pixiv_rank")
                offsets["__ranking__"] = rank_offset + CONFIG["PIXIV_OFFSET_STEP"]
        except Exception as e:
            log.warning(f"Ranking fetch failed: {e}")

    save_json(CONFIG["PIXIV_OFFSETS"], offsets)

    cleanup_seen(days=90)
    seen_names = set()
    collected = [p for p in collected if p.name not in seen_names and not seen_names.add(p.name)]
    log.info(f"Total fetched: {len(collected)}")
    return collected[:CONFIG["BATCH_SIZE"]]


# ─────────────────────────────────────────
# GPT IMAGE 2 VARIANT GENERATOR
# ─────────────────────────────────────────
async def generate_variant(source_path: Path, prompt: str, index: int) -> Path | None:
    client = AsyncOpenAI(api_key=CONFIG["OPENAI_API_KEY"])
    try:
        with open(source_path, "rb") as f:
            image_data = f.read()

        response = await client.images.edit(
            model="gpt-image-1",
            image=image_data,
            prompt=prompt,
            n=1,
            size="1024x1024",
        )
        img_url = response.data[0].url
        async with aiohttp.ClientSession() as session:
            async with session.get(img_url) as resp:
                img_bytes = await resp.read()

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = CONFIG["TEMP_DIR"] / f"variant_{source_path.stem}_{index}_{ts}.png"
        out_path.write_bytes(img_bytes)
        return out_path
    except Exception as e:
        log.error(f"generate_variant {index} failed: {e}")
        return None

# ─────────────────────────────────────────
# TELEGRAM PUSH
# ─────────────────────────────────────────
async def push_variant(bot, variant_path: Path, prompt_used: str, judge_result: dict, state: dict):
    score = judge_result.get("score", "?")
    features = ", ".join(judge_result.get("key_features", [])[:3])
    caption = (
        f"📸 Score: {score}/10\n"
        f"✨ {features}\n"
        f"🎨 {prompt_used[:80]}..."
    )
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("👍 Save", callback_data=f"save|{variant_path}|{variant_path.stem}"),
        InlineKeyboardButton("👎 Discard", callback_data=f"discard|{variant_path}|{variant_path.stem}"),
    ]])
    for attempt in range(3):
            try:
                with open(src, "rb") as f:
                    msg = await bot.send_photo(
                        chat_id=CONFIG["TELEGRAM_CHAT_ID"],
                        photo=f,
                        caption=caption,
                        reply_markup=keyboard,
                    )
                break
            except Exception as e:
                if attempt == 2:
                    log.error(f"Failed to send {src.name}: {e}")
                else:
                    log.warning(f"Retry {attempt+1}/3 for {src.name}")
                    await asyncio.sleep(2)
    # Store metadata for feedback learning
    state["pending"][str(msg.message_id)] = {
        "file_path": str(variant_path),
        "prompt_used": prompt_used,
        "judge_result": judge_result,
    }

META_DISCARD_REASONS = ["角色太幼齒", "畫風不對", "其他原因"]

# ─────────────────────────────────────────
# CALLBACK HANDLER (👍👎 and feature selection)
# ─────────────────────────────────────────
@authorized_only
async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()

    parts = query.data.split("|")
    action = parts[0]

    if action == "feature_select":
        await _handle_feature_select(query, context)
        return

    file_path = CONFIG["TEMP_DIR"] / parts[1]
    state = load_state()
    msg_id = str(query.message.message_id)
    meta = state["pending"].get(msg_id, {})
    key_features = meta.get("judge_result", {}).get("key_features", [])

    if action == "save":
        CONFIG["SAVE_DIR"].mkdir(parents=True, exist_ok=True)
        dest = CONFIG["SAVE_DIR"] / file_path.name
        if file_path.exists():
            file_path.rename(dest)
        await query.edit_message_caption(f"✅ Saved: {dest.name}")
    else:
        if file_path.exists():
            file_path.unlink()
        await query.edit_message_caption("🗑 Discarded")

    state["pending"].pop(msg_id, None)

    if action == "discard":
        all_options = META_DISCARD_REASONS + key_features[:3]
    else:
        all_options = key_features[:4]

    if all_options:
        label = "喜歡" if action == "save" else "跳過"
        buttons = [
            [InlineKeyboardButton(f[:40], callback_data=f"feature_select|{i}|{msg_id}")]
            for i, f in enumerate(all_options)
        ]
        buttons.append([InlineKeyboardButton("其他（自訂）", callback_data=f"feature_select|custom|{msg_id}")])
        buttons.append([InlineKeyboardButton("跳過", callback_data=f"feature_select|skip|{msg_id}")])
        feat_msg = await context.bot.send_message(
            chat_id=CONFIG["TELEGRAM_CHAT_ID"],
            text=f"{'👍' if action == 'save' else '👎'} 這張{label}是因為？",
            reply_markup=InlineKeyboardMarkup(buttons),
        )
        state.setdefault("feature_pending", {})[str(feat_msg.message_id)] = {
            "action": action,
            "meta": meta,
            "features": all_options,
        }
    else:
        _log_feedback(action, meta, explicit_feature=None)
        await _check_taste_update(context)

    save_json(CONFIG["STATE_FILE"], state)


async def _handle_feature_select(query, context):
    parts = query.data.split("|")
    _, idx_str, _ = parts

    state = load_state()
    feat_msg_id = str(query.message.message_id)
    pending = state.get("feature_pending", {}).get(feat_msg_id)

    if not pending:
        await query.edit_message_text("（已處理）")
        return

    action = pending["action"]
    meta = pending["meta"]
    features = pending["features"]

    if idx_str == "custom":
        state.setdefault("awaiting_custom", {})[str(query.from_user.id)] = {
            "action": action,
            "meta": meta,
        }
        state["feature_pending"].pop(feat_msg_id, None)
        save_json(CONFIG["STATE_FILE"], state)
        await query.edit_message_text("請輸入原因：")
        return

    explicit_feature = None if idx_str == "skip" else features[int(idx_str)]
    reason_type = "meta_reason" if explicit_feature in META_DISCARD_REASONS else "pose_feature"
    _log_feedback(action, meta, explicit_feature=explicit_feature, reason_type=reason_type)

    label = explicit_feature if explicit_feature else "（跳過）"
    await query.edit_message_text(f"✓ 記錄：{label}")

    state["feature_pending"].pop(feat_msg_id, None)
    save_json(CONFIG["STATE_FILE"], state)

    await _check_taste_update(context)


@authorized_only
async def handle_text_input(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = str(update.effective_user.id)
    state = load_state()

    awaiting = state.get("awaiting_custom", {}).get(user_id)
    if not awaiting:
        return

    custom_text = update.message.text.strip()
    action = awaiting["action"]
    meta = awaiting["meta"]

    reason_type = "meta_reason" if custom_text in META_DISCARD_REASONS else "pose_feature"
    _log_feedback(action, meta, explicit_feature=custom_text, reason_type=reason_type)

    state["awaiting_custom"].pop(user_id, None)
    save_json(CONFIG["STATE_FILE"], state)

    await update.message.reply_text(f"✓ 記錄：{custom_text}")
    await _check_taste_update(context)


async def _check_taste_update(context):
    feedback = load_feedback()
    if len(feedback) % 10 == 0 and len(feedback) > 0:
        taste = load_taste()
        updated = update_taste(taste, feedback[-20:])
        save_json(CONFIG["TASTE_FILE"], updated)
        new_tags = updated.get("suggested_tags", [])
        await context.bot.send_message(
            chat_id=CONFIG["TELEGRAM_CHAT_ID"],
            text=f"🧠 Taste profile updated!\nNew suggested tags: {', '.join(new_tags[:5])}"
        )


def _log_feedback(action: str, meta: dict, explicit_feature: str | None = None, reason_type: str | None = None):
    judge_result = meta.get("judge_result", {})
    if not judge_result and not explicit_feature:
        log.warning(f"Skipping empty feedback: action={action} (no judge_result, no explicit_feature)")
        return

    feedback = load_feedback()
    entry = {
        "action": action,
        "judge_result": judge_result,
        "prompt_used": meta.get("prompt_used", ""),
        "timestamp": datetime.now().isoformat(),
    }
    if explicit_feature:
        entry["explicit_feature"] = explicit_feature
        entry["reason_type"] = reason_type or "pose_feature"
    feedback.append(entry)
    save_json(CONFIG["FEEDBACK_LOG"], feedback)

# ─────────────────────────────────────────
# /run COMMAND
# ─────────────────────────────────────────
@authorized_only
async def handle_run(update: Update, context: ContextTypes.DEFAULT_TYPE):
    bot = context.bot
    taste = load_taste()
    state = load_state()

    tags = taste.get("suggested_tags") or DEFAULT_TAGS
    if context.args:
        tags = context.args

    await update.message.reply_text(
        f"🔍 Fetching from tags: {', '.join(tags[:4])}...\n"
        f"Min score threshold: {taste.get('min_score_threshold', 6)}/10"
    )

    loop = asyncio.get_event_loop()
    images = await loop.run_in_executor(None, fetch_pixiv_images, tags)

    if not images:
        await update.message.reply_text("❌ No images fetched.")
        return

    await update.message.reply_text(f"✅ 抓了 {len(images)} 張圖. 跑 Qwen 分析中...")

    # 從所有 feedback 統計 explicit 原因，加進 taste（只在記憶體，不存檔）
    from collections import Counter
    all_feedback = load_feedback()
    taste["top_explicit_liked"] = [f for f, _ in Counter(
        f["explicit_feature"] for f in all_feedback
        if f["action"] == "save" and f.get("explicit_feature")
    ).most_common(6)]
    taste["top_explicit_disliked"] = [f for f, _ in Counter(
        f["explicit_feature"] for f in all_feedback
        if f["action"] == "discard" and f.get("explicit_feature")
    ).most_common(6)]
    recent = all_feedback[-10:]

    passed = 0
    rejected = 0
    seen_this_run = set()

    for src in images:
        if src.name in seen_this_run:
            log.warning(f"Duplicate in images list, skipping: {src.name}")
            continue
        seen_this_run.add(src.name)

        judge = await loop.run_in_executor(None, judge_image, src, taste, recent)
        if judge is None:
          log.warning(f"Judge returned None for {src.name}, skipping")
          continue
        threshold = taste.get("min_score_threshold", 6)

        score = judge.get("score", 0)
        features = judge.get("key_features", [])
        description = judge.get("pose_description", "")[:120]
        reason = judge.get("reason", "")[:80]

        if not judge["worth_generating"] or score < threshold:
            rejected += 1
            await bot.send_message(
                chat_id=CONFIG["TELEGRAM_CHAT_ID"],
                text=(
                    f"⏭ Skipped: {src.name}\n"
                    f"⭐ Score: {score}/10\n"
                    f"❌ Reason: {reason}"
                )
            )
            continue

        passed += 1
        features_str = ", ".join(features[:4]) if features else "none"
        caption = (
            f"📸 {src.name}\n"
            f"⭐ Score: {score}/10\n"
            f"✨ Features: {features_str}\n"
            f"📝 {description}"
        )

        file_key = src.stem  # 只用檔名不含路徑

        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("👍 Save", callback_data=f"save|{src.name}"),
            InlineKeyboardButton("👎 Discard", callback_data=f"discard|{src.name}"),
        ]])

        msg = None
        for attempt in range(3):
            try:
                with open(src, "rb") as f:
                    msg = await bot.send_photo(
                        chat_id=CONFIG["TELEGRAM_CHAT_ID"],
                        photo=f,
                        caption=caption,
                        reply_markup=keyboard,
                    )
                break
            except Exception as e:
                if attempt == 2:
                    log.error(f"Failed to send {src.name}: {e}")
                else:
                    log.warning(f"Retry {attempt+1}/3 for {src.name}")
                    await asyncio.sleep(2)

        if msg is None:
            continue

        state["pending"][str(msg.message_id)] = {
            "file_path": src.name,
            "prompt_used": "original",
            "judge_result": judge,
        }
        save_json(CONFIG["STATE_FILE"], state)  # save immediately so callbacks can find it
        await asyncio.sleep(0.3)
    await update.message.reply_text(
        f"🎨 Done!\n"
        f"✅ Passed: {passed}/{len(images)}\n"
        f"⏭ Skipped: {rejected} (score too low)\n"
        f"Review above 👆"
    )
    

# ─────────────────────────────────────────
# /taste COMMAND — show current profile
# ─────────────────────────────────────────
@authorized_only
async def handle_taste(update: Update, context: ContextTypes.DEFAULT_TYPE):
    taste = load_taste()
    feedback = load_feedback()
    tags = ", ".join(taste.get("suggested_tags", [])[:8]) or "using defaults"
    threshold = taste.get("min_score_threshold", 6)

    # 直接從 feedback 統計 explicit features
    from collections import Counter
    liked_counts = Counter(
        f["explicit_feature"] for f in feedback
        if f["action"] == "save" and f.get("explicit_feature")
    )
    disliked_counts = Counter(
        f["explicit_feature"] for f in feedback
        if f["action"] == "discard" and f.get("explicit_feature")
    )

    def fmt_counts(counter, n=6):
        if not counter:
            return "尚無"
        return "\n".join(f"  {feat} x{cnt}" for feat, cnt in counter.most_common(n))

    await update.message.reply_text(
        f"🎨 Taste Profile\n\n"
        f"👍 常按原因（共{sum(liked_counts.values())}次）：\n{fmt_counts(liked_counts)}\n\n"
        f"👎 常跳過原因（共{sum(disliked_counts.values())}次）：\n{fmt_counts(disliked_counts)}\n\n"
        f"🏷 Tags: {tags}\n"
        f"📊 Min score: {threshold}/10\n\n"
        f"Feedbacks logged: {len(feedback)}"
    )

# ─────────────────────────────────────────
# /reset_taste COMMAND
# ─────────────────────────────────────────
@authorized_only
async def handle_reset_taste(update: Update, context: ContextTypes.DEFAULT_TYPE):
    CONFIG["TASTE_FILE"].unlink(missing_ok=True)
    CONFIG["FEEDBACK_LOG"].unlink(missing_ok=True)
    await update.message.reply_text("🔄 Taste profile and feedback history reset.")

# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
def main():
    for d in [CONFIG["SAVE_DIR"], CONFIG["TEMP_DIR"]]:
        d.mkdir(parents=True, exist_ok=True)

    app = Application.builder().token(CONFIG["TELEGRAM_BOT_TOKEN"]).concurrent_updates(True).build()
    app.add_handler(CommandHandler("run", handle_run))
    app.add_handler(CommandHandler("taste", handle_taste))
    app.add_handler(CommandHandler("reset_taste", handle_reset_taste))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_input))

    log.info("Pixiv Pose Agent (LLM-driven) started.")
    log.info("Commands: /run [tags] | /taste | /reset_taste")
    app.run_polling()

if __name__ == "__main__":
    main()
