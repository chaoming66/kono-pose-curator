"""
llm_judge.py — Gemini 2.0 Flash via OpenRouter (OpenAI-compatible)

Responsibilities:
  1. judge_image()      — score image, decide if worth showing to user
  2. generate_prompts() — create 5 differentiated variant prompts
  3. update_taste()     — learn from 👍👎 history, update liked/disliked elements
"""

import os
import json
import base64
import io
import logging
from pathlib import Path
import traceback

from openai import OpenAI
from PIL import Image
from dotenv import load_dotenv
load_dotenv()

log = logging.getLogger(__name__)

LLAMA_SERVER_BASE = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
VISION_MODEL = os.getenv("LLM_VISION_MODEL", "qwen3vl")
TEXT_MODEL = os.getenv("LLM_TEXT_MODEL", VISION_MODEL)


def _client() -> OpenAI:
    return OpenAI(base_url=LLAMA_SERVER_BASE, api_key="none")


def _encode_image(path: Path) -> str:
    """Convert image to JPEG and encode as base64 (handles WebP, PNG, etc.)"""
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_json(raw: str) -> dict | list:
    raw = raw.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(raw)


# ─────────────────────────────────────────
# 1. IMAGE JUDGE
# ─────────────────────────────────────────
def judge_image(image_path: Path, taste_profile: dict, recent_feedback: list = []) -> dict:
    """
    Analyze a Pixiv image and decide if it's worth showing to the user.

    Returns:
        {
            "score": 0-10,
            "worth_generating": bool,
            "pose_description": str,
            "key_features": [str],
            "reason": str
        }
    """
    client = _client()

    taste_summary = taste_profile.get("style_notes", "") or json.dumps(
        taste_profile.get("preferences", {}), ensure_ascii=False
    )

    top_explicit_liked = taste_profile.get("top_explicit_liked", [])
    top_explicit_disliked = taste_profile.get("top_explicit_disliked", [])

    explicit_context = ""
    if top_explicit_liked or top_explicit_disliked:
        explicit_context = f"""
使用者明確表達的喜好（直接影響評分）：

👍 常見喜歡原因（圖中有這些請加分）：
{chr(10).join(f'- {f}' for f in top_explicit_liked) if top_explicit_liked else '- 尚無'}

👎 常見不喜歡原因（圖中有這些請扣分或拒絕）：
{chr(10).join(f'- {f}' for f in top_explicit_disliked) if top_explicit_disliked else '- 尚無'}
"""

    liked_recent = [
        f["judge_result"].get("pose_description", "")[:80]
        for f in recent_feedback if f["action"] == "save"
    ][-5:]
    disliked_recent = [
        f["judge_result"].get("pose_description", "")[:80]
        for f in recent_feedback if f["action"] == "discard"
    ][-5:]

    recent_context = ""
    if liked_recent or disliked_recent:
        recent_context = f"""
最近按👍的圖（學習這些特徵）：
{chr(10).join(f'- {d}' for d in liked_recent) if liked_recent else '- 尚無'}

最近按👎的圖（避免這些特徵）：
{chr(10).join(f'- {d}' for d in disliked_recent) if disliked_recent else '- 尚無'}
"""

    threshold = taste_profile.get("min_score_threshold", 6)

    prompt = f"""你是一位專業的姿勢參考圖策展人，服務對象是繪製成熟、撫媚但SFW女性角色的動漫插畫師。

分析這張圖片，評估它作為姿勢參考的價值。

當前畫師品味檔案：
{taste_summary}
{explicit_context}
{recent_context}

畫師目前的最低接受分數為 {threshold}。低於此分數的圖將被自動跳過。

只用JSON回覆，格式如下：
{{
    "score": <整數 0-10>,
    "worth_generating": <score >= {threshold} 時為 true>,
    "pose_description": "<詳細描述姿勢：身體角度、重心分佈、四肢位置、視線方向、表情、構圖>",
    "key_features": ["<特徵1>", "<特徵2>", "<特徵3>"],
    "reason": "<給出此分數的原因>"
}}

直接拒絕 — 0-2分：背面圖、全身照（頭到腳都可見無zoom）、幼齒/孩童體型、平胸孩童比例、完全對稱呆板站姿
低分 — 3-5分：全身但有動態、靜態普通姿勢、成熟角色但無特別之處
好 — 6-7分：正面或四分之三角度、腰部以上構圖、成熟體型、至少1個動態特徵
高分 — 8-10分，需3個以上：後仰、露腋下、重心偏移、腰部以上特寫、女人味曲線、撫媚視線、自我觸碰（手放臉/頸/髮）
"""

    try:
        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{_encode_image(image_path)}"
                        }
                    },
                    {"type": "text", "text": prompt}
                ]
            }],
            temperature=0.3,
            max_tokens=600,
        )
        raw = response.choices[0].message.content.strip()
        result = _parse_json(raw)
        log.info(f"Judge: {image_path.name} score={result['score']} worth={result['worth_generating']}")
        return result
    except Exception as e:
        log.error(f"judge_image failed: {e}")
        log.error(traceback.format_exc())
        return {
            "score": 5,
            "worth_generating": True,
            "pose_description": "Unable to analyze",
            "key_features": [],
            "reason": f"LLM error: {e}"
        }


# ─────────────────────────────────────────
# 2. VARIANT PROMPT GENERATOR
# ─────────────────────────────────────────
def generate_prompts(judge_result: dict, taste_profile: dict) -> list[str]:
    """
    Generate 5 differentiated variant prompts based on pose analysis.
    Returns: list of 5 prompt strings for GPT Image
    """
    client = _client()

    pose_desc = judge_result.get("pose_description", "")
    key_features = judge_result.get("key_features", [])
    liked_elements = taste_profile.get("liked_elements", [])
    disliked_elements = taste_profile.get("disliked_elements", [])

    prompt = f"""You are generating image editing prompts for GPT Image.

Original pose analysis:
- Description: {pose_desc}
- Key features: {', '.join(key_features)}

Artist preferences:
- Liked: {', '.join(liked_elements) if liked_elements else 'not yet established'}
- Disliked: {', '.join(disliked_elements) if disliked_elements else 'none'}

Generate exactly 5 DIFFERENT variant prompts. Each must change a different aspect:
1. Camera angle variation (different perspective)
2. Weight shift / balance change
3. Hand/arm repositioning
4. Head tilt / gaze direction change
5. Combined subtle changes toward artist preferences

Rules:
- Keep SFW level identical to original
- Anime illustration style
- No text, no watermarks
- Each prompt must be genuinely different from the others
- Each prompt should be 2-3 sentences

Respond ONLY in JSON:
{{
    "prompts": [
        "<prompt 1>",
        "<prompt 2>",
        "<prompt 3>",
        "<prompt 4>",
        "<prompt 5>"
    ]
}}
"""

    try:
        response = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=600,
        )
        raw = response.choices[0].message.content.strip()
        result = _parse_json(raw)
        prompts = result["prompts"][:5]
        log.info(f"Generated {len(prompts)} variant prompts")
        return prompts
    except Exception as e:
        log.error(f"generate_prompts failed: {e}")
        return [
            "Vary the camera angle slightly to a 3/4 view. Keep the pose SFW. Anime style.",
            "Shift the character's weight to the opposite hip, creating a new S-curve. Anime style.",
            "Reposition the arms: one hand touches the hair, the other rests at the side. Anime style.",
            "Change the head tilt and gaze direction to look slightly upward. Anime style.",
            "Combine a slight camera pull-back with a softer shoulder angle. Anime style.",
        ]


# ─────────────────────────────────────────
# 3. TASTE UPDATER
# ─────────────────────────────────────────
def update_taste(taste_profile: dict, feedback_history: list[dict]) -> dict:
    """
    Learn from 👍👎 history and update liked/disliked elements + style_notes.
    Does NOT touch suggested_tags (manage manually in taste_profile.json).
    """
    if not feedback_history:
        return taste_profile

    client = _client()

    liked = [f for f in feedback_history if f["action"] == "save"]
    disliked = [f for f in feedback_history if f["action"] == "discard"]

    liked_descriptions = [d for f in liked[-10:] if (d := f.get("judge_result", {}).get("pose_description", "").strip())]
    disliked_descriptions = [d for f in disliked[-10:] if (d := f.get("judge_result", {}).get("pose_description", "").strip())]
    liked_explicit = [f["explicit_feature"] for f in liked[-10:] if f.get("explicit_feature")]
    disliked_explicit = [f["explicit_feature"] for f in disliked[-10:] if f.get("explicit_feature")]

    prompt = f"""You are learning an anime illustrator's pose preferences from their feedback history.

APPROVED poses (👍):
{json.dumps(liked_descriptions, ensure_ascii=False, indent=2)}

REJECTED poses (👎):
{json.dumps(disliked_descriptions, ensure_ascii=False, indent=2)}

EXPLICITLY liked features (user directly selected — treat these with highest weight):
{json.dumps(liked_explicit, ensure_ascii=False)}

EXPLICITLY disliked features (user directly selected — treat these with highest weight):
{json.dumps(disliked_explicit, ensure_ascii=False)}

Current taste profile:
{json.dumps(taste_profile, ensure_ascii=False, indent=2)}

Based on this feedback pattern, identify what the artist consistently likes and dislikes.

Respond ONLY in JSON:
{{
    "liked_elements": ["<element1>", "<element2>", ...],
    "disliked_elements": ["<element1>", ...],
    "style_notes": "<brief summary of this artist's taste>"
}}
"""

    try:
        response = client.chat.completions.create(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
            max_tokens=400,
        )
        raw = response.choices[0].message.content.strip()
        updates = _parse_json(raw)

        existing_threshold = taste_profile.get("min_score_threshold", 6)
        existing_liked = taste_profile.get("liked_elements", [])
        existing_disliked = taste_profile.get("disliked_elements", [])

        taste_profile.update(updates)
        taste_profile["min_score_threshold"] = existing_threshold

        new_liked = updates.get("liked_elements", [])
        new_disliked = updates.get("disliked_elements", [])
        taste_profile["liked_elements"] = list(dict.fromkeys(new_liked + existing_liked))[:30]
        taste_profile["disliked_elements"] = list(dict.fromkeys(new_disliked + existing_disliked))[:30]

        # suggested_tags is NOT touched — manage manually in taste_profile.json

        log.info("Taste profile updated (liked/disliked elements + style_notes).")
        return taste_profile

    except Exception as e:
        log.error(f"update_taste failed: {e}")
        return taste_profile
