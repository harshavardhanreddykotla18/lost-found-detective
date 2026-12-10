"""Gemini 2.5 Flash multimodal agent with deterministic fallback."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from typing import Any

from app.security import timing_safe_equals

GEMINI_MODEL = "gemini-2.5-flash"

_STOPWORDS = {
    "a", "an", "the", "and", "or", "in", "on", "at", "to", "for", "of", "with",
    "near", "by", "from", "my", "i", "it", "is", "was", "found", "lost", "item",
    "this", "that", "very", "some", "left", "around", "about",
}

_CATEGORY_KEYWORDS = {
    "Wallet": {"wallet", "bifold", "cardholder", "purse", "leather"},
    "Keys": {"key", "keys", "keychain", "fob", "carabiner", "lanyard"},
    "Phone": {"phone", "iphone", "pixel", "samsung", "galaxy", "smartphone"},
    "Electronics": {"airpods", "earbuds", "headphones", "laptop", "macbook", "ipad", "tablet", "charger", "camera", "kindle"},
    "Bag": {"backpack", "bag", "tote", "duffel", "briefcase", "luggage", "suitcase"},
    "Eyewear": {"glasses", "sunglasses", "ray-ban", "frames", "spectacles"},
    "Watch & Jewelry": {"watch", "rolex", "apple watch", "garmin", "ring", "necklace", "bracelet", "earring"},
    "Drinkware": {"bottle", "hydroflask", "yeti", "thermos", "tumbler", "flask"},
    "ID & Cards": {"badge", "id", "passport", "license", "credit card", "transit card"},
}

_COLORS = {
    "black", "white", "gray", "grey", "silver", "gold", "blue", "navy", "red",
    "coral", "green", "emerald", "yellow", "orange", "purple", "pink", "brown",
    "tan", "beige", "rose", "clear", "transparent",
}

_BRANDS = {
    "apple", "samsung", "google", "sony", "bose", "bellroy", "coach", "nike",
    "adidas", "patagonia", "north face", "herschel", "fjallraven", "ray-ban",
    "hydroflask", "yeti", "garmin", "fossil", "anker", "kindle", "nintendo",
}


def _get_gemini_client():
    """Return a google-genai Client if GEMINI_API_KEY is configured, else None."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def _parse_json_response(text: str) -> dict[str, Any] | None:
    """Safely parse JSON from a model response, stripping markdown fences if any."""
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _tokenize(text: str) -> set[str]:
    """Extract normalized alphanumeric tokens excluding stopwords."""
    tokens = set(re.findall(r"[a-z0-9]+", (text or "").lower()))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def _fallback_extract_attributes(title: str, description: str) -> dict[str, str]:
    """Deterministic keyword-based attribute extraction."""
    combined = f"{title} {description}".lower()
    tokens = _tokenize(combined)

    category = "Other"
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(kw in combined for kw in kws):
            category = cat
            break

    found_colors = sorted(c for c in _COLORS if c in tokens)
    found_brands = sorted(b.title() for b in _BRANDS if b in combined)

    marks = []
    for cue in ("sticker", "scratch", "engraved", "initials", "crack", "tag", "patch", "ribbon", "case", "scuff"):
        if cue in combined:
            marks.append(cue)

    return {
        "category": category,
        "color": ", ".join(found_colors) if found_colors else "Unspecified",
        "brand": ", ".join(found_brands) if found_brands else "Unspecified",
        "distinctive_marks": ", ".join(marks) if marks else "None noted",
    }


def extract_attributes(
    title: str,
    description: str,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
) -> dict[str, str]:
    """Extract structured item attributes using Gemini 2.5 Flash or deterministic fallback."""
    client = _get_gemini_client()
    if client is not None:
        try:
            from google.genai import types

            prompt = (
                "Analyze this lost/found item report and return ONLY a JSON object with keys: "
                '"category", "color", "brand", "distinctive_marks". '
                "Keep each value concise (under 60 chars).\n"
                f"Title: {title}\nDescription: {description}"
            )
            contents: list[Any] = [prompt]
            if image_bytes and image_mime:
                contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))

            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            parsed = _parse_json_response(response.text or "")
            if parsed:
                return {
                    "category": str(parsed.get("category") or "Other")[:60],
                    "color": str(parsed.get("color") or "Unspecified")[:60],
                    "brand": str(parsed.get("brand") or "Unspecified")[:60],
                    "distinctive_marks": str(parsed.get("distinctive_marks") or "None noted")[:120],
                }
        except Exception:
            pass

    return _fallback_extract_attributes(title, description)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _compute_location_score(lost_item: dict[str, Any], found_item: dict[str, Any]) -> int:
    """Score location similarity (0-100) using coordinates if present and text overlap."""
    lat1, lon1 = lost_item.get("latitude"), lost_item.get("longitude")
    lat2, lon2 = found_item.get("latitude"), found_item.get("longitude")
    if None not in (lat1, lon1, lat2, lon2):
        dist = _haversine_km(float(lat1), float(lon1), float(lat2), float(lon2))
        if dist <= 0.5:
            return 98
        if dist <= 2.0:
            return 85
        if dist <= 5.0:
            return 70
        if dist <= 15.0:
            return 50
        return 25

    t1 = _tokenize(lost_item.get("location", ""))
    t2 = _tokenize(found_item.get("location", ""))
    if not t1 or not t2:
        return 50
    overlap = len(t1 & t2)
    union = len(t1 | t2)
    if overlap == 0:
        return 30
    return min(98, 45 + int((overlap / union) * 55))


def _compute_time_score(lost_time: str, found_time: str) -> int:
    """Score temporal plausibility (0-100)."""
    try:
        dt_lost = datetime.fromisoformat(lost_time.replace("Z", "+00:00"))
        dt_found = datetime.fromisoformat(found_time.replace("Z", "+00:00"))
        diff_hours = (dt_found - dt_lost).total_seconds() / 3600.0
        if diff_hours < -24:
            return 20
        abs_hours = abs(diff_hours)
        if abs_hours <= 6:
            return 96
        if abs_hours <= 24:
            return 88
        if abs_hours <= 72:
            return 75
        if abs_hours <= 168:
            return 60
        return 40
    except Exception:
        return 70


def _build_fallback_challenge(found_item: dict[str, Any]) -> str:
    """Generate a non-spoiling ownership verification question."""
    secret = (found_item.get("secret_detail") or "").strip()
    title = found_item.get("title", "this item")
    if secret:
        lower = secret.lower()
        if any(w in lower for w in ("wallpaper", "screen", "lock")):
            return f"What image or detail appears on the lockscreen/display of {title}?"
        if any(w in lower for w in ("card", "inside", "pocket", "cash", "id")):
            return f"Name a specific card, note, or item kept inside {title}."
        if any(w in lower for w in ("engrav", "initial", "sticker", "scratch", "tag")):
            return f"Describe the specific engraving, sticker, or distinctive mark on {title}."
        return f"What unique hidden detail or marking on {title} would only the owner know?"
    return f"Describe a specific identifying feature or content of {title} not mentioned in the public listing."


def _fallback_score_match(lost_item: dict[str, Any], found_item: dict[str, Any]) -> dict[str, Any]:
    """Deterministic multi-factor match scoring fallback."""
    lost_attrs = lost_item.get("attributes") or {}
    found_attrs = found_item.get("attributes") or {}

    lost_tokens = _tokenize(f"{lost_item.get('title', '')} {lost_item.get('description', '')}")
    found_tokens = _tokenize(f"{found_item.get('title', '')} {found_item.get('description', '')}")

    overlap = lost_tokens & found_tokens
    union = lost_tokens | found_tokens
    lexical = (len(overlap) / len(union)) if union else 0.0

    cat_bonus = 0.0
    if (
        lost_attrs.get("category")
        and lost_attrs.get("category") != "Other"
        and lost_attrs.get("category") == found_attrs.get("category")
    ):
        cat_bonus = 0.25

    color_bonus = 0.0
    c1 = _tokenize(lost_attrs.get("color", ""))
    c2 = _tokenize(found_attrs.get("color", ""))
    if c1 and c2 and (c1 & c2) and "unspecified" not in (c1 | c2):
        color_bonus = 0.15

    semantic_score = min(99, int((lexical * 0.75 + cat_bonus + color_bonus) * 100))
    if overlap and semantic_score < 45:
        semantic_score = min(95, 40 + len(overlap) * 12)

    location_score = _compute_location_score(lost_item, found_item)
    time_score = _compute_time_score(
        str(lost_item.get("event_time", "")),
        str(found_item.get("event_time", "")),
    )

    overall_score = int(round(semantic_score * 0.60 + location_score * 0.25 + time_score * 0.15))

    shared_words = ", ".join(sorted(overlap)[:6]) if overlap else "general category context"
    reasoning = (
        f"Deterministic Detective Analysis: Shared signals ({shared_words}). "
        f"Category match: {lost_attrs.get('category', 'Unknown')} vs {found_attrs.get('category', 'Unknown')}. "
        f"Location proximity scored {location_score}% and timeline plausibility scored {time_score}%."
    )

    return {
        "overall_score": max(0, min(100, overall_score)),
        "semantic_score": max(0, min(100, semantic_score)),
        "location_score": max(0, min(100, location_score)),
        "time_score": max(0, min(100, time_score)),
        "reasoning": reasoning,
        "challenge_question": _build_fallback_challenge(found_item),
    }


def score_match(lost_item: dict[str, Any], found_item: dict[str, Any]) -> dict[str, Any]:
    """Score Lost vs. Found similarity and generate a verification question."""
    client = _get_gemini_client()
    if client is not None:
        try:
            from google.genai import types

            prompt = (
                "You are a Lost & Found Detective AI. Compare the LOST item and FOUND item below. "
                "Return ONLY a JSON object with keys: "
                '"overall_score" (int 0-100), "semantic_score" (int 0-100), '
                '"location_score" (int 0-100), "time_score" (int 0-100), '
                '"reasoning" (concise 2-3 sentence detective log), '
                '"challenge_question" (1 specific question to verify ownership using the secret detail without revealing it).\n\n'
                f"LOST ITEM:\nTitle: {lost_item.get('title')}\nDescription: {lost_item.get('description')}\n"
                f"Location: {lost_item.get('location')}\nTime: {lost_item.get('event_time')}\n\n"
                f"FOUND ITEM:\nTitle: {found_item.get('title')}\nDescription: {found_item.get('description')}\n"
                f"Location: {found_item.get('location')}\nTime: {found_item.get('event_time')}\n"
                f"Secret Detail (keep confidential): {found_item.get('secret_detail', '')}"
            )
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            parsed = _parse_json_response(response.text or "")
            if parsed and "overall_score" in parsed:
                return {
                    "overall_score": max(0, min(100, int(parsed.get("overall_score", 0)))),
                    "semantic_score": max(0, min(100, int(parsed.get("semantic_score", 0)))),
                    "location_score": max(0, min(100, int(parsed.get("location_score", 0)))),
                    "time_score": max(0, min(100, int(parsed.get("time_score", 0)))),
                    "reasoning": str(parsed.get("reasoning") or "")[:600],
                    "challenge_question": str(parsed.get("challenge_question") or _build_fallback_challenge(found_item))[:300],
                }
        except Exception:
            pass

    return _fallback_score_match(lost_item, found_item)


def _fallback_verify_answer(
    found_item: dict[str, Any],
    claimant_answer: str,
) -> dict[str, Any]:
    """Deterministic ownership verification fallback."""
    secret = (found_item.get("secret_detail") or "").strip()
    answer = (claimant_answer or "").strip()
    if not answer:
        return {"verified": False, "confidence": 0, "explanation": "No answer provided."}

    if secret and timing_safe_equals(answer, secret, case_insensitive=True):
        return {
            "verified": True,
            "confidence": 100,
            "explanation": "Exact match with the finder's confidential verification detail.",
        }

    reference_text = secret if secret else f"{found_item.get('title', '')} {found_item.get('description', '')}"
    ref_tokens = _tokenize(reference_text)
    ans_tokens = _tokenize(answer)

    if not ref_tokens or not ans_tokens:
        return {
            "verified": False,
            "confidence": 15,
            "explanation": "Answer lacks sufficient specific details to confirm ownership.",
        }

    overlap = ref_tokens & ans_tokens
    ratio = len(overlap) / min(len(ref_tokens), max(1, len(ans_tokens)))

    if answer.lower() in reference_text.lower() and len(answer) >= 4:
        return {
            "verified": True,
            "confidence": 92,
            "explanation": "Answer directly matches key confidential detail.",
        }

    if len(overlap) >= 2 or (len(overlap) >= 1 and ratio >= 0.5):
        confidence = min(95, 65 + len(overlap) * 10)
        return {
            "verified": True,
            "confidence": confidence,
            "explanation": "Claimant's description aligns with the finder's hidden verification detail.",
        }

    return {
        "verified": False,
        "confidence": max(10, int(ratio * 40)),
        "explanation": "Submitted detail did not match the confidential verification record.",
    }


def verify_ownership_answer(
    found_item: dict[str, Any],
    challenge_question: str,
    claimant_answer: str,
) -> dict[str, Any]:
    """Verify claimant answer against the found item's secret detail using Gemini or fallback."""
    client = _get_gemini_client()
    if client is not None:
        try:
            from google.genai import types

            prompt = (
                "You are verifying whether a claimant owns a found item. "
                "Compare the claimant's answer against the finder's confidential secret detail. "
                "Return ONLY a JSON object with keys: "
                '"verified" (boolean), "confidence" (int 0-100), "explanation" (1 sentence).\n\n'
                f"Item: {found_item.get('title')} - {found_item.get('description')}\n"
                f"Challenge Question: {challenge_question}\n"
                f"Confidential Secret Detail: {found_item.get('secret_detail', '')}\n"
                f"Claimant Answer: {claimant_answer}"
            )
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            parsed = _parse_json_response(response.text or "")
            if parsed and "verified" in parsed:
                return {
                    "verified": bool(parsed.get("verified")),
                    "confidence": max(0, min(100, int(parsed.get("confidence", 0)))),
                    "explanation": str(parsed.get("explanation") or "")[:300],
                }
        except Exception:
            pass

    return _fallback_verify_answer(found_item, claimant_answer)
