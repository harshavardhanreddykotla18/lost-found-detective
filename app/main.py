"""FastAPI application for Lost & Found Detective."""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.base import BaseHTTPMiddleware

from app.ai_agent import extract_attributes, score_match, verify_ownership_answer
from app.database import db_session, init_db
from app.security import (
    MAX_ANSWER_LEN,
    MAX_CONTACT_LEN,
    MAX_DESC_LEN,
    MAX_IMAGE_BYTES,
    MAX_LOCATION_LEN,
    MAX_PIN_LEN,
    MAX_SECRET_LEN,
    MAX_TITLE_LEN,
    MAX_VERIFY_STRIKES,
    clean_input,
    generate_delete_pin,
    timing_safe_equals,
    validate_image_magic_bytes,
)

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline HTTP security headers to every response."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Lost & Found Detective", lifespan=lifespan)
app.add_middleware(SecurityHeadersMiddleware)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _row_to_item_dict(row: Any) -> dict[str, Any]:
    d = dict(row)
    try:
        d["attributes"] = json.loads(d.get("attributes_json") or "{}")
    except json.JSONDecodeError:
        d["attributes"] = {}
    return d


def _recompute_matches_for_item(conn: Any, item: dict[str, Any]) -> None:
    """Score a newly created item against all opposite-type open items."""
    opposite_type = "found" if item["item_type"] == "lost" else "lost"
    opposites = conn.execute(
        "SELECT * FROM items WHERE item_type = ? AND status = 'open'",
        (opposite_type,),
    ).fetchall()

    now_iso = _now_iso()
    for opp_row in opposites:
        opp = _row_to_item_dict(opp_row)
        lost_item = item if item["item_type"] == "lost" else opp
        found_item = opp if item["item_type"] == "lost" else item

        result = score_match(lost_item, found_item)
        conn.execute(
            """
            INSERT INTO matches (
                lost_item_id, found_item_id, overall_score, semantic_score,
                location_score, time_score, reasoning, challenge_question, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(lost_item_id, found_item_id) DO UPDATE SET
                overall_score = excluded.overall_score,
                semantic_score = excluded.semantic_score,
                location_score = excluded.location_score,
                time_score = excluded.time_score,
                reasoning = excluded.reasoning,
                challenge_question = excluded.challenge_question
            """,
            (
                lost_item["id"],
                found_item["id"],
                result["overall_score"],
                result["semantic_score"],
                result["location_score"],
                result["time_score"],
                result["reasoning"],
                result["challenge_question"],
                now_iso,
            ),
        )


def _create_item_record(
    *,
    item_type: str,
    title: str,
    description: str,
    location: str,
    event_time: str,
    secret_detail: str,
    contact_info: str,
    delete_pin: str,
    category: str = "",
    color_brand: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
    is_demo: int = 0,
) -> tuple[int, str]:
    """Validate, extract attributes, insert item, and compute matches."""
    enriched_desc = description
    if category or color_brand:
        enriched_desc = f"{description} [Category: {category}; Color/Brand: {color_brand}]"
    attributes = extract_attributes(title, enriched_desc, image_bytes=image_bytes, image_mime=image_mime)
    if category and attributes.get("category") in ("", "Other"):
        attributes["category"] = category
    if color_brand:
        if attributes.get("color") in ("", "Unspecified"):
            attributes["color"] = color_brand
        elif attributes.get("brand") in ("", "Unspecified"):
            attributes["brand"] = color_brand
    photo_b64 = base64.b64encode(image_bytes).decode("ascii") if image_bytes else None
    now_iso = _now_iso()

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO items (
                item_type, title, description, location, latitude, longitude,
                event_time, secret_detail, contact_info, delete_pin,
                photo_data, photo_mime, attributes_json, is_demo, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
            """,
            (
                item_type,
                title,
                description,
                location,
                latitude,
                longitude,
                event_time or now_iso,
                secret_detail,
                contact_info,
                delete_pin,
                photo_b64,
                image_mime,
                json.dumps(attributes),
                is_demo,
                now_iso,
            ),
        )
        item_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        _recompute_matches_for_item(conn, _row_to_item_dict(row))

    return item_id, delete_pin


@app.get("/", response_class=HTMLResponse)
async def welcome_page(request: Request):
    init_db()
    return templates.TemplateResponse(request, "welcome.html")


@app.get("/hub", response_class=HTMLResponse)
async def hub_page(request: Request):
    init_db()
    with db_session() as conn:
        match_count = conn.execute("SELECT COUNT(*) FROM matches WHERE overall_score >= 45").fetchone()[0]
        lost_count = conn.execute("SELECT COUNT(*) FROM items WHERE item_type = 'lost'").fetchone()[0]
        found_count = conn.execute("SELECT COUNT(*) FROM items WHERE item_type = 'found'").fetchone()[0]

    return templates.TemplateResponse(
        request,
        "hub.html",
        {
            "match_count": match_count,
            "lost_count": lost_count,
            "found_count": found_count,
        },
    )


@app.get("/report-lost", response_class=HTMLResponse)
async def report_lost_page(request: Request):
    init_db()
    return templates.TemplateResponse(request, "report.html", {"mode": "lost"})


@app.get("/report-found", response_class=HTMLResponse)
async def report_found_page(request: Request):
    init_db()
    return templates.TemplateResponse(request, "report.html", {"mode": "found"})


async def _handle_report_submission(
    *,
    item_type: str,
    title: str,
    description: str,
    location: str,
    event_time: str,
    secret_detail: str,
    contact_info: str,
    custom_pin: str,
    category: str,
    color_brand: str,
    latitude: str,
    longitude: str,
    photo: UploadFile | None,
) -> RedirectResponse:
    init_db()
    if item_type not in ("lost", "found"):
        raise HTTPException(status_code=400, detail="Invalid item type.")

    c_title = clean_input(title, MAX_TITLE_LEN)
    c_desc = clean_input(description, MAX_DESC_LEN)
    c_loc = clean_input(location, MAX_LOCATION_LEN)
    c_time = clean_input(event_time, 64) or _now_iso()
    c_secret = clean_input(secret_detail, MAX_SECRET_LEN)
    c_contact = clean_input(contact_info, MAX_CONTACT_LEN)
    c_pin = clean_input(custom_pin, MAX_PIN_LEN).upper()
    c_cat = clean_input(category, 60)
    c_cb = clean_input(color_brand, 80)

    if not c_title or not c_desc or not c_loc or not c_contact:
        raise HTTPException(status_code=400, detail="Title, description, location, and contact info are required.")

    if len(c_pin) < 4:
        c_pin = generate_delete_pin(6)

    lat_val: float | None = None
    lon_val: float | None = None
    try:
        if latitude.strip() and longitude.strip():
            lat_val = float(latitude)
            lon_val = float(longitude)
    except ValueError:
        lat_val, lon_val = None, None

    image_bytes: bytes | None = None
    image_mime: str | None = None
    if photo and photo.filename:
        raw = await photo.read(MAX_IMAGE_BYTES + 1)
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=400, detail="Image exceeds 5 MB limit.")
        if raw:
            detected_mime = validate_image_magic_bytes(raw)
            if not detected_mime:
                raise HTTPException(status_code=400, detail="Invalid image format. Only JPEG, PNG, and WEBP are allowed.")
            image_bytes = raw
            image_mime = detected_mime

    item_id, final_pin = _create_item_record(
        item_type=item_type,
        title=c_title,
        description=c_desc,
        location=c_loc,
        event_time=c_time,
        secret_detail=c_secret,
        contact_info=c_contact,
        delete_pin=c_pin,
        category=c_cat,
        color_brand=c_cb,
        latitude=lat_val,
        longitude=lon_val,
        image_bytes=image_bytes,
        image_mime=image_mime,
    )

    tab = "matches" if item_type == "found" else "lost"
    return RedirectResponse(
        url=f"/matches?tab={tab}&created_id={item_id}&pin={final_pin}",
        status_code=303,
    )


@app.post("/report-lost")
async def submit_lost_report(
    title: str = Form(...),
    description: str = Form(...),
    location: str = Form(...),
    event_time: str = Form(""),
    secret_detail: str = Form(""),
    contact_info: str = Form(...),
    delete_pin: str = Form(""),
    category: str = Form(""),
    color_brand: str = Form(""),
    latitude: str = Form(""),
    longitude: str = Form(""),
    photo: UploadFile | None = File(None),
):
    return await _handle_report_submission(
        item_type="lost",
        title=title,
        description=description,
        location=location,
        event_time=event_time,
        secret_detail=secret_detail,
        contact_info=contact_info,
        custom_pin=delete_pin,
        category=category,
        color_brand=color_brand,
        latitude=latitude,
        longitude=longitude,
        photo=photo,
    )


@app.post("/report-found")
async def submit_found_report(
    title: str = Form(...),
    description: str = Form(...),
    location: str = Form(...),
    event_time: str = Form(""),
    secret_detail: str = Form(""),
    contact_info: str = Form(...),
    delete_pin: str = Form(""),
    category: str = Form(""),
    color_brand: str = Form(""),
    latitude: str = Form(""),
    longitude: str = Form(""),
    photo: UploadFile | None = File(None),
):
    return await _handle_report_submission(
        item_type="found",
        title=title,
        description=description,
        location=location,
        event_time=event_time,
        secret_detail=secret_detail,
        contact_info=contact_info,
        custom_pin=delete_pin,
        category=category,
        color_brand=color_brand,
        latitude=latitude,
        longitude=longitude,
        photo=photo,
    )


@app.post("/demo")
async def seed_sample_demo():
    init_db()
    with db_session() as conn:
        existing_demo = conn.execute("SELECT COUNT(*) FROM items WHERE is_demo = 1").fetchone()[0]

    if existing_demo == 0:
        now = datetime.now(timezone.utc).replace(microsecond=0)
        t_lost = (now - timedelta(hours=3)).isoformat()
        t_found = (now - timedelta(hours=1)).isoformat()

        _create_item_record(
            item_type="lost",
            title="Navy Blue Bellroy Leather Wallet",
            description="Slim navy blue Bellroy bifold leather wallet with a tiny gold compass pin inside.",
            location="Union Station North Concourse",
            event_time=t_lost,
            secret_detail="Gold compass pin tucked behind the transit card slot",
            contact_info="alex.rivera@example.com",
            delete_pin="DEMO12",
            is_demo=1,
        )
        _create_item_record(
            item_type="found",
            title="Bellroy Navy Leather Bifold Wallet",
            description="Found a slim navy blue leather Bellroy wallet on a bench near Union Station North Concourse.",
            location="Union Station North Concourse Bench",
            event_time=t_found,
            secret_detail="Gold compass pin tucked inside the transit card slot",
            contact_info="station.desk@example.com",
            delete_pin="DEMO12",
            is_demo=1,
        )
        _create_item_record(
            item_type="lost",
            title="Silver Sony WH-1000XM5 Headphones",
            description="Silver wireless noise-canceling headphones in a gray fabric case with a green mountain sticker.",
            location="Central Library 3rd Floor Quiet Zone",
            event_time=(now - timedelta(hours=5)).isoformat(),
            secret_detail="Green mountain sticker inside the zipper pocket",
            contact_info="maya.lin@example.com",
            delete_pin="DEMO12",
            is_demo=1,
        )
        _create_item_record(
            item_type="found",
            title="Sony Silver Headphones in Gray Case",
            description="Left at a study desk in Central Library 3rd Floor. Silver Sony wireless headphones inside gray case.",
            location="Central Library 3rd Floor",
            event_time=(now - timedelta(hours=2)).isoformat(),
            secret_detail="Green mountain sticker inside the zipper pocket",
            contact_info="library.lostfound@example.com",
            delete_pin="DEMO12",
            is_demo=1,
        )

    return RedirectResponse(url="/matches?tab=matches&demo=1", status_code=303)


@app.get("/matches", response_class=HTMLResponse)
async def matches_page(
    request: Request,
    tab: str = "matches",
    created_id: int | None = None,
    pin: str | None = None,
    demo: int = 0,
):
    init_db()
    with db_session() as conn:
        match_rows = conn.execute(
            """
            SELECT
                m.*,
                l.title AS lost_title, l.description AS lost_description, l.location AS lost_location,
                l.event_time AS lost_time, l.photo_data AS lost_photo, l.photo_mime AS lost_mime,
                l.attributes_json AS lost_attrs, l.is_demo AS lost_is_demo,
                f.title AS found_title, f.description AS found_description, f.location AS found_location,
                f.event_time AS found_time, f.photo_data AS found_photo, f.photo_mime AS found_mime,
                f.attributes_json AS found_attrs, f.is_demo AS found_is_demo,
                CASE WHEN m.is_verified = 1 THEN f.contact_info ELSE '' END AS revealed_contact
            FROM matches m
            JOIN items l ON m.lost_item_id = l.id
            JOIN items f ON m.found_item_id = f.id
            ORDER BY m.overall_score DESC, m.created_at DESC
            """
        ).fetchall()

        lost_rows = conn.execute(
            """
            SELECT id, item_type, title, description, location, event_time,
                   photo_data, photo_mime, attributes_json, is_demo, status, created_at
            FROM items WHERE item_type = 'lost' ORDER BY created_at DESC, id DESC
            """
        ).fetchall()

        found_rows = conn.execute(
            """
            SELECT id, item_type, title, description, location, event_time,
                   photo_data, photo_mime, attributes_json, is_demo, status, created_at
            FROM items WHERE item_type = 'found' ORDER BY created_at DESC, id DESC
            """
        ).fetchall()

    matches_list = []
    for r in match_rows:
        m = dict(r)
        m["lost_attributes"] = json.loads(m.get("lost_attrs") or "{}")
        m["found_attributes"] = json.loads(m.get("found_attrs") or "{}")
        matches_list.append(m)

    lost_items = [_row_to_item_dict(r) for r in lost_rows]
    found_items = [_row_to_item_dict(r) for r in found_rows]

    active_tab = tab if tab in ("matches", "lost", "found") else "matches"

    return templates.TemplateResponse(
        request,
        "matches.html",
        {
            "matches": matches_list,
            "lost_items": lost_items,
            "found_items": found_items,
            "active_tab": active_tab,
            "created_id": created_id,
            "created_pin": clean_input(pin, MAX_PIN_LEN) if pin else None,
            "demo_mode": bool(demo),
        },
    )


@app.post("/api/matches/{match_id}/verify")
async def verify_match_ownership(match_id: int, request: Request):
    init_db()
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        raw_answer = str(body.get("answer", ""))
    else:
        form = await request.form()
        raw_answer = str(form.get("answer", ""))

    answer = clean_input(raw_answer, MAX_ANSWER_LEN)
    if not answer:
        raise HTTPException(status_code=400, detail="Verification answer is required.")

    with db_session() as conn:
        row = conn.execute(
            """
            SELECT m.*, f.title, f.description, f.secret_detail, f.contact_info
            FROM matches m
            JOIN items f ON m.found_item_id = f.id
            WHERE m.id = ?
            """,
            (match_id,),
        ).fetchone()

        if not row:
            raise HTTPException(status_code=404, detail="Match not found.")

        if row["is_locked"] or row["failed_attempts"] >= MAX_VERIFY_STRIKES:
            return JSONResponse(
                status_code=429,
                content={
                    "verified": False,
                    "locked": True,
                    "attempts_remaining": 0,
                    "explanation": "Verification locked after 3 failed attempts.",
                },
            )

        if row["is_verified"]:
            return JSONResponse(
                status_code=200,
                content={
                    "verified": True,
                    "locked": False,
                    "confidence": 100,
                    "explanation": "Ownership already verified.",
                    "contact_info": row["contact_info"],
                },
            )

        found_item = {
            "title": row["title"],
            "description": row["description"],
            "secret_detail": row["secret_detail"],
        }
        result = verify_ownership_answer(found_item, row["challenge_question"], answer)

        if result["verified"]:
            conn.execute("UPDATE matches SET is_verified = 1 WHERE id = ?", (match_id,))
            return JSONResponse(
                status_code=200,
                content={
                    "verified": True,
                    "locked": False,
                    "confidence": result["confidence"],
                    "explanation": result["explanation"],
                    "contact_info": row["contact_info"],
                },
            )

        new_attempts = int(row["failed_attempts"]) + 1
        locked = 1 if new_attempts >= MAX_VERIFY_STRIKES else 0
        conn.execute(
            "UPDATE matches SET failed_attempts = ?, is_locked = ? WHERE id = ?",
            (new_attempts, locked, match_id),
        )
        remaining = max(0, MAX_VERIFY_STRIKES - new_attempts)

        if locked:
            return JSONResponse(
                status_code=429,
                content={
                    "verified": False,
                    "locked": True,
                    "attempts_remaining": 0,
                    "explanation": "Too many failed attempts. Ownership verification is now permanently locked.",
                },
            )

        return JSONResponse(
            status_code=403,
            content={
                "verified": False,
                "locked": False,
                "attempts_remaining": remaining,
                "explanation": result["explanation"],
            },
        )


@app.delete("/api/items/{item_id}")
@app.post("/api/items/{item_id}/delete")
async def delete_item_secure(item_id: int, request: Request):
    init_db()
    credential = ""
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        credential = clean_input(str(body.get("credential", "")), MAX_CONTACT_LEN)
    elif "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
        form = await request.form()
        credential = clean_input(str(form.get("credential", "")), MAX_CONTACT_LEN)
    else:
        credential = clean_input(request.query_params.get("credential", ""), MAX_CONTACT_LEN)

    if not credential:
        raise HTTPException(status_code=400, detail="Delete PIN or registered contact info is required.")

    with db_session() as conn:
        row = conn.execute(
            "SELECT id, delete_pin, contact_info FROM items WHERE id = ?",
            (item_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Item not found.")

        pin_ok = timing_safe_equals(credential, row["delete_pin"], case_insensitive=True)
        contact_ok = timing_safe_equals(credential, row["contact_info"], case_insensitive=True)

        if not (pin_ok or contact_ok):
            raise HTTPException(status_code=403, detail="Invalid Delete PIN or registered contact info.")

        conn.execute("DELETE FROM items WHERE id = ?", (item_id,))

    return {"deleted": True, "item_id": item_id}
