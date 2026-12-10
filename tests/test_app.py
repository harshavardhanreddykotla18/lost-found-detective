"""Integration and security test suite for Lost & Found Detective."""

from __future__ import annotations

import os
import re

import pytest
from fastapi.testclient import TestClient

from app.database import db_session, get_db_path
from app.main import app


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Use a fresh temporary SQLite database for every test."""
    db_file = tmp_path / "test_lost_found.db"
    monkeypatch.setenv("DB_PATH", str(db_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    yield


def test_all_five_html_routes_and_security_headers():
    with TestClient(app) as client:
        for route, expected_text in [
            ("/", "Get Started"),
            ("/hub", "I Lost an Item"),
            ("/report-lost", "Tell us what you lost"),
            ("/report-found", "Tell us what you found"),
            ("/matches", "Live Board"),
        ]:
            resp = client.get(route)
            assert resp.status_code == 200
            assert expected_text in resp.text
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"


def test_vercel_db_path_resolution(monkeypatch):
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.setenv("VERCEL", "1")
    assert get_db_path() == "/tmp/lost_found.db"


def test_create_lost_and_found_items_and_ai_matching():
    valid_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"

    with TestClient(app) as client:
        # Invalid image magic bytes should be rejected with 400
        bad_resp = client.post(
            "/report-lost",
            data={
                "title": "Blue Backpack",
                "description": "Canvas backpack",
                "location": "North Station",
                "contact_info": "user@example.com",
            },
            files={"photo": ("fake.png", b"not-a-real-image-bytes", "image/png")},
        )
        assert bad_resp.status_code == 400

        # Create Lost item with valid PNG + Category/Color/Brand
        lost_resp = client.post(
            "/report-lost",
            data={
                "title": "Navy Bellroy Leather Wallet",
                "category": "Wallet",
                "color_brand": "Navy Blue / Bellroy",
                "description": "Slim navy blue leather wallet with transit card",
                "location": "Union Station Concourse",
                "contact_info": "owner@example.com",
                "delete_pin": "LOST99",
            },
            files={"photo": ("wallet.png", valid_png, "image/png")},
            follow_redirects=False,
        )
        assert lost_resp.status_code == 303
        assert "pin=LOST99" in lost_resp.headers["location"]

        # Create matching Found item
        found_resp = client.post(
            "/report-found",
            data={
                "title": "Bellroy Navy Leather Wallet",
                "description": "Found navy blue leather wallet near Union Station",
                "location": "Union Station Concourse",
                "secret_detail": "Gold compass pin tucked behind transit card",
                "contact_info": "finder@example.com",
                "delete_pin": "FIND88",
            },
            follow_redirects=False,
        )
        assert found_resp.status_code == 303

        board = client.get("/matches")
        assert board.status_code == 200
        assert "Navy Bellroy Leather Wallet" in board.text
        assert "Bellroy Navy Leather Wallet" in board.text
        assert "% Match" in board.text
        # Finder contact info must remain hidden before verification
        assert "finder@example.com" not in board.text


def test_three_strike_lockout_and_successful_verification():
    with TestClient(app) as client:
        client.post(
            "/report-lost",
            data={
                "title": "Silver Sony Headphones",
                "description": "Silver wireless headphones in gray case",
                "location": "Central Library",
                "contact_info": "maya@example.com",
            },
        )
        client.post(
            "/report-found",
            data={
                "title": "Sony Silver Headphones",
                "description": "Found silver wireless Sony headphones in gray case",
                "location": "Central Library",
                "secret_detail": "Green mountain sticker inside pocket",
                "contact_info": "desk@library.org",
            },
        )

        with db_session() as conn:
            match_id = conn.execute("SELECT id FROM matches LIMIT 1").fetchone()["id"]

        # Strike 1
        r1 = client.post(f"/api/matches/{match_id}/verify", json={"answer": "red car decal"})
        assert r1.status_code == 403
        assert r1.json()["attempts_remaining"] == 2
        assert r1.json()["locked"] is False

        # Strike 2
        r2 = client.post(f"/api/matches/{match_id}/verify", json={"answer": "purple butterfly"})
        assert r2.status_code == 403
        assert r2.json()["attempts_remaining"] == 1

        # Strike 3 -> Locked (429)
        r3 = client.post(f"/api/matches/{match_id}/verify", json={"answer": "yellow star"})
        assert r3.status_code == 429
        assert r3.json()["locked"] is True

        # Even the right answer is rejected once locked
        r4 = client.post(
            f"/api/matches/{match_id}/verify",
            json={"answer": "Green mountain sticker inside pocket"},
        )
        assert r4.status_code == 429
        assert r4.json()["locked"] is True

        # Now test a fresh match with the correct answer
        client.post(
            "/report-found",
            data={
                "title": "Silver Sony Headphones Unit 2",
                "description": "Found silver Sony wireless headphones in gray case",
                "location": "Central Library",
                "secret_detail": "Blueowl keychain attached",
                "contact_info": "security@library.org",
            },
        )
        with db_session() as conn:
            match_id_2 = conn.execute("SELECT id FROM matches ORDER BY id DESC LIMIT 1").fetchone()["id"]

        ok = client.post(
            f"/api/matches/{match_id_2}/verify",
            json={"answer": "Blueowl keychain attached"},
        )
        assert ok.status_code == 200
        assert ok.json()["verified"] is True
        assert ok.json()["contact_info"] == "security@library.org"


def test_pin_and_contact_protected_deletion_and_demo_seed():
    with TestClient(app) as client:
        demo_resp = client.post("/demo", follow_redirects=False)
        assert demo_resp.status_code == 303

        board = client.get("/matches")
        assert "DEMO12" in board.text

        with db_session() as conn:
            items = conn.execute("SELECT id, contact_info FROM items ORDER BY id ASC").fetchall()
            assert len(items) == 4
            first_id = items[0]["id"]
            second_id = items[1]["id"]
            second_contact = items[1]["contact_info"]

        # Wrong PIN -> 403
        bad_del = client.request("DELETE", f"/api/items/{first_id}", json={"credential": "WRONG1"})
        assert bad_del.status_code == 403

        # Missing item -> 404
        missing_del = client.request("DELETE", "/api/items/999999", json={"credential": "DEMO12"})
        assert missing_del.status_code == 404

        # Correct DEMO12 PIN -> 200 and cascade-deletes matches
        ok_pin = client.request("DELETE", f"/api/items/{first_id}", json={"credential": "DEMO12"})
        assert ok_pin.status_code == 200
        assert ok_pin.json()["deleted"] is True

        with db_session() as conn:
            remaining_for_first = conn.execute(
                "SELECT COUNT(*) FROM matches WHERE lost_item_id = ? OR found_item_id = ?",
                (first_id, first_id),
            ).fetchone()[0]
            assert remaining_for_first == 0

        # Correct registered contact info -> 200
        ok_contact = client.request("DELETE", f"/api/items/{second_id}", json={"credential": second_contact})
        assert ok_contact.status_code == 200
        assert ok_contact.json()["deleted"] is True
