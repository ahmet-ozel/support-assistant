from fastapi import HTTPException

from app.deps import parse_bearer_token
from app.services.quota import quota_status, require_daily_message_available, require_trial_session_available


def test_parse_bearer_token_accepts_valid_header():
    assert parse_bearer_token("Bearer abc123") == "abc123"


def test_parse_bearer_token_rejects_missing_header():
    try:
        parse_bearer_token(None)
    except HTTPException as exc:
        assert exc.status_code == 401
    else:
        raise AssertionError("Expected HTTPException")


def test_trial_session_quota_blocks_second_pre_setup_session():
    status = quota_status(daily_limit=20, trial_session_limit=1, daily_used=0, session_count=1)
    try:
        require_trial_session_available(status)
    except HTTPException as exc:
        assert exc.status_code == 403
    else:
        raise AssertionError("Expected HTTPException")


def test_daily_message_quota_blocks_when_used_up():
    status = quota_status(daily_limit=20, trial_session_limit=1, daily_used=20, session_count=3)
    try:
        require_daily_message_available(status)
    except HTTPException as exc:
        assert exc.status_code == 403
    else:
        raise AssertionError("Expected HTTPException")
