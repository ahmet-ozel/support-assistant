from app.schemas import QuotaStatus


def quota_status(
    daily_limit: int,
    trial_session_limit: int,
    daily_used: int,
    session_count: int,
) -> QuotaStatus:
    daily_remaining = max(daily_limit - daily_used, 0)
    trial_used = min(session_count, trial_session_limit)
    return QuotaStatus(
        daily_limit=daily_limit,
        daily_used=daily_used,
        daily_remaining=daily_remaining,
        trial_session_limit=trial_session_limit,
        trial_sessions_used=trial_used,
        trial_sessions_remaining=max(trial_session_limit - session_count, 0),
    )


def require_trial_session_available(status: QuotaStatus) -> None:
    if status.trial_sessions_remaining <= 0:
        from fastapi import HTTPException, status as http_status

        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Trial session limit reached. Complete setup to continue.",
        )


def require_daily_message_available(status: QuotaStatus) -> None:
    if status.daily_remaining <= 0:
        from fastapi import HTTPException, status as http_status

        raise HTTPException(
            status_code=http_status.HTTP_403_FORBIDDEN,
            detail="Daily message quota reached.",
        )
