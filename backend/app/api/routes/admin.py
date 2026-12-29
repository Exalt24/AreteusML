"""Admin endpoints for authentication and audit."""

import secrets

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from loguru import logger
from pydantic import BaseModel, Field

from backend.app.core.config import settings
from backend.app.core.security import create_access_token, get_current_user
from backend.app.middleware.rate_limit import limiter
from backend.app.services.audit import get_recent_audit_logs

router = APIRouter(prefix="/admin")


class TokenRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class AuditEntry(BaseModel):
    id: int
    action: str
    details: str | None
    created_at: str


@router.post("/token", response_model=TokenResponse)
@limiter.limit("5/minute")
async def generate_token(request: Request, body: TokenRequest):
    """Generate JWT token for admin access. Off until ADMIN_PASSWORD is set."""
    if not settings.admin_password:
        raise HTTPException(status_code=503, detail="Admin access is off. Set ADMIN_PASSWORD to turn it on.")
    right = secrets.compare_digest(body.password.encode("utf-8", "replace"), settings.admin_password.encode())
    if body.username != "admin" or not right:
        logger.warning(f"Failed login attempt for user: {body.username}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    token = create_access_token(data={"sub": body.username, "role": "admin"})
    logger.info(f"Token generated for user: {body.username}")
    return TokenResponse(access_token=token)


@router.get("/audit", response_model=list[AuditEntry])
async def audit_log(limit: int = Query(50, ge=1, le=500), user: dict = Depends(get_current_user)):
    """Get recent audit log entries. Admin only."""
    try:
        entries = await get_recent_audit_logs(limit=limit)
    except Exception as e:
        logger.error(f"Audit log not read: {e}")
        raise HTTPException(status_code=503, detail="The audit log could not be read.") from e
    return [
        AuditEntry(
            id=e["id"],
            action=e["action"],
            details=e.get("details"),
            created_at=e["created_at"],
        )
        for e in entries
    ]
