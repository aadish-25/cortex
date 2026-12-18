import asyncio
import uuid
from typing import Tuple, Optional
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from backend.models.enums import AuditCategory
from backend.models.user import User
from backend.core.security import burn_password_check, create_access_token, verify_password
from backend.services.auth.audit_service import log_audit_event


async def authenticate_user(
    session: AsyncSession,
    identifier: str,
    password: str,
) -> Tuple[User, str]:
    """
    Authenticate a user by either username or email.
    Returns (user, access_token) on success.
    """
    # 1. Look up user by username OR email
    statement = select(User).where(
        (User.username == identifier) | (User.email == identifier)
    )
    result = await session.execute(statement)
    user = result.scalars().first()

    # 2. Check credentials. Unknown users still pay for one bcrypt check so response
    # time does not reveal which usernames exist.
    # bcrypt is deliberately slow, so it runs in a worker thread instead of blocking the event loop.
    if user is None:
        await asyncio.to_thread(burn_password_check, password)
        password_ok = False
    else:
        password_ok = await asyncio.to_thread(verify_password, password, user.hashed_password)
    if user is None or not password_ok:
        await log_audit_event(
            session=session,
            event_tag="AUTH_LOGIN_FAILED",
            category=AuditCategory.AUTH,
            user_id=user.id if user else None,
            status_code=401,
            details="Invalid credentials supplied",
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )

    # 3. Verify account state (active, not rejected, & not revoked)
    if getattr(user, "is_rejected", False):
        await log_audit_event(
            session=session,
            event_tag="AUTH_LOGIN_BLOCKED",
            category=AuditCategory.AUTH,
            user_id=user.id,
            status_code=403,
            details="Login blocked: application rejected",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account application was rejected",
        )

    if not user.is_active or user.token_version == -1:
        await log_audit_event(
            session=session,
            event_tag="AUTH_LOGIN_BLOCKED",
            category=AuditCategory.AUTH,
            user_id=user.id,
            status_code=403,
            details="Login blocked: account inactive or revoked",
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive or revoked",
        )

    # 4. Issue JWT with embedded token_version for instant revocation (D18)
    token_data = {
        "sub": str(user.id),
        "token_version": user.token_version,
        "role": user.role.value,
    }
    access_token = create_access_token(data=token_data)

    # 5. Log successful authentication
    await log_audit_event(
        session=session,
        event_tag="AUTH_LOGIN_SUCCESS",
        category=AuditCategory.AUTH,
        user_id=user.id,
        status_code=200,
        details="User authenticated successfully",
    )

    return user, access_token


async def revoke_user_sessions(
    session: AsyncSession,
    user_id: uuid.UUID,
    revoked_by: Optional[uuid.UUID] = None,
) -> User:
    """
    Instantly revoke all active JWT tokens for a user by monotonically advancing token_version (D18).
    """
    statement = select(User).where(User.id == user_id)
    result = await session.execute(statement)
    user = result.scalars().first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Monotonic bump invalidates all current JWTs without reusing an old version.
    user.token_version = max(1, user.token_version) + 1
    session.add(user)
    await session.commit()
    await session.refresh(user)

    await log_audit_event(
        session=session,
        event_tag="AUTH_SESSIONS_REVOKED",
        category=AuditCategory.ADMIN,
        user_id=revoked_by or user.id,
        status_code=200,
        details=f"target_user_id={user.id}; token_version={user.token_version}",
    )

    return user
