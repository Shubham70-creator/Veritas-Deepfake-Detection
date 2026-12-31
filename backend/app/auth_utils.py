from datetime import datetime, timedelta, timezone
import os
from types import SimpleNamespace
from typing import Any, Optional

from bson import ObjectId
from bson.errors import InvalidId
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import jwt
from passlib.context import CryptContext

from app.database.mongo import users_collection

load_dotenv()

SECRET_KEY = os.getenv("SECRET_KEY")
if not SECRET_KEY or SECRET_KEY in {"change-me", "any-random-string-here"}:
    raise RuntimeError("SECRET_KEY is not configured. Set a strong random value in the environment.")

ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
FREE_TRIAL_LIMIT = int(os.getenv("FREE_TRIAL_LIMIT", "5"))

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security_scheme = HTTPBearer(auto_error=True)


def utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def hash_password(plain_password: str) -> str:
    return pwd_context.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(data: dict) -> str:
    to_encode = data.copy()
    expire = utc_now_naive() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    return jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])


def _user_filter(user_id: Any) -> dict:
    if isinstance(user_id, ObjectId):
        return {"_id": user_id}
    user_str = str(user_id)
    try:
        return {"$or": [{"_id": ObjectId(user_str)}, {"id": user_str}]}
    except InvalidId:
        return {"$or": [{"_id": user_str}, {"id": user_str}]}


def _to_user_namespace(doc: dict) -> SimpleNamespace:
    raw_id = doc.get("_id", doc.get("id"))
    user_id_str = str(raw_id) if raw_id is not None else ""
    return SimpleNamespace(
        id=user_id_str,
        _id=raw_id,
        email=doc.get("email", ""),
        full_name=doc.get("full_name", ""),
        is_admin=bool(doc.get("is_admin", False)),
        has_premium=bool(doc.get("has_premium", False)),
        premium_expires_at=doc.get("premium_expires_at"),
        free_trials_used=int(doc.get("free_trials_used", 0)),
        raw=doc,
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme),
) -> SimpleNamespace:
    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload.get("user_id")
        if not user_id:
            raise ValueError("missing user_id")
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    doc = users_collection().find_one(_user_filter(user_id))
    if doc is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    return _to_user_namespace(doc)


def get_current_admin_user(current_user: SimpleNamespace = Depends(get_current_user)) -> SimpleNamespace:
    if not getattr(current_user, "is_admin", False):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required")
    return current_user


def check_and_consume_trial(current_user: Any, db: Optional[Any] = None) -> None:
    users = users_collection()
    user_id = getattr(current_user, "id", None) or (
        current_user.get("id") if isinstance(current_user, dict) else None
    )
    if not user_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    doc = users.find_one(_user_filter(user_id))
    if doc is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")

    has_premium = bool(doc.get("has_premium", False))
    premium_expires_at = doc.get("premium_expires_at")
    now = utc_now_naive()

    if has_premium:
        if isinstance(premium_expires_at, datetime) and premium_expires_at < now:
            users.update_one(
                {"_id": doc["_id"]},
                {"$set": {"has_premium": False, "premium_expires_at": None}},
            )
        else:
            return

    trials_used = int(doc.get("free_trials_used", 0))
    if trials_used >= FREE_TRIAL_LIMIT:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Free trial limit reached. Please upgrade to continue.",
        )

    users.update_one(
        {"_id": doc["_id"]},
        {"$inc": {"free_trials_used": 1}},
    )