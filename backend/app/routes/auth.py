import os
import secrets
from typing import Any

from bson import ObjectId
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException, status
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token

from app.auth_utils import (
    create_access_token,
    get_current_user,
    hash_password,
    utc_now_naive,
    verify_password,
)
from app.database.mongo import users_collection
from app.schemas import GoogleLoginRequest, Token, UserLogin, UserSignup

load_dotenv()

router = APIRouter(prefix="/auth", tags=["Authentication"])
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
ADMIN_EMAILS = {
    item.strip().lower()
    for item in os.getenv("ADMIN_EMAILS", "").split(",")
    if item.strip()
}


def _normalise_email(email: str) -> str:
    return email.strip().lower()


def _user_id_str(user: dict[str, Any]) -> str:
    raw_id = user.get("_id", user.get("id"))
    return str(raw_id) if raw_id is not None else ""


def _token_for(user: dict[str, Any]) -> str:
    return create_access_token({
        "user_id": _user_id_str(user),
        "email": user["email"],
        "is_admin": bool(user.get("is_admin", False)),
    })


def _find_user_by_email(email: str) -> dict[str, Any] | None:
    users = users_collection()
    doc = users.find_one({"email": email})
    if doc is not None:
        return doc
    return users.find_one({"email": {"$regex": f"^{email}$", "$options": "i"}})


def _create_user_doc(email: str, password_hash: str) -> dict[str, Any]:
    users = users_collection()
    now = utc_now_naive()
    doc = {
        "email": email,
        "password_hash": password_hash,
        "is_admin": email in ADMIN_EMAILS,
        "has_premium": False,
        "premium_expires_at": None,
        "free_trials_used": 0,
        "created_at": now,
    }
    res = users.insert_one(doc)
    doc["_id"] = res.inserted_id
    return doc


@router.post("/signup", response_model=Token)
def signup(user_data: UserSignup):
    email = _normalise_email(str(user_data.email))
    if _find_user_by_email(email):
        raise HTTPException(status_code=409, detail="Email already registered")

    new_user = _create_user_doc(email=email, password_hash=hash_password(user_data.password))
    return {"access_token": _token_for(new_user)}


@router.post("/login", response_model=Token)
def login(user_data: UserLogin):
    email = _normalise_email(str(user_data.email))
    user = _find_user_by_email(email)
    if not user or not verify_password(user_data.password, user.get("password_hash", "")):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    return {"access_token": _token_for(user)}


@router.post("/google", response_model=Token)
def google_login(data: GoogleLoginRequest):
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Google sign-in is not configured on this server")

    try:
        idinfo = id_token.verify_oauth2_token(
            data.credential,
            google_requests.Request(),
            GOOGLE_CLIENT_ID,
        )
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Google token")

    if not idinfo.get("email_verified"):
        raise HTTPException(status_code=400, detail="Google email is not verified")

    email = _normalise_email(idinfo["email"])
    user = _find_user_by_email(email)
    if not user:
        user = _create_user_doc(
            email=email,
            password_hash=hash_password(secrets.token_urlsafe(32)),
        )

    return {"access_token": _token_for(user)}


@router.get("/me")
def me(current_user: Any = Depends(get_current_user)):
    expires_at = current_user.premium_expires_at
    active_premium = bool(
        current_user.has_premium
        and (expires_at is None or expires_at >= utc_now_naive())
    )
    user_id = current_user.id
    if isinstance(user_id, ObjectId):
        user_id = str(user_id)
    return {
        "id": user_id,
        "email": current_user.email,
        "is_admin": bool(current_user.is_admin),
        "has_premium": active_premium,
        "premium_expires_at": expires_at,
    }