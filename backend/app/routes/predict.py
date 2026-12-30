from datetime import datetime, timezone
import mimetypes
import os
from pathlib import Path
import uuid

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import torch

from app.auth_utils import check_and_consume_trial, get_current_user
from app.database.mongo import live_sessions_collection, predictions_collection
from app.ml_model.audio_inference import predict_audio
from app.ml_model.audio_model import AudioDeepfakeDetector
from app.ml_model.inference import predict_image, predict_video
from app.ml_model.model import load_trained_model

router = APIRouter(prefix="/predict", tags=["Prediction"])

BASE_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "best_model.pt")))
AUDIO_CHECKPOINT_PATH = Path(
    os.getenv("AUDIO_MODEL_PATH", str(BASE_DIR / "models" / "best_audio_model.pt"))
)
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", str(BASE_DIR / "data" / "uploads")))
PERSIST_MEDIA = os.getenv("PERSIST_MEDIA", "false").strip().lower() == "true"
if PERSIST_MEDIA:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZES = {
    "image": int(os.getenv("MAX_IMAGE_MB", "15")) * 1024 * 1024,
    "video": int(os.getenv("MAX_VIDEO_MB", "100")) * 1024 * 1024,
    "audio": int(os.getenv("MAX_AUDIO_MB", "30")) * 1024 * 1024,
}
ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp"},
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
    "audio": {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"},
}

_model = None
_audio_model = None


def _user_id_str(user) -> str:
    uid = getattr(user, "id", None)
    if uid is not None:
        return str(uid)
    if isinstance(user, dict):
        return str(user.get("_id") or user.get("id"))
    raise HTTPException(status_code=401, detail="Invalid user context")


def _is_admin(user) -> bool:
    if isinstance(user, dict):
        return bool(user.get("is_admin", False))
    return bool(getattr(user, "is_admin", False))


def get_model():
    global _model
    if _model is None:
        if not CHECKPOINT_PATH.exists():
            raise RuntimeError(f"Image/video model checkpoint not found: {CHECKPOINT_PATH}")
        _model = load_trained_model(str(CHECKPOINT_PATH))
    return _model


def get_audio_model():
    global _audio_model
    if _audio_model is None:
        if not AUDIO_CHECKPOINT_PATH.exists():
            raise RuntimeError(f"Audio model checkpoint not found: {AUDIO_CHECKPOINT_PATH}")
        model = AudioDeepfakeDetector(pretrained=False)
        checkpoint = torch.load(str(AUDIO_CHECKPOINT_PATH), map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = (
                checkpoint.get("state_dict")
                or checkpoint.get("model_state_dict")
                or checkpoint
            )
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict)
        model.eval()
        _audio_model = model
    return _audio_model


def _validate_upload(file: UploadFile, kind: str) -> str:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A filename is required")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS[kind]:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS[kind]))
        raise HTTPException(
            status_code=415, detail=f"Unsupported {kind} format. Allowed: {allowed}"
        )
    return suffix


def _save_upload(file: UploadFile, kind: str, user_id: str) -> Path:
    suffix = _validate_upload(file, kind)
    user_dir = UPLOADS_DIR / user_id
    user_dir.mkdir(parents=True, exist_ok=True)
    dest_path = user_dir / f"{uuid.uuid4().hex}{suffix}"
    limit = MAX_FILE_SIZES[kind]
    total = 0
    try:
        with open(dest_path, "wb") as out_file:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail=f"{kind.title()} file is too large")
                out_file.write(chunk)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not save uploaded file")
    return dest_path


def _finalize_media(path: Path) -> Path | None:
    if PERSIST_MEDIA:
        return path
    path.unlink(missing_ok=True)
    return None


def _store_prediction(
    user,
    file: UploadFile,
    file_type: str,
    result: dict,
    path: Path | None,
    duration=None,
) -> str:
    confidence = float(result.get("raw_fake_probability", 0.5))
    doc = {
        "user_id": _user_id_str(user),
        "filename": file.filename,
        "file_type": file_type,
        "predicted_label": result["label"],
        "confidence": confidence,
        "real_percent": round(float(result.get("real_percent", (1 - confidence) * 100)), 1),
        "fake_percent": round(float(result.get("fake_percent", confidence * 100)), 1),
        "file_path": str(path) if path is not None else None,
        "duration_seconds": duration,
        "created_at": datetime.now(timezone.utc),
    }
    inserted = predictions_collection().insert_one(doc)
    return str(inserted.inserted_id)


def _find_prediction(prediction_id: str) -> dict | None:
    col = predictions_collection()
    try:
        doc = col.find_one({"_id": ObjectId(prediction_id)})
        if doc:
            return doc
    except InvalidId:
        pass
    return col.find_one({"id": prediction_id})


@router.post("/image")
async def predict_image_endpoint(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    check_and_consume_trial(current_user)
    model = get_model()
    user_id = _user_id_str(current_user)
    dest_path = _save_upload(file, "image", user_id)
    try:
        result = predict_image(str(dest_path), model=model)
        prediction_id = _store_prediction(
            current_user, file, "image", result, _finalize_media(dest_path)
        )
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "prediction_id": prediction_id,
        "filename": file.filename,
        "label": result["label"],
        "real_percent": result["real_percent"],
        "fake_percent": result["fake_percent"],
        "raw_fake_probability": result.get("raw_fake_probability"),
    }


@router.post("/video")
async def predict_video_endpoint(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    check_and_consume_trial(current_user)
    model = get_model()
    user_id = _user_id_str(current_user)
    dest_path = _save_upload(file, "video", user_id)
    try:
        result = predict_video(str(dest_path), model=model)
        prediction_id = _store_prediction(
            current_user, file, "video", result, _finalize_media(dest_path)
        )
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "prediction_id": prediction_id,
        "filename": file.filename,
        "label": result["label"],
        "real_percent": result["real_percent"],
        "fake_percent": result["fake_percent"],
        "raw_fake_probability": result.get("raw_fake_probability"),
        "frames_analyzed": result.get("frames_analyzed", 0),
        "signals": result.get("signals"),
    }


@router.post("/audio")
async def predict_audio_endpoint(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
):
    check_and_consume_trial(current_user)
    model = get_audio_model()
    user_id = _user_id_str(current_user)
    dest_path = _save_upload(file, "audio", user_id)
    try:
        result = predict_audio(str(dest_path), model=model)
        prediction_id = _store_prediction(
            current_user, file, "audio", result, _finalize_media(dest_path)
        )
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "prediction_id": prediction_id,
        "filename": file.filename,
        "label": result["label"],
        "real_percent": result["real_percent"],
        "fake_percent": result["fake_percent"],
        "raw_fake_probability": result.get("raw_fake_probability"),
    }


@router.post("/live/save")
async def save_live_session(
    file: UploadFile = File(...),
    label: str = Form(...),
    real_percent: float = Form(...),
    fake_percent: float = Form(...),
    duration_seconds: float = Form(...),
    current_user=Depends(get_current_user),
):
    if label not in {"REAL", "Possibly Real", "Uncertain", "Possibly Fake", "FAKE"}:
        raise HTTPException(status_code=400, detail="Invalid live verdict")
    if not 0 <= real_percent <= 100 or not 0 <= fake_percent <= 100:
        raise HTTPException(status_code=400, detail="Invalid confidence values")
    if abs((real_percent + fake_percent) - 100) > 1.0:
        raise HTTPException(
            status_code=400, detail="Confidence values must sum to approximately 100"
        )
    if duration_seconds < 0 or duration_seconds > 3600:
        raise HTTPException(status_code=400, detail="Invalid live session duration")

    user_id = _user_id_str(current_user)
    dest_path = _save_upload(file, "video", user_id)
    try:
        stored_path = _finalize_media(dest_path)
        now = datetime.now(timezone.utc)
        filename = f"Live session ({round(duration_seconds)}s)"
        confidence = fake_percent / 100.0

        session_doc = {
            "user_id": user_id,
            "filename": filename,
            "label": label,
            "real_percent": real_percent,
            "fake_percent": fake_percent,
            "duration_seconds": duration_seconds,
            "file_path": str(stored_path) if stored_path is not None else None,
            "created_at": now,
        }
        session_res = live_sessions_collection().insert_one(session_doc)

        pred_doc = {
            "user_id": user_id,
            "live_session_id": str(session_res.inserted_id),
            "filename": filename,
            "file_type": "live",
            "predicted_label": label,
            "confidence": confidence,
            "real_percent": real_percent,
            "fake_percent": fake_percent,
            "file_path": str(stored_path) if stored_path is not None else None,
            "duration_seconds": duration_seconds,
            "created_at": now,
        }
        pred_res = predictions_collection().insert_one(pred_doc)
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Could not save live session")

    return {
        "prediction_id": str(pred_res.inserted_id),
        "session_id": str(session_res.inserted_id),
        "status": "saved",
    }


@router.get("/file/{prediction_id}")
def get_prediction_file(prediction_id: str, current_user=Depends(get_current_user)):
    prediction = _find_prediction(prediction_id)
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    user_id = _user_id_str(current_user)
    if prediction.get("user_id") != user_id and not _is_admin(current_user):
        raise HTTPException(status_code=403, detail="Not authorized to view this file")
    file_path = prediction.get("file_path")
    if not file_path or not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File no longer available")
    media_type, _ = mimetypes.guess_type(file_path)
    return FileResponse(file_path, media_type=media_type or "application/octet-stream")


@router.get("/history")
def get_history(current_user=Depends(get_current_user)):
    user_id = _user_id_str(current_user)
    docs = list(
        predictions_collection()
        .find({"user_id": user_id})
        .sort("created_at", -1)
    )
    items = []
    for doc in docs:
        confidence = float(doc.get("confidence", 0.5))
        items.append(
            {
                "id": str(doc["_id"]),
                "filename": doc.get("filename"),
                "file_type": doc.get("file_type"),
                "label": doc.get("predicted_label"),
                "fake_probability": confidence,
                "real_percent": doc.get("real_percent", round((1 - confidence) * 100, 1)),
                "fake_percent": doc.get("fake_percent", round(confidence * 100, 1)),
                "duration_seconds": doc.get("duration_seconds"),
                "created_at": doc.get("created_at"),
            }
        )
    return items