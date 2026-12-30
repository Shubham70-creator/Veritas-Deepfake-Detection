import os
from functools import lru_cache
from pymongo import MongoClient


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI is not set")
    return MongoClient(uri, serverSelectionTimeoutMS=8000)


def get_db():
    db_name = os.getenv("MONGODB_DB_NAME", "veritas_db")
    return get_client()[db_name]


def users_collection():
    return get_db()["users"]


def predictions_collection():
    return get_db()["predictions"]


def live_sessions_collection():
    return get_db()["live_sessions"]