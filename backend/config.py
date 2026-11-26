"""API 层配置：复用项目根 .env。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(_ROOT, ".env"))


class Settings:
    DATA_DIR = os.path.join(_ROOT, "data")
    UPLOAD_DIR = os.path.join(_ROOT, "uploads")
    INDEX_DIR = os.path.join(_ROOT, "indexes")

    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
    TOP_K = int(os.getenv("TOP_K", "8"))

    # Rerank：装了 cross-encoder 就用，没装降级为规则打分
    RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    RERANK_ENABLED = os.getenv("RERANK_ENABLED", "0") == "1"

    STREAM_CHUNK_DELAY = float(os.getenv("STREAM_CHUNK_DELAY", "0.01"))


settings = Settings()

for d in (settings.DATA_DIR, settings.UPLOAD_DIR, settings.INDEX_DIR):
    os.makedirs(d, exist_ok=True)
