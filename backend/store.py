"""多租户文档与索引存储：按 user_id 隔离，元数据里记录归属。"""
import json
import os
import threading

from backend.config import settings

_lock = threading.Lock()
_STATE_FILE = os.path.join(settings.INDEX_DIR, "state.json")


def _load():
    if not os.path.exists(_STATE_FILE):
        return {}
    try:
        with open(_STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save(state):
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)


def list_docs(user_id):
    with _lock:
        return [d for d in _load().get(user_id, [])]


def get_doc(user_id, doc_id):
    for d in list_docs(user_id):
        if d["id"] == doc_id:
            return d
    return None


def add_doc(user_id, doc):
    with _lock:
        state = _load()
        state.setdefault(user_id, []).append(doc)
        _save(state)


def update_doc(user_id, doc_id, fields):
    with _lock:
        state = _load()
        for d in state.get(user_id, []):
            if d["id"] == doc_id:
                d.update(fields)
                break
        _save(state)


def remove_doc(user_id, doc_id):
    with _lock:
        state = _load()
        state[user_id] = [d for d in state.get(user_id, []) if d["id"] != doc_id]
        _save(state)


def all_chunks(user_id):
    """取该用户所有文档的片段，每条带向量与归属元数据。"""
    out = []
    for d in list_docs(user_id):
        if d.get("status") != "ready":
            continue
        vectors = d.get("vectors", [])
        for i, c in enumerate(d.get("chunks", [])):
            item = dict(c)
            item["user_id"] = user_id
            item["doc_id"] = d["id"]
            item["source"] = d["name"]
            if i < len(vectors):
                item["vector"] = vectors[i]
            out.append(item)
    return out
