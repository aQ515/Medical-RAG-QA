"""文档解析入索引与混合检索：复用原项目的切分/向量/TF-IDF 模块。"""
import os
import uuid

import chunk
import embedding
import retriever
import vector_store

from backend.config import settings
from backend import store


def ingest(user_id, path, name, doc_id=None):
    """解析一个文件并写入该用户的索引。"""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    pieces = chunk.split_text(text, settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    if not pieces:
        pieces = [text[: settings.CHUNK_SIZE]] if text else []

    chunks = [{"text": p, "source": name} for p in pieces]
    vectors = embedding.encode([c["text"] for c in chunks])

    doc_id = doc_id or uuid.uuid4().hex[:12]
    store.update_doc(user_id, doc_id, {
        "name": name,
        "size": os.path.getsize(path),
        "chunks": chunks,
        "vectors": [v.tolist() for v in vectors],
        "status": "ready",
    })
    return doc_id


def _dedup(hits):
    seen = set()
    out = []
    for h in hits:
        key = h["text"][:40]
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


def hybrid_search(user_id, query, topk=None):
    """向量 + TF-IDF 两路检索融合，再重排。"""
    topk = topk or settings.TOP_K
    chunks = store.all_chunks(user_id)
    if not chunks:
        return []

    qvec = embedding.encode_one(query)

    # 向量路：复用原 vector_store 的余弦与阈值过滤
    import numpy as np
    if all(c.get("vector") for c in chunks):
        vectors = np.array([c["vector"] for c in chunks])
    else:
        vectors = np.array([embedding.encode_one(c["text"]) for c in chunks])
    vstore = vector_store.build_store(chunks, vectors)
    vec_hits = vector_store.search(vstore, qvec, topk * 2, threshold=0.25)

    # 字面路：复用原 TF-IDF 检索器
    tfidf_hits = []
    try:
        idx = retriever.build_index(chunks)
        tfidf_hits = retriever.search(idx, query, topk * 2)
    except Exception:
        pass

    # 融合：按分数归一化后加权
    def norm(items):
        if not items:
            return {}
        mx = max(h["score"] for h in items) or 1.0
        return {h["text"][:40]: h["score"] / mx for h in items}

    nv, nt = norm(vec_hits), norm(tfidf_hits)
    merged = {}
    for h in vec_hits + tfidf_hits:
        key = h["text"][:40]
        merged[key] = merged.get(key, 0) + 0.6 * nv.get(key, 0) + 0.4 * nt.get(key, 0)

    pool = {h["text"][:40]: h for h in vec_hits + tfidf_hits}
    results = []
    for key, score in merged.items():
        h = dict(pool[key])
        h["score"] = round(score, 4)
        results.append(h)
    results.sort(key=lambda x: x["score"], reverse=True)
    results = _dedup(results)[:topk * 2]

    return rerank(query, results, topk)


def rerank(query, hits, topk):
    """CrossEncoder 重排；没装就用 query 词覆盖度打分。"""
    if not hits:
        return []
    if settings.RERANK_ENABLED:
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(settings.RERANK_MODEL)
            scores = model.predict([(query, h["text"]) for h in hits])
            for h, s in zip(hits, scores):
                h["rerank_score"] = float(s)
            hits.sort(key=lambda x: x["rerank_score"], reverse=True)
            return hits[:topk]
        except Exception:
            pass

    # 降级：按查询词在片段里的命中情况打分
    words = {w for w in retriever.cut(query).split() if len(w) > 1}
    for h in hits:
        text_words = set(retriever.cut(h["text"]).split())
        overlap = len(words & text_words) / (len(words) or 1)
        h["rerank_score"] = round(0.7 * h["score"] + 0.3 * overlap, 4)
    hits.sort(key=lambda x: x["rerank_score"], reverse=True)
    return hits[:topk]
