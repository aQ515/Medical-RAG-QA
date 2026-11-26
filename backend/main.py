"""企业私有知识库 Agent · API 层。

启动：uvicorn backend.main:app --port 8003
"""
import asyncio
import json
import os
import uuid

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Query
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import settings
from backend import store, pipeline
import generator

app = FastAPI(title="企业私有知识库 Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse(event, data):
    return "event: " + event + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n"


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "static", "index.html"))


@app.get("/api/health")
def health():
    return {
        "api": "ok",
        "docs": sum(len(v) for v in _all_states().values()),
    }


def _all_states():
    with store._lock:
        return store._load()


@app.get("/api/docs")
def list_docs(user_id: str = Query("default")):
    docs = []
    for d in store.list_docs(user_id):
        docs.append({
            "id": d["id"],
            "name": d["name"],
            "size": d.get("size", 0),
            "status": d.get("status", "ready"),
            "chunks_count": len(d.get("chunks", [])),
        })
    return {"docs": docs}


@app.delete("/api/docs/{doc_id}")
def delete_doc(doc_id: str, user_id: str = Query("default")):
    store.remove_doc(user_id, doc_id)
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), background_tasks: BackgroundTasks = None,
                 user_id: str = Query("default")):
    """接收文件，后台解析切分入库。"""
    name = os.path.basename(file.filename or "untitled.txt")
    ext = os.path.splitext(name)[1].lower()
    if ext not in (".txt", ".md", ".pdf"):
        return {"error": "只支持 txt / md / pdf"}

    raw = await file.read()
    # PDF 抽文本：优先 pypdf，没装就提示
    if ext == ".pdf":
        try:
            import io
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw))
            text = "\n".join(p.extract_text() or "" for p in reader.pages)
        except Exception as e:
            return {"error": "PDF 解析失败，请安装 pypdf：" + str(e)[:80]}
        name = name + ".txt"
        raw = text.encode("utf-8")

    doc_id = uuid.uuid4().hex[:12]
    path = os.path.join(settings.UPLOAD_DIR, user_id + "_" + doc_id + "_" + name)
    with open(path, "wb") as f:
        f.write(raw)

    store.add_doc(user_id, {
        "id": doc_id, "name": name, "size": len(raw),
        "status": "processing", "chunks": [],
    })
    background_tasks.add_task(_ingest_task, user_id, path, name, doc_id)
    return {"id": doc_id, "name": name, "status": "processing"}


def _ingest_task(user_id, path, name, doc_id):
    try:
        pipeline.ingest(user_id, path, name, doc_id)
    except Exception as e:
        store.update_doc(user_id, doc_id, {"status": "error", "error": str(e)[:200]})


class ChatRequest(BaseModel):
    question: str
    user_id: str = "default"
    session_id: str = "web"


@app.post("/chat")
async def chat(req: ChatRequest):
    """SSE 流式问答：检索 → 重排 → 生成。"""
    async def stream():
        yield _sse("stage", {"name": "retrieval", "msg": "检索相关片段…"})
        hits = await asyncio.to_thread(pipeline.hybrid_search, req.user_id, req.question)

        if not hits:
            yield _sse("stage", {"name": "report", "msg": "未找到相关资料"})
            yield _sse("token", {"text": "知识库里没有相关资料，无法回答这个问题。"})
            yield _sse("done", {"sources": [], "count": 0})
            return

        sources = sorted({h["source"] for h in hits})
        yield _sse("stage", {
            "name": "retrieval",
            "msg": "命中 " + str(len(hits)) + " 个片段",
            "detail": {"sources": sources, "top": hits[0]["rerank_score"]},
        })

        yield _sse("stage", {"name": "report", "msg": "正在生成回答…"})
        try:
            prompt = generator.build_prompt(req.question, hits)
            answer = await asyncio.to_thread(generator.call_llm, prompt)
        except Exception as e:
            answer = "生成失败：" + str(e)[:120]

        for i in range(0, len(answer), 2):
            yield _sse("token", {"text": answer[i:i + 2]})
            await asyncio.sleep(settings.STREAM_CHUNK_DELAY)

        yield _sse("done", {
            "sources": sources,
            "count": len(hits),
            "scores": [h["rerank_score"] for h in hits],
        })

    return StreamingResponse(stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8003)
