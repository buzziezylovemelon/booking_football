"""RAG แบบ embedding: sentence-transformers (รันบน PyTorch) + ChromaDB

ขั้นตอน
1. แบ่งเอกสารกฎสนามตามหัวข้อ แล้วซอยแต่ละหัวข้อเป็นชิ้นเล็ก ชิ้นละ 2 วลีติดกัน (หน้าต่างเลื่อน)
   เพราะหนึ่งหัวข้อมักรวมหลายเรื่อง เช่น "สิ่งอำนวยความสะดวก" มีทั้งห้องน้ำ ล็อกเกอร์ ไวไฟ
   ถ้าฝังทั้งย่อหน้าเป็นเวกเตอร์เดียว ความหมายจะเจือจาง (วัดแล้ว: hit@3 ทั้งหัวข้อ 87.5%
   แบ่งชิ้นละ 2 วลี 93.8% ดูที่ eval/)
2. แปลงแต่ละชิ้นเป็นเวกเตอร์ด้วยโมเดล embedding หลายภาษา (รองรับภาษาไทย)
3. เก็บใน ChromaDB แบบบันทึกลงดิสก์ (data/chroma) ใช้ระยะ cosine
4. ตอนค้น แปลงคำถามเป็นเวกเตอร์ หาชิ้นที่ใกล้ที่สุด แล้วรวมคะแนนกลับเป็นหัวข้อ (ใช้ค่าสูงสุด)
   คืนเนื้อหาเต็มของหัวข้อ เพื่อให้ LLM มีบริบทครบตอนตอบ

ดัชนีสร้างใหม่อัตโนมัติเมื่อเนื้อหากฎหรือโมเดลเปลี่ยน (เทียบด้วยค่า hash)
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading

# ปิดการส่งสถิติการใช้งานของไลบรารีออกไปภายนอก
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from .config import DATA_DIR, EMBED_MODEL  # noqa: E402

log = logging.getLogger("rag_vector")
COLLECTION = "rules"
CHUNK_PHRASES = 2     # จำนวนวลี (คั่นด้วยช่องว่าง) ต่อชิ้น

_lock = threading.Lock()
_model = None
_collection = None


def _is_e5() -> bool:
    # โมเดลตระกูล e5 ถูกเทรนให้ใส่คำนำหน้า "query:" / "passage:"
    return "e5" in EMBED_MODEL.lower()


def _embed(texts: list[str], kind: str) -> list[list[float]]:
    if _is_e5():
        texts = [f"{kind}: {t}" for t in texts]
    vecs = _model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return vecs.tolist()


def chunk_section(body: str, size: int = CHUNK_PHRASES) -> list[str]:
    """ภาษาไทยเว้นวรรคระหว่างวลี -> หน้าต่างเลื่อนทีละวลี ชิ้นละ size วลี"""
    parts = [p for p in re.split(r"\s+", body) if p]
    if len(parts) <= size:
        return [" ".join(parts)]
    return [" ".join(parts[i:i + size]) for i in range(len(parts) - size + 1)]


def _docs_hash(docs: list[dict]) -> str:
    h = hashlib.sha256(f"{EMBED_MODEL}|{CHUNK_PHRASES}".encode())
    for d in docs:
        h.update(d["title"].encode())
        h.update(d["body"].encode())
    return h.hexdigest()[:16]


def _ensure_loaded() -> None:
    global _model, _collection
    if _collection is not None:
        return
    with _lock:
        if _collection is not None:
            return
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer

        from .rag import _docs

        log.info("โหลดโมเดล embedding %s", EMBED_MODEL)
        _model = SentenceTransformer(EMBED_MODEL, device="cpu")
        client = chromadb.PersistentClient(path=str(DATA_DIR / "chroma"),
                                           settings=Settings(anonymized_telemetry=False))
        docs = _docs()
        digest = _docs_hash(docs)
        try:
            col = client.get_collection(COLLECTION)
            if (col.metadata or {}).get("hash") != digest:
                client.delete_collection(COLLECTION)
                col = None
        except Exception:  # noqa: BLE001  ยังไม่มี collection
            col = None
        if col is None:
            log.info("สร้างดัชนี ChromaDB ใหม่ (%d หัวข้อ)", len(docs))
            col = client.create_collection(COLLECTION,
                                           metadata={"hnsw:space": "cosine", "hash": digest})
            ids, texts, metas = [], [], []
            for i, d in enumerate(docs):
                for j, chunk in enumerate(chunk_section(d["body"])):
                    ids.append(f"s{i:02d}c{j:02d}")
                    texts.append(f"{d['title']}: {chunk}")
                    metas.append({"title": d["title"]})
            col.add(ids=ids, documents=texts, metadatas=metas,
                    embeddings=_embed(texts, "passage"))
        _collection = col


def search(query: str, k: int = 3) -> list[dict]:
    _ensure_loaded()
    from .rag import _docs

    n = min(_collection.count(), max(20, k * 6))
    res = _collection.query(query_embeddings=_embed([query], "query"), n_results=n)
    best: dict[str, float] = {}
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        title = meta["title"]
        best[title] = max(best.get(title, -1.0), 1 - dist)
    bodies = {d["title"]: d["body"] for d in _docs()}
    ranked = sorted(best.items(), key=lambda x: -x[1])[:k]
    return [{"title": t, "body": bodies[t], "score": round(sc, 3)} for t, sc in ranked]
