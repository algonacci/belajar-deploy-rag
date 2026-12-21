import hashlib
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from openai import OpenAI
from pypdf import PdfReader

DEFAULT_EMBEDDING_BASE_URL = "http://localhost:11434/v1"
EMBED_BATCH_SIZE = 16
DEFAULT_MIN_SCORE = 0.45
NO_INFO_ANSWER = "Saya tidak memiliki informasi tentang itu."
MAX_HISTORY_MESSAGES = 10
MAX_MESSAGE_CHARS = 4000
RETRIEVAL_USER_TURNS = 3
# Qwen3-Embedding expects an instruction on queries only; documents are embedded as-is.
QUERY_INSTRUCTION = (
    "Instruct: Given a question, retrieve passages from the documents "
    "that answer the question\nQuery: "
)
ALLOWED_EXTENSIONS = {"pdf", "txt", "md"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT,
    file_hash TEXT UNIQUE
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id INTEGER,
    chunk_index INTEGER,
    content TEXT,
    embedding BLOB,
    FOREIGN KEY(document_id) REFERENCES documents(id),
    UNIQUE(document_id, chunk_index)
);
"""

SYSTEM_INSTRUCTIONS = (
    "Kamu adalah AI assistant yang menjawab berdasarkan dokumen yang diberikan. "
    "Riwayat percakapan boleh dipakai untuk memahami pertanyaan susulan, "
    "tapi fakta hanya boleh diambil dari CONTEXT di pesan terakhir."
)


class IngestError(ValueError):
    pass


class ChatError(ValueError):
    pass


@dataclass
class Providers:
    llm: OpenAI
    llm_model: str
    embedder: OpenAI
    embedding_model: str


def required_env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} belum di-set. Isi di file .env atau environment.")
    return value


def make_providers():
    return Providers(
        llm=OpenAI(
            api_key=required_env("LLM_API_KEY"),
            base_url=os.environ.get("LLM_BASE_URL") or None,
        ),
        llm_model=required_env("LLM_MODEL_NAME"),
        embedder=OpenAI(
            # Ollama ignores the key, but the OpenAI client refuses to start without one.
            api_key=os.environ.get("EMBEDDING_API_KEY") or "ollama",
            base_url=os.environ.get("EMBEDDING_BASE_URL") or DEFAULT_EMBEDDING_BASE_URL,
        ),
        embedding_model=required_env("EMBEDDING_MODEL_NAME"),
    )


def connect(db_path):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def file_extension(filename):
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def allowed_file(filename):
    return file_extension(filename) in ALLOWED_EXTENSIONS


def load_document(file_path):
    extension = file_extension(str(file_path))

    if extension == "pdf":
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if extension in ("txt", "md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    raise IngestError(f"Format .{extension or '?'} tidak didukung. Pakai PDF, TXT, atau MD.")


def chunk_text(text, chunk_size=1000, overlap=200):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        chunk = " ".join(words[start:start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def stored_dim(conn):
    row = conn.execute("SELECT length(embedding) FROM chunks LIMIT 1").fetchone()
    return row[0] // np.dtype(np.float32).itemsize if row else None


def generate_embeddings(providers, texts, expected_dim=None):
    response = providers.embedder.embeddings.create(
        model=providers.embedding_model, input=texts
    )
    vectors = [np.array(item.embedding, dtype=np.float32) for item in response.data]

    if len(vectors) != len(texts):
        raise IngestError("Jumlah embedding tidak sama dengan jumlah teks.")

    dim = expected_dim or (len(vectors[0]) if vectors else None)
    for vector in vectors:
        if vector.ndim != 1 or len(vector) != dim:
            raise IngestError(
                f"Dimensi embedding {len(vector)} tidak sama dengan {dim} yang sudah tersimpan. "
                "Model embedding berganti? Hapus database lalu index ulang."
            )
        # A zero or NaN vector makes cosine similarity NaN, which argsort ranks first.
        if not np.all(np.isfinite(vector)) or not np.any(vector):
            raise IngestError("Embedding tidak valid (berisi NaN atau nol semua).")

    return vectors


def ingest_document(conn, providers, file_path, filename):
    text = load_document(file_path)
    if not text.strip():
        raise IngestError("Tidak ada teks yang bisa dibaca dari file ini.")

    file_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    existing = conn.execute(
        "SELECT id FROM documents WHERE file_hash = ?", (file_hash,)
    ).fetchone()
    if existing:
        return {"status": "duplicate", "filename": filename, "chunks": 0}

    chunks = chunk_text(text)

    dim = stored_dim(conn)
    vectors = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        batch = generate_embeddings(providers, chunks[start:start + EMBED_BATCH_SIZE], dim)
        dim = dim or len(batch[0])
        vectors.extend(batch)

    with conn:
        cursor = conn.execute(
            "INSERT INTO documents (filename, file_hash) VALUES (?, ?)",
            (filename, file_hash),
        )
        document_id = cursor.lastrowid
        conn.executemany(
            """
            INSERT INTO chunks (document_id, chunk_index, content, embedding)
            VALUES (?, ?, ?, ?)
            """,
            [
                (document_id, i, chunk, vector.tobytes())
                for i, (chunk, vector) in enumerate(zip(chunks, vectors))
            ],
        )

    return {"status": "indexed", "filename": filename, "chunks": len(chunks)}


def list_documents(conn):
    rows = conn.execute(
        """
        SELECT documents.id, documents.filename, COUNT(chunks.id)
        FROM documents
        LEFT JOIN chunks ON chunks.document_id = documents.id
        GROUP BY documents.id
        ORDER BY documents.id DESC
        """
    ).fetchall()
    return [{"id": r[0], "filename": r[1], "chunks": r[2]} for r in rows]


def count_chunks(conn):
    return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]


def cosine_similarity(query_vector, vectors):
    query_norm = np.linalg.norm(query_vector)
    vector_norms = np.linalg.norm(vectors, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.dot(vectors, query_vector) / (vector_norms * query_norm)


def retrieve(conn, providers, query, top_k=5):
    rows = conn.execute(
        """
        SELECT chunks.id, documents.filename, chunks.content, chunks.embedding
        FROM chunks
        JOIN documents ON chunks.document_id = documents.id
        """
    ).fetchall()
    if not rows:
        return []

    query_vector = generate_embeddings(providers, [QUERY_INSTRUCTION + query], stored_dim(conn))[0]
    vectors = np.vstack([np.frombuffer(row[3], dtype=np.float32) for row in rows])
    scores = cosine_similarity(query_vector, vectors)

    valid = np.flatnonzero(np.isfinite(scores))
    ranked = valid[np.argsort(scores[valid], kind="stable")[::-1]][:top_k]

    return [
        {
            "id": rows[i][0],
            "filename": rows[i][1],
            "content": rows[i][2],
            "score": float(scores[i]),
        }
        for i in ranked
    ]


def build_prompt(question, docs):
    context = "\n\n".join(
        f"[Source: {doc['filename']} | Chunk ID: {doc['id']}]\n{doc['content']}"
        for doc in docs
    )
    return f"""Jawab pertanyaan berdasarkan konteks yang diberikan.

Rules:
1. Gunakan informasi dari context.
2. Jangan mengarang informasi.
3. Jika informasi tidak ada di context, jawab persis: "{NO_INFO_ANSWER}"
4. Sertakan nama source jika relevan.
5. Jawab menggunakan Bahasa Indonesia.

CONTEXT:
{context}

QUESTION:
{question}
"""


def normalize_history(history):
    if history is None:
        return []
    if not isinstance(history, list):
        raise ChatError("Riwayat chat harus berupa list.")

    messages = []
    for item in history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
            raise ChatError("Riwayat chat hanya boleh berisi pesan user atau assistant.")
        content = item.get("content")
        if not isinstance(content, str) or len(content) > MAX_MESSAGE_CHARS:
            raise ChatError(f"Isi pesan di riwayat harus teks maksimal {MAX_MESSAGE_CHARS} karakter.")
        messages.append({"role": item["role"], "content": content})
    return messages


def retrieval_text(history, question):
    previous = [m["content"] for m in history if m["role"] == "user"]
    return "\n".join(previous[-(RETRIEVAL_USER_TURNS - 1):] + [question])


def chat_rag(conn, providers, question, history=None, top_k=5, min_score=DEFAULT_MIN_SCORE):
    question = question.strip() if isinstance(question, str) else ""
    if not question:
        raise ChatError("Pertanyaan tidak boleh kosong.")
    if len(question) > MAX_MESSAGE_CHARS:
        raise ChatError(f"Pertanyaan maksimal {MAX_MESSAGE_CHARS} karakter.")
    history = normalize_history(history)

    if count_chunks(conn) == 0:
        return {"answer": "Belum ada dokumen yang di-index.", "sources": []}

    docs = [
        doc for doc in retrieve(conn, providers, retrieval_text(history, question), top_k=top_k)
        if doc["score"] >= min_score
    ]
    if not docs:
        return {"answer": NO_INFO_ANSWER, "sources": []}

    # Chat Completions, not Responses: OpenAI-compatible gateways often only serve this one.
    response = providers.llm.chat.completions.create(
        model=providers.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTIONS},
            *history,
            {"role": "user", "content": build_prompt(question, docs)},
        ],
    )
    return {"answer": response.choices[0].message.content or "", "sources": docs}
