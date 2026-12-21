import hashlib
import os
import sqlite3
from pathlib import Path

import numpy as np
from openai import OpenAI
from pypdf import PdfReader

EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4.1-mini"
EMBEDDING_DIM = 1536
EMBED_BATCH_SIZE = 100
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
    "Kamu adalah AI assistant yang menjawab berdasarkan dokumen yang diberikan."
)


class IngestError(ValueError):
    pass


def make_client():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY belum di-set. Isi di file .env atau environment."
        )
    return OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)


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


def generate_embeddings(client, texts):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [np.array(item.embedding, dtype=np.float32) for item in response.data]

    if len(vectors) != len(texts):
        raise IngestError("Jumlah embedding tidak sama dengan jumlah chunk.")

    for vector in vectors:
        # A zero or NaN vector makes cosine similarity NaN, which argsort ranks first.
        if (
            vector.shape != (EMBEDDING_DIM,)
            or not np.all(np.isfinite(vector))
            or not np.any(vector)
        ):
            raise IngestError("Embedding dari API tidak valid (dimensi salah, NaN, atau nol).")

    return vectors


def ingest_document(conn, client, file_path, filename):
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

    vectors = []
    for start in range(0, len(chunks), EMBED_BATCH_SIZE):
        vectors.extend(generate_embeddings(client, chunks[start:start + EMBED_BATCH_SIZE]))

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


def retrieve(conn, client, query, top_k=5):
    rows = conn.execute(
        """
        SELECT chunks.id, documents.filename, chunks.content, chunks.embedding
        FROM chunks
        JOIN documents ON chunks.document_id = documents.id
        """
    ).fetchall()
    if not rows:
        return []

    query_vector = generate_embeddings(client, [query])[0]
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
3. Jika informasi tidak ditemukan, katakan bahwa informasi tidak tersedia dalam dokumen.
4. Sertakan nama source jika relevan.
5. Jawab menggunakan Bahasa Indonesia.

CONTEXT:
{context}

QUESTION:
{question}
"""


def ask_rag(conn, client, question, top_k=5):
    question = (question or "").strip()
    if not question:
        raise ValueError("Pertanyaan tidak boleh kosong.")

    if count_chunks(conn) == 0:
        return {"answer": "Belum ada dokumen yang di-index.", "sources": []}

    docs = retrieve(conn, client, question, top_k=top_k)
    if not docs:
        return {"answer": "Tidak ada potongan dokumen yang relevan.", "sources": []}

    response = client.responses.create(
        model=LLM_MODEL,
        instructions=SYSTEM_INSTRUCTIONS,
        input=build_prompt(question, docs),
    )
    return {"answer": response.output_text, "sources": docs}
