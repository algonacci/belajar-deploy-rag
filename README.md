# belajar-deploy-rag

Web app RAG (Flask + Jinja): upload PDF/TXT/MD, lalu chat dengan isinya.
Jawaban dari LLM OpenAI-compatible, embedding dari Ollama, data di SQLite.

## Jalan lokal

```bash
cp .env.example .env   # isi LLM_API_KEY dan FLASK_SECRET_KEY
ollama pull qwen3-embedding:8b
uv run belajar-deploy-rag   # http://127.0.0.1:5000
```

## Docker

```bash
docker build -t belajar-deploy-rag .
docker run -d --name rag -p 8000:8000 \
  --env-file .env \
  -e EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1 \
  --add-host=host.docker.internal:host-gateway \
  -v rag-data:/app/data \
  belajar-deploy-rag
```

- `.env` tidak ikut masuk image; isinya dikirim saat `docker run`.
- Database ada di volume `rag-data` (`/app/data/rag.db`).
- Ollama jalan di host. `--add-host` dibutuhkan di Linux; Docker Desktop
  sudah punya `host.docker.internal`.
- Port container bisa diganti lewat env `PORT` (default 8000).

## Docker Compose (app + Ollama)

```bash
cp .env.example .env   # isi LLM_*, FLASK_SECRET_KEY, EMBEDDING_MODEL_NAME, BIND_ADDR
docker compose up -d --build
docker compose exec ollama ollama pull qwen3-embedding:0.6b   # sama dengan EMBEDDING_MODEL_NAME
```

Ollama jalan di container sendiri (tanpa port ke host), model disimpan di
volume `ollama-models`. App di-bind ke `BIND_ADDR:HOST_PORT`.

## Tes

```bash
uv run pytest
```
