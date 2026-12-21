# RAG web app (Flask + Jinja)

## Tujuan
Memindahkan RAG dari `intro_rag.ipynb` menjadi web app Flask yang bisa
di-deploy. User mengunggah dokumen, lalu bertanya, dan jawabannya hanya
berdasarkan isi dokumen itu, lengkap dengan sumbernya. Ini proyek belajar
deploy, jadi app-nya dibuat sederhana dan mudah dibaca.

## Di luar scope
- Login, akun, atau multi-user: semua dokumen dipakai bersama.
- Hapus atau edit dokumen lewat UI.
- Vector DB eksternal (pgvector, Chroma, dan sejenisnya): tetap SQLite + numpy.
- Streaming jawaban, riwayat chat yang disimpan, dan chat multi-turn.
- Format selain PDF, TXT, dan MD.
- Frontend framework (React dan sejenisnya), build step CSS/JS.
- Antrian atau background worker: ingest berjalan sinkron di request.

## Aktor dan alur
1. User membuka `/`: form upload, daftar dokumen ter-index, dan form tanya.
2. User mengunggah file, lalu server memuat, memotong (1000 kata, overlap 200),
   membuat embedding lewat Ollama lokal, dan menyimpannya ke SQLite. Hasilnya tampil sebagai pesan
   berhasil, dokumen sudah ada, atau error.
3. User mengirim pertanyaan, lalu server mengambil top-5 chunk dengan cosine
   similarity, memanggil LLM, dan merender jawaban beserta daftar sumber
   (nama file + skor).

Semua fungsi RAG ada di `helpers.py`. `app.py` hanya berisi route dan render
Jinja.

## Contoh konkret
| Input / situasi | Hasil yang diharapkan |
|---|---|
| Upload `cv.pdf` yang ada teksnya | "Berhasil di-index: cv.pdf (N chunk)", muncul di daftar dokumen |
| Upload file yang isinya sama persis | "Sudah pernah di-index", tidak ada baris baru |
| Upload `.docx` | Error "format tidak didukung", tidak ada yang disimpan |
| Upload file > 10 MB | Error "file terlalu besar", tidak ada yang disimpan |
| Upload PDF hasil scan tanpa teks | Error "tidak ada teks", tidak ada yang disimpan |
| Tanya saat belum ada dokumen | "Belum ada dokumen yang di-index.", LLM tidak dipanggil |
| Tanya hal di luar dokumen ("ayam KFC") | "Saya tidak memiliki informasi tentang itu.", tanpa sumber, LLM tidak dipanggil |
| Tanya "Apa skill cloud Eric?" | Jawaban berbahasa Indonesia + sumber dengan skor 0..1, diurutkan menurun |
| Pertanyaan kosong | Pesan validasi, tidak ada panggilan API |
| `LLM_API_KEY`, `LLM_MODEL_NAME`, atau `EMBEDDING_MODEL_NAME` tidak di-set | App gagal start dengan pesan jelas |
| Model embedding diganti setelah ada dokumen ter-index | Upload dan tanya ditolak dengan pesan "dimensi embedding" |

## Aturan
RAG-001 s/d RAG-008 di `invariants.md`.

## Keputusan
- Deploy: lokal dulu (`flask run` / `uv run belajar-deploy-rag`). Target deploy
  diputuskan belakangan; Dockerfile dan gunicorn di luar scope pekerjaan ini.
- Jawaban: API OpenAI-compatible (Chat Completions) lewat `LLM_API_KEY`,
  `LLM_BASE_URL` (opsional), dan `LLM_MODEL_NAME` (wajib, saat ini
  `orvix/deepseek-v4.1-flash`). Gateway Orvix tidak punya Responses API dan
  endpoint embeddings.
- Embedding: Ollama lokal lewat endpoint OpenAI-compatible, `EMBEDDING_BASE_URL`
  (default `http://localhost:11434/v1`) dan `EMBEDDING_MODEL_NAME` (wajib, saat
  ini `qwen3-embedding:8b`, 4096 dimensi).
- Nama env tidak memakai prefix `OPENAI_`.
- Ambang relevansi `RAG_MIN_SCORE` default 0.45, dengan instruksi query Qwen3
  (`Instruct: ... Query:`). Dikalibrasi 21 Des 2026 di 2 dokumen: query relevan
  0.505-0.726, query acak 0.297-0.404. Perlu dikalibrasi ulang kalau model
  embedding diganti.
- Batas upload: 10 MB; lebih dari itu ditolak dengan pesan error.
- Output `intro_rag.ipynb` dikosongkan (kodenya tetap) karena repo publik.

## Keputusan terbuka
- Target deploy (VPS + Docker atau PaaS).
