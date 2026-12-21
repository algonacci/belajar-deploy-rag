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
   membuat embedding, dan menyimpannya ke SQLite. Hasilnya tampil sebagai pesan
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
| Tanya "Apa skill cloud Eric?" | Jawaban berbahasa Indonesia + sumber dengan skor 0..1, diurutkan menurun |
| Pertanyaan kosong | Pesan validasi, tidak ada panggilan API |
| `OPENAI_API_KEY` tidak di-set | App gagal start dengan pesan jelas |

## Aturan
RAG-001 s/d RAG-007 di `invariants.md`.

## Keputusan
- Deploy: lokal dulu (`flask run` / `uv run belajar-deploy-rag`). Target deploy
  diputuskan belakangan; Dockerfile dan gunicorn di luar scope pekerjaan ini.
- Provider: OpenAI (`text-embedding-3-small`, `gpt-4.1-mini`) seperti notebook,
  dengan `OPENAI_BASE_URL` opsional untuk gateway OpenAI-compatible.
- Batas upload: 10 MB; lebih dari itu ditolak dengan pesan error.
- Output `intro_rag.ipynb` dikosongkan (kodenya tetap) karena repo publik.

## Keputusan terbuka
- Target deploy (VPS + Docker atau PaaS).
