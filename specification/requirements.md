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
- Streaming jawaban (token per token).
- Riwayat chat di server atau yang bertahan setelah tab ditutup; beberapa
  percakapan sekaligus.
- LLM menulis ulang pertanyaan susulan (query rewriting).
- Format selain PDF, TXT, dan MD.
- Frontend framework (React dan sejenisnya), build step CSS/JS.
- Antrian atau background worker: ingest berjalan sinkron di request.

## Aktor dan alur
1. User membuka `/`: daftar dokumen + form upload, lalu area chat.
2. User mengunggah file, lalu server memuat, memotong (1000 kata, overlap 200),
   membuat embedding lewat Ollama lokal, dan menyimpannya ke SQLite. Hasilnya tampil sebagai pesan
   berhasil, dokumen sudah ada, atau error.
3. User mengetik pesan di chat. Browser mengirim pesan baru + riwayat ke
   `POST /chat` (JSON) tanpa reload halaman. Server:
   - retrieve top-5 chunk memakai gabungan 3 pertanyaan user terakhir
     (termasuk yang baru), lalu buang chunk di bawah `RAG_MIN_SCORE`;
   - kalau tidak ada chunk tersisa: balas "Saya tidak memiliki informasi
     tentang itu." tanpa memanggil LLM;
   - kalau ada: kirim ke LLM system prompt + context chunk, 10 pesan riwayat
     terakhir (user dan jawaban AI), lalu pesan baru.
4. Jawaban tampil sebagai bubble AI (markdown dirender, disanitasi). Di bawah
   tiap bubble ada lipatan "Sumber (n)": nama file, skor, potongan teks.
5. Riwayat disimpan di `sessionStorage` browser: bertahan saat reload atau
   setelah upload, hilang saat tab ditutup. Tombol "Chat baru" mengosongkan
   riwayat. Server tidak menyimpan riwayat.
6. Selama menunggu jawaban: bubble "sedang mengetik" dan tombol kirim nonaktif.
   Kalau gagal: bubble error dengan pesan jelas, pesan user tetap ada.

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
| Susulan "yang fungsi ginjal apa aja?" setelah tanya daftar fitur | Retrieve dari gabungan pertanyaan, jawaban nyambung ke jawaban sebelumnya |
| Susulan "terus ayam KFC?" setelah percakapan soal fitur | Kalau skor gabungan lolos ambang, LLM dipanggil dan diminta menjawab persis kalimat "tidak memiliki informasi" |
| Reload halaman di tengah chat | Bubble lama tetap tampil |
| Klik "Chat baru" | Bubble hilang, pesan berikutnya dikirim tanpa riwayat |
| Riwayat lebih dari 10 pesan | Hanya 10 terakhir yang dikirim ke LLM |
| Pesan kosong | Pesan validasi, tidak ada panggilan API |
| `LLM_API_KEY`, `LLM_MODEL_NAME`, atau `EMBEDDING_MODEL_NAME` tidak di-set | App gagal start dengan pesan jelas |
| Model embedding diganti setelah ada dokumen ter-index | Upload dan tanya ditolak dengan pesan "dimensi embedding" |

## Aturan
RAG-001 s/d RAG-010 di `invariants.md`.

## Keputusan
- Deploy: image Docker (multi-stage, uv, `python:3.15-slim`, user non-root,
  gunicorn 1 worker 8 thread, port dari `PORT`, default 8000). `.env` tidak
  masuk image; dikirim saat `docker run`. SQLite di volume `/app/data`. Ollama
  tetap di host, diakses lewat `host.docker.internal`. CI (GitHub Actions)
  menjalankan pytest dan build + smoke test image; image belum di-push ke
  registry mana pun.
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
- Chat: riwayat dari browser, maks 10 pesan ke LLM, retrieval dari 3 pertanyaan
  user terakhir. Halaman butuh JavaScript (form `/ask` lama dihapus).
- Batas upload: 10 MB; lebih dari itu ditolak dengan pesan error.
- Output `intro_rag.ipynb` dikosongkan (kodenya tetap) karena repo publik.

## Keputusan terbuka
- Host tujuan deploy dan registry image.
