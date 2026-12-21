# Invariants

| ID | Aturan | Cek |
|---|---|---|
| RAG-001 | Dokumen dengan sha256 teks yang sama hanya di-index sekali. | unit (SQLite tmp) |
| RAG-002 | Ingest bersifat atomik: kalau embedding gagal, tidak ada baris `documents` atau `chunks` yang tertinggal. | unit (embedding di-stub agar gagal) |
| RAG-003 | Semua embedding di DB berdimensi sama (dimensi dari dokumen pertama), bebas NaN, dan tidak nol; skor NaN tidak pernah tampil atau ikut di top-k; embedding query dengan dimensi berbeda ditolak. | unit (vektor nol / NaN / dimensi lain) |
| RAG-004 | Hasil retrieval terurut menurun berdasarkan skor, berisi paling banyak top_k item, dan skor tiap item sesuai dengan chunk-nya (bukan tertukar). | unit (vektor buatan) |
| RAG-005 | Tanpa dokumen ter-index atau dengan pertanyaan kosong, LLM tidak dipanggil. | unit (client di-stub) |
| RAG-006 | Hanya ekstensi pdf, txt, dan md yang diterima; nama file disanitasi sebelum disimpan. | unit |
| RAG-007 | API key hanya dibaca dari environment, tidak pernah ada di repo, template, atau log. | review + grep di CI |
| RAG-008 | Kalau tidak ada chunk dengan skor >= `RAG_MIN_SCORE` (default 0.45), jawabannya persis "Saya tidak memiliki informasi tentang itu." tanpa sumber dan tanpa memanggil LLM; chunk di bawah ambang tidak masuk prompt maupun daftar sumber. | unit (client di-stub) |
| RAG-009 | LLM menerima paling banyak 10 pesan riwayat terakhir, hanya ber-role `user` atau `assistant` dan berurutan sama seperti di browser; role lain dari klien ditolak, tiap pesan maks 4000 karakter. | unit (client di-stub) |
| RAG-010 | Teks retrieval adalah gabungan maks 3 pesan `user` terakhir termasuk pesan baru; jawaban AI tidak ikut di-embed. | unit (embedder di-stub) |
