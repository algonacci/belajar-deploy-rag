import os
import secrets
import tempfile
from pathlib import Path

from flask import Flask, flash, g, jsonify, redirect, render_template, request, url_for
from openai import OpenAIError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from . import helpers

MAX_UPLOAD_MB = 10


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
        MAX_CONTENT_LENGTH=MAX_UPLOAD_MB * 1024 * 1024,
        DB_PATH=os.environ.get("DB_PATH") or str(Path("data") / "rag.db"),
        MIN_SCORE=float(os.environ.get("RAG_MIN_SCORE") or helpers.DEFAULT_MIN_SCORE),
        PROVIDERS=None,
    )
    if test_config:
        app.config.update(test_config)

    providers = app.config["PROVIDERS"] or helpers.make_providers()

    def get_db():
        if "db" not in g:
            g.db = helpers.connect(app.config["DB_PATH"])
        return g.db

    @app.teardown_appcontext
    def close_db(_exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    def render_index(**context):
        return render_template(
            "index.html",
            documents=helpers.list_documents(get_db()),
            max_upload_mb=MAX_UPLOAD_MB,
            max_history=helpers.MAX_HISTORY_MESSAGES,
            max_message_chars=helpers.MAX_MESSAGE_CHARS,
            llm_model=providers.llm_model,
            embedding_model=providers.embedding_model,
            **context,
        )

    @app.get("/")
    def index():
        return render_index()

    @app.post("/upload")
    def upload():
        file = request.files.get("document")
        if file is None or not file.filename:
            flash("Pilih file dulu sebelum upload.", "error")
            return redirect(url_for("index"))

        extension = helpers.file_extension(file.filename)
        if not helpers.allowed_file(file.filename):
            flash("Format tidak didukung. Pakai PDF, TXT, atau MD.", "error")
            return redirect(url_for("index"))

        filename = secure_filename(file.filename)
        if helpers.file_extension(filename) != extension:
            filename = f"dokumen.{extension}"

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / filename
            file.save(path)
            try:
                result = helpers.ingest_document(get_db(), providers, path, filename)
            except helpers.IngestError as exc:
                flash(str(exc), "error")
                return redirect(url_for("index"))
            except OpenAIError as exc:
                app.logger.warning("Embedding gagal: %s", type(exc).__name__)
                flash("Gagal membuat embedding. Pastikan server embedding (Ollama) jalan, lalu coba lagi.", "error")
                return redirect(url_for("index"))

        if result["status"] == "duplicate":
            flash(f"{filename} sudah pernah di-index.", "info")
        else:
            flash(f"Berhasil di-index: {filename} ({result['chunks']} chunk).", "success")
        return redirect(url_for("index"))

    @app.post("/chat")
    def chat():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Body harus JSON."), 400
        try:
            result = helpers.chat_rag(
                get_db(),
                providers,
                payload.get("message"),
                payload.get("history"),
                min_score=app.config["MIN_SCORE"],
            )
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except OpenAIError as exc:
            app.logger.warning("Panggilan model gagal: %s", type(exc).__name__)
            return jsonify(
                error="Gagal menghubungi model embedding atau LLM. Cek Ollama, API key, dan koneksi."
            ), 502
        return jsonify(result)

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc):
        flash(f"File terlalu besar. Maksimal {MAX_UPLOAD_MB} MB.", "error")
        return redirect(url_for("index"))

    return app
