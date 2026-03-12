"""
RAG Chatbot — Flask Application Entry Point
Supports SageMaker JupyterLab proxy environments (dynamic base URL).
"""
import os
import uuid
import logging
from pathlib import Path

# ── Load .env FIRST before anything else ─────────────────────────────────────
from dotenv import load_dotenv
load_dotenv(override=True)

# Force-extract bucket name immediately after loading env
# so any URL format in S3_BUCKET_NAME is cleaned up right away
import os as _os
if _os.environ.get("S3_BUCKET_NAME"):
    from utils.config_loader import extract_bucket_name as _extract
    _clean = _extract(_os.environ["S3_BUCKET_NAME"])
    if _clean != _os.environ["S3_BUCKET_NAME"]:
        print(f"[STARTUP] S3_BUCKET_NAME cleaned: '{_os.environ['S3_BUCKET_NAME']}' → '{_clean}'")
    _os.environ["S3_BUCKET_NAME"] = _clean

from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from werkzeug.utils import secure_filename

from utils.config_loader import load_config, get_active_model_name
from utils.document_processor import (
    load_document, load_from_s3, list_s3_documents, chunk_documents, SUPPORTED_EXTENSIONS
)
from utils.embeddings_manager import get_embeddings
from utils.vector_store import add_documents, delete_index, get_indexed_files
from utils.rag_chain import query, clear_history, get_history

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "rag-chatbot-secret-2024")

# ── CORS: allow all origins for SageMaker proxy compatibility ─────────────────
CORS(app, supports_credentials=True)

# ── Load config once ──────────────────────────────────────────────────────────
config = load_config()
upload_folder = Path(config["app"]["upload_folder"])
upload_folder.mkdir(parents=True, exist_ok=True)
app.config["UPLOAD_FOLDER"] = str(upload_folder)
app.config["MAX_CONTENT_LENGTH"] = config["app"]["max_file_size_mb"] * 1024 * 1024


# ── Global error handlers — always return JSON, never HTML ───────────────────
@app.errorhandler(400)
def bad_request(e):
    return jsonify({"success": False, "error": f"Bad request: {str(e)}"}), 400

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": f"Endpoint not found: {request.path}"}), 404

@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"success": False, "error": "Method not allowed"}), 405

@app.errorhandler(500)
def server_error(e):
    logger.error(f"Unhandled server error: {e}", exc_info=True)
    return jsonify({"success": False, "error": f"Internal server error: {str(e)}"}), 500

@app.errorhandler(Exception)
def unhandled_exception(e):
    logger.error(f"Unhandled exception: {e}", exc_info=True)
    return jsonify({"success": False, "error": str(e)}), 500


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return render_template("index.html")


@app.route("/api/config", methods=["GET"])
def get_config():
    cfg = load_config()
    provider = cfg["llm"]["provider"]
    bucket = cfg["s3"].get("bucket_name", "").strip()
    return jsonify({
        "provider": provider,
        "model": get_active_model_name(cfg),
        "embeddings_provider": cfg["embeddings"]["provider"],
        "embeddings_model": (
            cfg["embeddings"]["bedrock"]["model_id"]
            if cfg["embeddings"]["provider"] == "bedrock"
            else cfg["embeddings"]["openai"]["model"]
        ),
        "chunk_size": cfg["chunking"]["chunk_size"],
        "chunk_overlap": cfg["chunking"]["chunk_overlap"],
        "top_k": cfg["retrieval"]["top_k"],
        "s3_bucket": bucket,
        "s3_configured": bool(bucket),
        "indexed_files": get_indexed_files(),
    })


@app.route("/api/upload", methods=["POST"])
def upload_document():
    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file provided"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"success": False, "error": "No filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return jsonify({
            "success": False,
            "error": f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        }), 400

    filename = secure_filename(file.filename)
    save_path = upload_folder / filename
    file.save(str(save_path))
    logger.info(f"Saved uploaded file: {save_path}")

    return _process_and_index(str(save_path), filename)


@app.route("/api/s3/list", methods=["GET"])
def list_s3():
    try:
        cfg = load_config()
        bucket = cfg["s3"].get("bucket_name", "").strip()
        # Accept optional prefix override from query param
        prefix = request.args.get("prefix", cfg["s3"].get("documents_prefix", ""))

        if not bucket:
            return jsonify({
                "success": False,
                "error": "S3 bucket not configured. Set S3_BUCKET_NAME in your .env file."
            }), 200

        logger.info(f"Listing S3 bucket: {bucket}, prefix: '{prefix}'")
        s3 = _get_s3_client(cfg)
        files = list_s3_documents(bucket, prefix, s3)
        return jsonify({
            "success": True,
            "files": files,
            "bucket": bucket,
            "prefix": prefix,
            "count": len(files)
        })
    except Exception as e:
        logger.error(f"S3 list error: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 200


@app.route("/api/s3/load", methods=["POST"])
def load_s3_document():
    try:
        data = request.get_json()
        key = data.get("key", "").strip()
        if not key:
            return jsonify({"success": False, "error": "S3 key required"}), 400

        cfg = load_config()
        bucket = cfg["s3"].get("bucket_name", "").strip()
        if not bucket:
            return jsonify({"success": False, "error": "S3 bucket not configured. Set S3_BUCKET_NAME in .env"}), 400

        logger.info(f"Loading from S3: s3://{bucket}/{key}")
        s3 = _get_s3_client(cfg)
        docs, error = load_from_s3(bucket, key, s3)

        if error:
            return jsonify({"success": False, "error": error}), 400

        chunks = chunk_documents(docs, cfg)
        embeddings = get_embeddings(cfg)
        success, msg = add_documents(chunks, embeddings, cfg)

        return jsonify({
            "success": success,
            "message": msg,
            "filename": Path(key).name,
            "chunks": len(chunks),
        })
    except Exception as e:
        logger.error(f"S3 load error: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 200


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"success": False, "error": "Question is required"}), 400

    session_id = session.get("session_id", str(uuid.uuid4()))

    try:
        cfg = load_config()
        result = query(question, session_id, cfg)
        return jsonify({"success": True, **result})
    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def chat_history():
    session_id = session.get("session_id", "")
    history = get_history(session_id)
    return jsonify({"success": True, "history": history, "session_id": session_id})


@app.route("/api/history/clear", methods=["POST"])
def clear_chat_history():
    session_id = session.get("session_id", "")
    clear_history(session_id)
    return jsonify({"success": True, "message": "Conversation history cleared"})


@app.route("/api/index/clear", methods=["POST"])
def clear_index():
    cfg = load_config()
    delete_index(cfg)
    return jsonify({"success": True, "message": "Vector store cleared"})


@app.route("/api/health", methods=["GET"])
def health():
    cfg = load_config()
    return jsonify({
        "status": "ok",
        "provider": cfg["llm"]["provider"],
        "model": get_active_model_name(cfg),
        "indexed_files": len(get_indexed_files()),
        "s3_bucket": cfg["s3"].get("bucket_name", "not configured"),
    })


# ── Helpers ───────────────────────────────────────────────────────────────────

def _process_and_index(file_path: str, filename: str):
    cfg = load_config()
    docs, error = load_document(file_path)

    if error:
        return jsonify({"success": False, "error": error}), 400

    if not docs:
        return jsonify({"success": False, "error": "No text could be extracted from the file"}), 400

    chunks = chunk_documents(docs, cfg)
    embeddings = get_embeddings(cfg)
    success, msg = add_documents(chunks, embeddings, cfg)

    return jsonify({
        "success": success,
        "message": msg,
        "filename": filename,
        "pages": len(docs),
        "chunks": len(chunks),
    })


def _get_s3_client(cfg: dict):
    import boto3
    bedrock_cfg = cfg["llm"]["bedrock"]
    session_kwargs = {"region_name": cfg["s3"].get("region", bedrock_cfg["region"])}
    if bedrock_cfg.get("aws_access_key_id"):
        session_kwargs["aws_access_key_id"] = bedrock_cfg["aws_access_key_id"]
        session_kwargs["aws_secret_access_key"] = bedrock_cfg["aws_secret_access_key"]
        if bedrock_cfg.get("aws_session_token"):
            session_kwargs["aws_session_token"] = bedrock_cfg["aws_session_token"]
    return boto3.Session(**session_kwargs).client("s3")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", config["app"]["port"]))
    logger.info(f"Starting RAG Chatbot on port {port}")
    logger.info(f"S3 Bucket: {config['s3'].get('bucket_name', 'NOT CONFIGURED')}")
    app.run(
        host=config["app"]["host"],
        port=port,
        debug=config["app"]["debug"],
    )
