"""Model loading with ONNX primary and PyTorch fallback. Singleton pattern."""

import os
import threading
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path

from loguru import logger
from transformers import AutoTokenizer

from backend.app.core.config import MODEL_NAME, settings
from ml.int8 import session_options
from ml.training.labels import LABEL_NAMES

_model_instance: dict | None = None
_loaded_at: str | None = None
_backend: str | None = None
_load_lock = threading.Lock()


def _find_project_root() -> Path:
    """Walk up from this file to find the project root (where ml/ lives)."""
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "ml").is_dir():
            return parent
    return Path.cwd()


def _load_onnx(onnx_dir: Path, tokenizer):
    """Load ONNX model via onnxruntime."""
    import onnxruntime as ort

    onnx_files = list(onnx_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx files found in {onnx_dir}")

    model_path = onnx_files[0]
    logger.info(f"Loading ONNX model from {model_path}")
    options = session_options()
    options.intra_op_num_threads = int(os.getenv("ORT_THREADS", "0"))  # 0 lets ONNX Runtime choose
    session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    label_map = {str(i): name for i, name in enumerate(LABEL_NAMES)}

    return {
        "session": session,
        "tokenizer": tokenizer,
        "backend": "onnx",
        "label_map": label_map,
        "model_path": str(model_path),
    }


def _load_pytorch(model_dir: Path, tokenizer):
    """Load PyTorch model as fallback."""
    from transformers import AutoModelForSequenceClassification

    logger.info(f"Loading PyTorch model from {model_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    label_map = {str(i): name for i, name in enumerate(LABEL_NAMES)}

    return {
        "model": model,
        "tokenizer": tokenizer,
        "backend": "pytorch",
        "label_map": label_map,
        "model_path": str(model_dir),
    }


def _version(model: dict) -> str:
    """Changes when the file being served changes, so cached answers from an older model are not reused."""
    path = Path(model["model_path"])
    try:
        stat = path.stat()
    except OSError:
        return str(path)
    return f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}"


def get_model() -> dict:
    """Get or load the model singleton."""
    if _model_instance is not None:
        return _model_instance

    with _load_lock:
        return _model_instance if _model_instance is not None else _load()


def _load() -> dict:
    global _model_instance, _loaded_at, _backend

    root = _find_project_root()
    onnx_dir = root / settings.onnx_model_path
    pytorch_dir = root / settings.model_path

    # A folder counts only when a model is in it: a stopped training run leaves an empty one behind.
    # The API image has no PyTorch, so there only an exported ONNX model counts.
    has_onnx = any(onnx_dir.glob("*.onnx"))
    has_pytorch = (pytorch_dir / "config.json").is_file() and find_spec("torch") is not None
    if not has_onnx and not has_pytorch:
        raise FileNotFoundError(f"No model to serve at {onnx_dir} or {pytorch_dir}")
    tokenizer_path = pytorch_dir if has_pytorch else onnx_dir

    logger.info(f"Loading tokenizer from {tokenizer_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
    except Exception as e:  # a cut short file raises a plain Exception
        raise OSError(f"The tokenizer in {tokenizer_path} could not be loaded: {e}") from e

    # Try ONNX first, fall back to PyTorch
    try:
        model = _load_onnx(onnx_dir, tokenizer)
        _backend = "onnx"
    except Exception as e:
        if not has_pytorch:
            # A damaged or half written file is "no model" to a caller, not a crash.
            raise OSError(f"The model in {onnx_dir} could not be loaded: {e}") from e
        logger.warning(f"ONNX load failed ({e}), falling back to PyTorch")
        model = _load_pytorch(pytorch_dir, tokenizer)
        _backend = "pytorch"
    model["version"] = _version(model)
    _model_instance = model

    _loaded_at = datetime.now(UTC).isoformat()
    logger.info(f"Model loaded via {_backend} backend")
    return _model_instance


def reload_model():
    """Load the model again. The one being served stays until the new one has loaded."""
    with _load_lock:
        return _load()


def cleanup_model():
    """Cleanup model resources."""
    global _model_instance, _loaded_at, _backend
    _model_instance = None
    _loaded_at = None
    _backend = None
    logger.info("Model resources cleaned up")


def model_state() -> dict:
    """Return current model state metadata."""
    return {
        "model_name": MODEL_NAME,
        "model_path": _model_instance["model_path"] if _model_instance else "not loaded",
        "backend": _backend or "not loaded",
        "loaded_at": _loaded_at,
        "status": "loaded" if _model_instance else "not loaded",
    }
