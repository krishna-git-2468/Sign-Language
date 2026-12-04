import io
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

log = logging.getLogger("sign-api")
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "model" / "best.pt"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", BASE_DIR / "model" / "labels.txt"))
FRONTEND_DIR = BASE_DIR.parent / "frontend"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB
TOP_K = 5


def load_labels(path: Path) -> dict:
    labels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        idx, name = line.split(":", 1)
        labels[int(idx.strip())] = name.strip()
    return labels


class ModelState:
    model = None
    labels = {}
    lock = threading.Lock()


state = ModelState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model weights not found at {MODEL_PATH}")
    state.labels = load_labels(LABELS_PATH) if LABELS_PATH.exists() else {}
    state.model = YOLO(str(MODEL_PATH))
    if state.model.task != "classify":
        raise RuntimeError(
            f"Expected a classification model, but best.pt is a '{state.model.task}' model."
        )
    for idx, name in state.model.names.items():
        state.labels.setdefault(int(idx), str(name))
    state.model.predict(Image.new("RGB", (224, 224)), verbose=False)
    log.info("Loaded %s with %d classes", MODEL_PATH.name, len(state.labels))
    yield


app = FastAPI(title="Sign language prediction", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def describe(idx: int, confidence) -> dict:
    label = state.labels.get(idx, str(idx))
    return {
        "index": idx,
        "label": label,
        "confidence": None if confidence is None else round(float(confidence), 4),
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok" if state.model is not None else "loading",
        "classes": len(state.labels),
        "model": MODEL_PATH.name,
    }


@app.get("/api/labels")
def labels():
    return [describe(i, None) for i in sorted(state.labels)]


@app.post("/api/predict")
def predict(file: UploadFile = File(...)):
    """Classify one image. Send it as multipart/form-data in the 'file' field."""
    if state.model is None:
        raise HTTPException(503, "The model is still loading. Try again in a moment.")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The image is larger than 8 MB. Send a smaller one.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file isn't a readable image. Send a JPEG or PNG.")

    start = time.perf_counter()
    with state.lock:
        result = state.model.predict(image, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    probs = result.probs
    indices = probs.top5[:TOP_K]
    confs = probs.top5conf.tolist()[:TOP_K]
    top = [describe(int(i), c) for i, c in zip(indices, confs)]
    return {"prediction": top[0], "top": top, "inference_ms": round(elapsed_ms, 1)}

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND_DIR / "index.html")

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")