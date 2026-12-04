# Sign language prediction

Real-time sign recognition in the browser. A YOLOv8 classification model (`best.pt`) runs behind a FastAPI server, and a single-page frontend sends webcam frames to it.

```
sign-language-prediction/
├── backend/
│   ├── main.py            FastAPI app (API + serves the frontend)
│   ├── requirements.txt
│   └── model/
│       ├── best.pt        your weights
│       └── labels.txt     your 26 labels (Angry, Bored, ... Zealous)
└── frontend/
    └── index.html         camera UI (no build step)
```

## Run it

Python 3.9 or newer is required.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000**, press *Start camera*, and allow camera access.

Browsers only allow the camera on `localhost` or HTTPS. To use it from a phone on your network, serve the app over HTTPS (for example with a tunnel such as `ngrok http 8000`).

## How it works

1. The browser crops the center square of the video, resizes it to 256 px, and sends it as a JPEG to `POST /api/predict` about 5 to 6 times a second.
2. The server returns the best match and the top 5 with confidences.
3. If the same sign stays above the confidence threshold for the hold time, it is added to the message. Lower your hand or change signs before repeating the same word.

The square you see in the preview is exactly what the model sees.

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/api/health` | Server and model status |
| GET | `/api/labels` | All class labels |
| POST | `/api/predict` | `multipart/form-data` with an image in the `file` field |

Example:

```bash
curl -F "file=@hand.jpg" http://localhost:8000/api/predict
```

```json
{
  "prediction": { "index": 9, "label": "Happy", "confidence": 0.9731 },
  "top": [ { "index": 9, "label": "Happy", "confidence": 0.9731 } ],
  "inference_ms": 18.4
}
```

(`top` holds up to five entries.) Interactive docs are at `/docs`.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `backend/model/best.pt` | Path to the weights |
| `LABELS_PATH` | `backend/model/labels.txt` | Path to the labels file |

To serve the frontend separately, open `index.html?api=http://your-server:8000`. CORS is open by default; restrict `allow_origins` in `main.py` before deploying.

## Improving accuracy

- Keep one hand centered in the square, with good lighting and a plain background.
- If predictions look like the opposite hand or are consistently wrong, turn on *Flip frames before predicting*. Training photos are often mirrored.
- Raise *Confidence needed* if words get added by mistake, and lower it if signs are slow to register.
- Training images are usually tightly cropped around the hand. If yours were, stand close to the camera.
- For a GPU, install a CUDA build of PyTorch. Ultralytics will use it automatically.

## Notes

- `best.pt` is a classification model, so it labels the whole frame. It does not locate the hand. It always picks one of the 26 classes, even when no hand is visible, which is why the confidence threshold matters.
- Ultralytics is licensed under AGPL-3.0. Check the terms if you plan to distribute this commercially.
