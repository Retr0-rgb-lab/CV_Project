#!/usr/bin/env python3
"""DeskCheck local application backend (Task 5).

Purpose
-------
Serve the trained detector over HTTP so the Next.js frontend can compare a before/after
photo pair and list the object changes.

The state derivation is **not** reimplemented here. It reuses the frozen rules from
`tools/eval_states.py` (`predict_events` / `displacement` / `pick_best`), so the app
produces exactly the events the evaluation scored. The inference parameters are read from
one place (`tools/dataset_format.py` + the argparse defaults of the eval scripts) and are
reported by `/api/config`, so the UI can show what was actually used.

Endpoints
---------
GET  /api/health    liveness + whether the model is loaded
GET  /api/config    model path, inference parameters, class/status vocabularies
POST /api/analyze   multipart form: `before` and `after` image files -> events + boxes

Usage: ~/venvs/deskcheck/bin/python app/backend/server.py --port 8000
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))

from dataset_format import CLASSES, CLASS_CN, STATUSES, TAU  # noqa: E402
from eval_states import predict_events  # noqa: E402

# The default checkpoint: the fine-tuned YOLOv8n selected by the 24-arm matrix
# (cmp_lwneck05, seed 0). Same file as analysis/results/cmp_lwneck05_s0_retr0/best.pt.
DEFAULT_MODEL = os.path.join(REPO, "analysis", "results", "final_model", "best.pt")

# Inference parameters. These MUST match the evaluation; see /api/config which reports
# them, and app/README.md which records the equality check.
APP_CONF = 0.25
IMGSZ = 1280
CONF = 0.001
IOU = 0.7

MAX_UPLOAD_BYTES = 25 * 1024 * 1024      # per image
ALLOWED_SUFFIX = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _check_params_match_eval() -> list[str]:
    """Compare our constants with the argparse defaults of the eval scripts.

    Returns a list of human-readable mismatches (empty when everything agrees). The app
    refuses to start when this is non-empty, so the app can never silently drift away
    from the evaluation configuration.
    """
    import re
    problems = []
    checks = [
        ("tools/eval_states.py", "--app-conf", APP_CONF),
        ("tools/eval_states.py", "--tau", TAU),
        ("tools/eval_states.py", "--imgsz", IMGSZ),
        ("tools/eval_states.py", "--conf", CONF),
        ("tools/eval_states.py", "--iou", IOU),
        ("tools/eval_detector.py", "--imgsz", IMGSZ),
        ("tools/eval_detector.py", "--conf", CONF),
        ("tools/eval_detector.py", "--iou", IOU),
    ]
    for rel, flag, ours in checks:
        path = os.path.join(REPO, rel)
        if not os.path.exists(path):
            problems.append(f"{rel} not found, cannot verify {flag}")
            continue
        text = open(path, encoding="utf-8").read()
        # The default may be a numeric literal or a name resolved from dataset_format
        # (e.g. `--tau` uses default=TAU). Read the value the parser actually uses.
        theirs = _argparse_default(path, flag)
        if theirs is None:
            problems.append(f"{rel}: could not read the default of {flag}")
            continue
        if abs(theirs - float(ours)) > 1e-12:
            problems.append(f"{rel} {flag}: eval default {theirs} != app constant {ours}")
    return problems


def _argparse_default(script_path: str, flag: str) -> float | None:
    """Return the effective default of one argparse flag of a tools/ script.

    Importing the module is avoided on purpose: these scripts pull in heavy
    dependencies. Instead the file is executed with a stub `__name__` so only the
    argparse block runs, which is enough because every relevant flag declares an
    explicit `default=`.
    """
    import re
    import types
    src = open(script_path, encoding="utf-8").read()
    m = re.search(r'add_argument\(\s*"' + re.escape(flag) + r'"[^)]*?default=([^,)]+)', src, re.S)
    if not m:
        return None
    expr = m.group(1).strip()
    try:
        return float(expr)
    except ValueError:
        pass
    # a name such as TAU -> resolve it against dataset_format
    try:
        import dataset_format as df
        val = getattr(df, expr, None)
        return float(val) if val is not None else None
    except Exception:                                  # noqa: BLE001
        return None


class Detector:
    """Thin wrapper around the ultralytics model, loaded once at startup."""

    def __init__(self, model_path: str, device: str | None = None) -> None:
        from ultralytics import YOLO
        self.model_path = model_path
        self.device = device
        self.model = YOLO(model_path)
        names = self.model.model.names if hasattr(self.model.model, "names") else self.model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        self.idx_to_cls = {}
        for idx, name in names.items():
            nm = str(name).strip().lower()
            if nm in CLASSES:
                self.idx_to_cls[int(idx)] = nm

    def predict(self, images: list) -> list[list[dict]]:
        """Run inference on PIL images -> per image a list of {cls, conf, bbox}."""
        results = self.model.predict(source=images, imgsz=IMGSZ, conf=CONF, iou=IOU,
                                     max_det=100, device=self.device, verbose=False)
        out = []
        for r in results:
            items = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                clss = r.boxes.cls.cpu().numpy()
                for b, c, k in zip(xyxy, confs, clss):
                    tgt = self.idx_to_cls.get(int(k))
                    if not tgt:
                        continue
                    items.append({"cls": tgt, "conf": float(c),
                                  "bbox": [float(v) for v in b]})
            out.append(items)
        return out


def build_app(model_path: str, device: str | None = None):
    """Create the FastAPI app. The model is loaded eagerly so the first request is fast."""
    from fastapi import FastAPI, File, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from PIL import Image

    # `from __future__ import annotations` turns every annotation into a string, so
    # FastAPI resolves them with the module globals. Names imported inside this function
    # are invisible there and the route fails at request time with
    # "TypeAdapter[...] is not fully defined". Publish them into the module namespace.
    globals()["UploadFile"] = UploadFile
    globals()["File"] = File

    problems = _check_params_match_eval()
    if problems:
        raise SystemExit("refusing to start: app parameters differ from the evaluation:\n  "
                         + "\n  ".join(problems))

    if not os.path.exists(model_path):
        raise SystemExit(f"model weights not found: {model_path}")

    detector = Detector(model_path, device)
    app = FastAPI(title="DeskCheck", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "model_loaded": True, "model_path": model_path}

    @app.get("/api/config")
    def config() -> dict:
        return {
            "model_path": os.path.relpath(model_path, REPO),
            "model_size_bytes": os.path.getsize(model_path),
            "app_conf": APP_CONF,
            "tau": TAU,
            "imgsz": IMGSZ,
            "conf": CONF,
            "iou": IOU,
            "classes": [{"id": c, "name": c, "name_cn": CLASS_CN[c]} for c in CLASSES],
            "statuses": STATUSES,
            "params_match_eval": True,
        }

    @app.post("/api/analyze")
    async def analyze(before: UploadFile = File(...), after: UploadFile = File(...)) -> dict:
        images = []
        for upload in (before, after):
            name = upload.filename or ""
            if not name.lower().endswith(ALLOWED_SUFFIX):
                raise HTTPException(400, f"unsupported image type: {name!r}")
            raw = await upload.read()
            if not raw:
                raise HTTPException(400, f"empty upload: {name!r}")
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name!r} is larger than "
                                         f"{MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
            try:
                images.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            except Exception as exc:                      # noqa: BLE001
                raise HTTPException(400, f"cannot decode {name!r}: {exc}") from exc

        t0 = time.perf_counter()
        preds = detector.predict(images)
        infer_sec = time.perf_counter() - t0

        # Build the minimal pair structure predict_events() expects. `abs_before` /
        # `abs_after` are only used as dictionary keys and for image_size(), which we
        # replace by passing the sizes through a tiny shim below.
        sizes = [im.size for im in images]
        pair = {"pair_id": "upload", "group": "upload", "split": "upload"}

        import eval_states as es
        real_image_size = es.image_size

        def _fake_image_size(path: str):
            return sizes[0] if path == "before" else sizes[1]

        es.image_size = _fake_image_size
        try:
            pred_events = predict_events(
                [{"pair_id": "upload", "group": "upload", "split": "upload",
                  "abs_before": "before", "abs_after": "after"}],
                {"before": preds[0], "after": preds[1]},
                APP_CONF, TAU,
            )
        finally:
            es.image_size = real_image_size

        events = []
        for cls in CLASSES:
            ev = pred_events.get(("upload", cls))
            if ev is None:
                continue
            events.append({
                "class": cls,
                "class_cn": CLASS_CN[cls],
                "status": ev["status"],
                "d": ev["d"],
                "px": ev["px"],
                "conf_before": ev["conf_before"],
                "conf_after": ev["conf_after"],
                "bbox_before": ev["bbox_before"],
                "bbox_after": ev["bbox_after"],
            })

        return {
            "events": events,
            "detections": {
                "before": preds[0],
                "after": preds[1],
            },
            "image_size": {"before": list(sizes[0]), "after": list(sizes[1])},
            "timing": {"inference_sec": round(infer_sec, 3)},
            "config": {"app_conf": APP_CONF, "tau": TAU, "imgsz": IMGSZ},
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import uvicorn
    app = build_app(args.model, args.device)
    print(f"DeskCheck backend on http://{args.host}:{args.port}")
    print(f"  model     : {os.path.relpath(args.model, REPO)}")
    print(f"  app_conf  : {APP_CONF}   tau: {TAU}   imgsz: {IMGSZ}")
    print(f"  conf      : {CONF}   iou: {IOU}")
    print("  parameters verified against tools/eval_states.py and tools/eval_detector.py")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
