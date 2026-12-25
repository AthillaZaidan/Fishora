import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from apps.common.image import validate_image_bytes
from apps.contracts import CVPredictionEnvelope, ImageValidationError
from apps.cv_service.config import CVSettings
from apps.cv_service.runtime import ClassifierProtocol, load_classifier

logger = logging.getLogger(__name__)


def _configure_app_logging() -> None:
    """Emit apps.* INFO logs (e.g. CV worker lifecycle) under Uvicorn without interfering with pytest caplog."""
    apps_logger = logging.getLogger("apps")
    if apps_logger.level == logging.NOTSET:
        apps_logger.setLevel(logging.INFO)
    if not apps_logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s: %(name)s: %(message)s"))
        apps_logger.addHandler(handler)
        apps_logger.propagate = False


def create_cv_app(settings: CVSettings | None = None, classifier: ClassifierProtocol | None = None) -> FastAPI:
    settings = settings or CVSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _configure_app_logging()
        if app.state.settings.warmup:
            _ensure_classifier(app)
        yield
        current = app.state.classifier
        closer = getattr(current, "close", None)
        if callable(closer):
            closer()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.classifier = classifier
    app.state.classifier_lock = threading.Lock()

    @app.get("/health")
    async def health():
        current = app.state.classifier
        worker_running = bool(getattr(current, "is_running", current is not None))
        return {
            "status": "ok",
            "model_version": app.state.settings.model_version,
            "worker_running": worker_running,
        }

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        try:
            image = validate_image_bytes(await file.read(), file.content_type, app.state.settings.max_image_bytes)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message)

        def run_infer() -> dict[str, object]:
            try:
                return _ensure_classifier(app).predict(image, top_k=3)
            except RuntimeError as exc:
                # A GPU can fail mid-session ("CUDA error: unknown error" on a laptop
                # after hours of use) and every later call fails the same way. Reload
                # on the CPU (about a second per photo) rather than refusing photos.
                if "cuda" not in str(exc).lower() or app.state.settings.device == "cpu":
                    raise
                logger.exception("GPU inference failed; reloading the classifier on the CPU")
                with app.state.classifier_lock:
                    if app.state.settings.device != "cpu":
                        app.state.settings = app.state.settings.model_copy(update={"device": "cpu"})
                        previous = app.state.classifier
                        app.state.classifier = None
                        closer = getattr(previous, "close", None)
                        if callable(closer):
                            closer()
                return _ensure_classifier(app).predict(image, top_k=3)

        # Run in a worker thread so /health stays responsive during cold starts.
        result = await run_in_threadpool(run_infer)
        result["model_version"] = app.state.settings.model_version
        return CVPredictionEnvelope(**result)

    return app


def _ensure_classifier(app: FastAPI) -> ClassifierProtocol:
    # Loaded at most once per process: injected in tests, otherwise in-process
    # or backed by an idle-exiting child worker when idle_worker_seconds > 0.
    if app.state.classifier is not None:
        return app.state.classifier
    lock = getattr(app.state, "classifier_lock", None)
    if lock is None:
        lock = threading.Lock()
        app.state.classifier_lock = lock
    with lock:
        if app.state.classifier is None:
            settings: CVSettings = app.state.settings
            if settings.idle_worker_seconds > 0:
                from apps.cv_service.worker_client import IdleWorkerClassifier

                app.state.classifier = IdleWorkerClassifier(
                    export_dir=settings.export_dir,
                    device=settings.device,
                    idle_seconds=settings.idle_worker_seconds,
                    request_timeout=settings.worker_timeout_seconds,
                )
            else:
                app.state.classifier = load_classifier(settings.export_dir, settings.device)
    return app.state.classifier


_app = None


def __getattr__(name: str):
    # ponytail: lazy module-level app; importing this module never needs env vars or GPU artifacts
    if name == "app":
        global _app
        if _app is None:
            _app = create_cv_app()
        return _app
    raise AttributeError(name)
