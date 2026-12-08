"""FastAPI application: data exploration, training, forecasting, scheduled retraining."""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import config
from .data_store import DataNotFoundError, DataStore, ScopeNotFoundError
from .model_service import DataValidationError, ModelNotReadyError, ModelService
from .schemas import (ForecastRequest, ForecastResponse, HealthResponse, ModelInfoResponse,
                      TrainRequest, TrainResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")


def get_service(request: Request) -> ModelService:
    """Dependency: the service lives on app.state (no module-level globals)."""
    return request.app.state.service


def create_app(service: ModelService | None = None, auto_retrain_hours: float | None = None) -> FastAPI:
    """Application factory; a service can be injected (used by tests)."""
    hours = config.AUTO_RETRAIN_HOURS if auto_retrain_hours is None else auto_retrain_hours

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or ModelService(DataStore(config.DATA_DIR))
        logger.info("API startup; trained scopes=%d; auto-retrain every %sh",
                    len(app.state.service.models()), hours)
        task = None
        if hours > 0:
            async def loop():
                while True:
                    await asyncio.sleep(hours * 3600)
                    logger.info("Scheduled retraining started")
                    await run_in_threadpool(app.state.service.retrain_all, "auto")
            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="Retail Demand Forecasting API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    for exc, code in ((ModelNotReadyError, 409), (DataValidationError, 422),
                      (DataNotFoundError, 404), (ScopeNotFoundError, 404)):
        def make(c):
            async def handler(_: Request, e: Exception):
                return JSONResponse(status_code=c, content={"detail": str(e)})
            return handler
        app.add_exception_handler(exc, make(code))

    @app.get("/health", response_model=HealthResponse)
    def health(svc: ModelService = Depends(get_service)):
        n = len(svc.models())
        return HealthResponse(status="ok", data_available=svc.data.available, models_trained=n, model_loaded=n > 0)

    @app.get("/data/summary")
    def data_summary(svc: ModelService = Depends(get_service)):
        return svc.data.summary()

    @app.get("/data/series")
    def data_series(store_nbr: int | None = None, family: str | None = None,
                    freq: str = Query("D", pattern="^[DWM]$"), svc: ModelService = Depends(get_service)):
        return svc.data.series(store_nbr, family, freq)

    @app.get("/data/seasonality")
    def data_seasonality(store_nbr: int | None = None, family: str | None = None,
                         svc: ModelService = Depends(get_service)):
        return svc.data.seasonality(store_nbr, family)

    @app.post("/train", response_model=TrainResponse)
    def train(body: TrainRequest, svc: ModelService = Depends(get_service)):
        return svc.train(body.store_nbr, body.family, body.test_days)

    @app.post("/forecast", response_model=ForecastResponse)
    def forecast(body: ForecastRequest, svc: ModelService = Depends(get_service)):
        return svc.forecast(body.store_nbr, body.family, body.horizon, body.promo_multiplier)

    @app.post("/retrain")
    def retrain(svc: ModelService = Depends(get_service)):
        return svc.retrain_all("manual-all")

    @app.get("/model/info", response_model=ModelInfoResponse)
    def model_info(svc: ModelService = Depends(get_service)):
        return {**svc.info(), "auto_retrain_hours": hours}

    return app


app = create_app()
