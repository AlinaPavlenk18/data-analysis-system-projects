import pytest

from api.data_store import ScopeNotFoundError
from api.model_service import DataValidationError, ModelNotReadyError, ModelService


def test_forecast_before_train_raises(service):
    with pytest.raises(ModelNotReadyError):
        service.forecast(1, "BEVERAGES")


def test_train_forecast_and_reload(service):
    meta = service.train(1, "BEVERAGES", 28)
    assert set(meta["metrics"]) == {"naive", "base", "hybrid"}
    assert meta["metrics"]["hybrid"]["wape"] < 25
    f = service.forecast(1, "BEVERAGES", 14)
    assert len(f["forecast"]) == 14 and all(p["lower"] <= p["hybrid"] <= p["upper"] for p in f["forecast"])
    fresh = ModelService(service.data, service.model_dir)
    assert fresh.forecast(1, "BEVERAGES", 14)["total"] == pytest.approx(f["total"])


def test_promo_multiplier_changes_forecast(service):
    service.train(None, None, 28)
    low = service.forecast(None, None, 7, 0.0)["total"]
    high = service.forecast(None, None, 7, 3.0)["total"]
    assert high != low


def test_validation_and_unknown_scope(service):
    with pytest.raises(ScopeNotFoundError):
        service.train(999, None)
    with pytest.raises(DataValidationError):
        service.train(1, "BEVERAGES", 120 + 500)


def test_retrain_all_logs_history(service):
    service.train(1, "DAIRY", 28)
    assert service.retrain_all()[0]["ok"] and len(service.history()) == 2
