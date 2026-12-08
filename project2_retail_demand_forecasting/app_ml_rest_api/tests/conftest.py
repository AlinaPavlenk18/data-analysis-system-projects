import pytest
from fastapi.testclient import TestClient

from api.data_store import DataStore
from api.demo_data import generate_demo
from api.main import create_app
from api.model_service import ModelService


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("favorita")
    generate_demo(d, n_stores=3)
    return d


@pytest.fixture()
def service(demo_dir, tmp_path):
    return ModelService(DataStore(demo_dir), tmp_path / "models")


@pytest.fixture()
def client(service):
    with TestClient(create_app(service)) as c:
        yield c
