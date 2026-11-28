import pytest

from fastapi.testclient import TestClient

from src.api import app
from src.train import features, save_model


# подготовка тестового api
@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    artifacts = tmp_path / 'artifacts'
    artifacts.mkdir()

    save_model(trained_pipeline, artifacts / 'model.pkl')

    monkeypatch.chdir(tmp_path)

    with TestClient(app) as client:
        yield client


# проверка корректного запроса
def test_predict(client, sample_data, trained_pipeline):
    X = sample_data[features].iloc[[0]]
    data = X.iloc[0].to_dict()

    response = client.post('/predict', json=data)

    assert response.status_code == 200

    result = response.json()

    assert 'predicted_price' in result
    assert isinstance(result['predicted_price'], float)

    expected = trained_pipeline.predict(X)[0]

    assert result['predicted_price'] == pytest.approx(expected)


# проверка некорректного запроса
def test_predict_invalid(client):
    response = client.post('/predict', json={})

    assert response.status_code == 422


# проверка доступности api
def test_health(client):
    response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}