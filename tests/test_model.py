import pickle
import numpy as np

from src.train import features, save_model


# проверка сохранения и загрузки модели
def test_save_load_model(sample_data, trained_pipeline, tmp_path):
    X = sample_data[features]

    # предсказания до сохранения
    predictions_before = trained_pipeline.predict(X)

    # сохранение pipeline
    model_path = tmp_path / 'model.pkl'
    save_model(trained_pipeline, model_path)

    assert model_path.exists()

    # загрузка pipeline
    with open(model_path, 'rb') as file:
        loaded_pipeline = pickle.load(file)

    # предсказания после загрузки
    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after
    )