import numpy as np

from src.train import features


# проверка предобработки
def test_preprocessing(sample_data, trained_pipeline):
    X = sample_data[features]

    preprocessor = trained_pipeline.named_steps['preprocessor']
    transformed = preprocessor.transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


# проверка предсказаний
def test_pipeline_predict(sample_data, trained_pipeline):
    X = sample_data[features]

    predictions = trained_pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


# проверка неизвестной категории
def test_unknown_category(sample_data, trained_pipeline):
    X = sample_data[features].iloc[[0]].copy()

    X['neighbourhood_cleansed'] = 'Unknown'

    predictions = trained_pipeline.predict(X)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()