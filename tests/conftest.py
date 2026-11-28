import pytest
import pandas as pd
import numpy as np

from src.train import create_pipeline, features


# тестовые данные
@pytest.fixture
def sample_data():
    return pd.DataFrame({
        'listing_id': [1, 2, 3, 4, 5, 6],
        'snapshot_date': [
            '2026-03-21',
            '2026-03-21',
            '2026-03-21',
            '2026-03-21',
            '2026-06-19',
            '2026-09-17'
        ],
        'latitude': [40.73, 40.75, 40.71, 40.72, 40.74, 40.76],
        'longitude': [-73.99, -73.98, -74.01, -73.97, -73.96, -73.95],
        'accommodates': [2, 4, 2, 3, 2, 4],
        'bathrooms': [1, 2, 1, 1, 1, 2],
        'bedrooms': [1, 2, np.nan, 1, 1, 2],
        'beds': [1, 2, 1, np.nan, 1, 2],
        'minimum_nights': [2, 3, 1, 2, 2, 3],
        'neighbourhood_cleansed': [
            'Chelsea', 'Harlem', 'Chelsea',
            'Harlem', 'Chelsea', 'Harlem'
        ],
        'property_type': ['Entire rental unit'] * 6,
        'room_type': [
            'Entire home/apt',
            'Entire home/apt',
            'Private room',
            'Private room',
            'Entire home/apt',
            'Entire home/apt'
        ],
        'price': [120, 200, 90, 110, 130, 210]
    })


# обученный pipeline
@pytest.fixture
def trained_pipeline(sample_data):
    train = sample_data[
        sample_data['snapshot_date'] == '2026-03-21'
    ]

    pipeline = create_pipeline()
    pipeline.set_params(model__n_estimators=5, model__n_jobs=1)

    pipeline.fit(train[features], train['price'])

    return pipeline