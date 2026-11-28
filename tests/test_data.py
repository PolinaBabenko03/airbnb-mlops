import io
import pandas as pd

from src.train import load_data, split_data, features


# проверка загрузки и подготовки данных
def test_load_data(sample_data, monkeypatch):
    df = pd.concat(
        [sample_data, sample_data.iloc[[0]]],
        ignore_index=True
    )

    csv_data = df.to_csv(index=False).encode('utf-8')

    # подмена s3
    class MockS3:
        def get_object(self, **kwargs):
            return {'Body': io.BytesIO(csv_data)}

    monkeypatch.setattr(
        'src.train.boto3.client',
        lambda *args, **kwargs: MockS3()
    )

    result = load_data()

    assert len(result) == 6
    assert result.duplicated().sum() == 0
    assert all(col in result.columns for col in features)
    assert pd.api.types.is_numeric_dtype(result['price'])


# проверка разделения данных
def test_split_data(sample_data):
    train, val, test = split_data(sample_data)

    assert len(train) == 4
    assert len(val) == 1
    assert len(test) == 1

    assert train['snapshot_date'].eq('2026-03-21').all()
    assert val['snapshot_date'].eq('2026-06-19').all()
    assert test['snapshot_date'].eq('2026-09-17').all()