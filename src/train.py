import os
import pickle
import boto3
import pandas as pd
import numpy as np

from dotenv import load_dotenv

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


num_cols = [
    'latitude', 'longitude', 'accommodates',
    'bathrooms', 'bedrooms', 'beds', 'minimum_nights'
]

cat_cols = [
    'neighbourhood_cleansed', 'property_type', 'room_type'
]

features = num_cols + cat_cols


# загрузка данных из s3
def load_data():
    load_dotenv()

    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL'),
        aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
        aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY'),
        region_name='ru-central1'
    )

    response = s3.get_object(
        Bucket=os.getenv('S3_BUCKET'),
        Key=os.getenv('S3_KEY')
    )

    df = pd.read_csv(response['Body'])
    df = df.drop_duplicates().reset_index(drop=True)

    return df


# разделение данных по датам
def split_data(df):
    train = df[df['snapshot_date'] == '2026-03-21']
    val = df[df['snapshot_date'] == '2026-06-19']
    test = df[df['snapshot_date'] == '2026-09-17']

    return train, val, test


# создание pipeline
def create_pipeline():
    preprocessor = ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False
        ), cat_cols)
    ])

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return pipeline


# расчет метрик
def evaluate(y_true, y_pred):
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred)
    }


# сохранение модели
def save_model(pipeline, path):
    with open(path, 'wb') as file:
        pickle.dump(pipeline, file)


def main():
    df = load_data()
    train, val, test = split_data(df)

    X_train = train[features]
    y_train = train['price']

    X_val = val[features]
    y_val = val['price']

    X_test = test[features]
    y_test = test['price']

    # обучение модели
    pipeline = create_pipeline()
    pipeline.fit(X_train, y_train)

    # получение предсказаний
    y_val_pred = pipeline.predict(X_val)
    y_test_pred = pipeline.predict(X_test)

    # оценка качества
    metrics = pd.DataFrame({
        'validation': evaluate(y_val, y_val_pred),
        'test': evaluate(y_test, y_test_pred)
    })

    print(metrics.round(3))

    # сохранение pipeline
    os.makedirs('artifacts', exist_ok=True)
    save_model(pipeline, 'artifacts/model.pkl')

    print('модель сохранена в artifacts/model.pkl')


if __name__ == '__main__':
    main()