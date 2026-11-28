import pickle
import os
import pandas as pd

from src.train import load_data, split_data, features


# сохранение предсказаний
def save_predictions(df, pipeline, path):
    predictions = pipeline.predict(df[features])

    result = pd.DataFrame({
        'listing_id': df['listing_id'],
        'snapshot_date': df['snapshot_date'],
        'actual_price': df['price'],
        'predicted_price': predictions
    })

    result.to_csv(path, index=False)

    print(path, result.shape)


def main():
    # загрузка данных
    df = load_data()
    train, val, test = split_data(df)

    # загрузка обученной модели
    with open('artifacts/model.pkl', 'rb') as file:
        pipeline = pickle.load(file)

    # сохранение предсказаний
    os.makedirs('artifacts', exist_ok=True)

    save_predictions(val, pipeline, 'artifacts/baseline.csv')
    save_predictions(test, pipeline, 'artifacts/new.csv')


if __name__ == '__main__':
    main()