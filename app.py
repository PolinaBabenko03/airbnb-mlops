import numpy as np
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.train import evaluate


st.set_page_config(
    page_title='Airbnb Price Monitoring',
    layout='wide'
)

st.title('Мониторинг предсказаний Airbnb')

st.write(
    'Сравнение предсказаний стоимости жилья '
    'на базовой и новой выборках.'
)


# загрузка файлов
st.header('Загрузка данных')

col1, col2 = st.columns(2)

with col1:
    baseline_file = st.file_uploader(
        'Базовая выборка',
        type='csv',
        key='baseline'
    )

with col2:
    new_file = st.file_uploader(
        'Новая выборка',
        type='csv',
        key='new'
    )

if baseline_file is None or new_file is None:
    st.info('Загрузите оба CSV-файла')
    st.stop()

baseline = pd.read_csv(baseline_file)
new = pd.read_csv(new_file)


# проверка данных
for df in [baseline, new]:
    if 'predicted_price' not in df.columns:
        st.error('В CSV отсутствует столбец predicted_price')
        st.stop()

    if df.empty:
        st.error('CSV-файл не содержит данных')
        st.stop()

    if not pd.api.types.is_numeric_dtype(df['predicted_price']):
        st.error('Предсказания должны быть числовыми')
        st.stop()

    if df['predicted_price'].isna().any():
        st.error('В предсказаниях присутствуют пропуски')
        st.stop()


# основные показатели
st.header('Основные показатели')

baseline_mean = baseline['predicted_price'].mean()
new_mean = new['predicted_price'].mean()

col1, col2, col3 = st.columns(3)

col1.metric(
    'Объектов в базовой выборке',
    len(baseline)
)

col2.metric(
    'Объектов в новой выборке',
    len(new),
    delta=len(new) - len(baseline),
    delta_color='off'
)

col3.metric(
    'Средняя предсказанная цена',
    round(new_mean, 2),
    delta=round(new_mean - baseline_mean, 2),
    delta_color='off'
)


# статистики предсказаний
st.header('Сравнение статистик')

stats = pd.DataFrame({
    'Базовая выборка': baseline['predicted_price'].describe(),
    'Новая выборка': new['predicted_price'].describe()
})

st.dataframe(stats.round(2))


# визуализация распределений
st.header('Распределение предсказаний')

log_scale = st.checkbox('Логарифмический масштаб', value=True)

col1, col2 = st.columns(2)

with col1:
    st.subheader('Гистограмма')

    fig, ax = plt.subplots()

    min_price = min(
        baseline['predicted_price'].min(),
        new['predicted_price'].min()
    )

    max_price = max(
        baseline['predicted_price'].max(),
        new['predicted_price'].max()
    )

    if log_scale and min_price > 0:
        bins = np.geomspace(min_price, max_price, 50)
        ax.set_xscale('log')
    else:
        bins = 50

    ax.hist(
        [baseline['predicted_price'], new['predicted_price']],
        bins=bins,
        alpha=0.6,
        density=True,
        label=['Базовая', 'Новая']
    )

    ax.set_xlabel('Предсказанная цена')
    ax.set_ylabel('Плотность')
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

with col2:
    st.subheader('Диаграмма размаха')

    fig, ax = plt.subplots()

    ax.boxplot([
        baseline['predicted_price'],
        new['predicted_price']
    ])

    if log_scale and min_price > 0:
        ax.set_yscale('log')

    ax.set_xticks([1, 2], ['Базовая', 'Новая'])
    ax.set_ylabel('Предсказанная цена')

    st.pyplot(fig)
    plt.close(fig)

# сравнение качества модели
st.header('Метрики качества модели')

if 'actual_price' in baseline.columns and 'actual_price' in new.columns:

    baseline_metrics = evaluate(
        baseline['actual_price'],
        baseline['predicted_price']
    )

    new_metrics = evaluate(
        new['actual_price'],
        new['predicted_price']
    )

    metrics = pd.DataFrame({
        'Базовая выборка': baseline_metrics,
        'Новая выборка': new_metrics
    })

    metrics['Изменение'] = (
        metrics['Новая выборка'] -
        metrics['Базовая выборка']
    )

    st.dataframe(metrics.round(3))

else:
    st.info('Для расчета метрик необходим столбец actual_price')