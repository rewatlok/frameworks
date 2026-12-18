# Свой фреймворк на NumPy

Модели написаны в `fw/`: линейный и квадратичный дискриминант, гребневая регрессия с ядром RBF, регрессия Хьюбера. sklearn не используется. Обучающая и тестовая части — 80/20, генератор с seed=1. Признаки нормируются по обучающей части.

## Классификация

[Balance Scale, UCI](https://archive.ics.uci.edu/dataset/12/balance+scale). Файл `data/balance-scale.data`: 625 весов, 4 признака (вес и плечо слева и справа), три класса — перевес влево (`L`), равновесие (`B`), перевес вправо (`R`). На тесте LDA: accuracy 0.872, macro-F1 0.608. QDA: accuracy 0.944, macro-F1 0.909.

## Регрессия

[Istanbul Stock Exchange, UCI](https://archive.ics.uci.edu/dataset/247/istanbul+stock+exchange). Файл `data/istanbul.csv`: 536 торговых дней. Цель — доходность индекса Стамбульской биржи в лирах (`ISE_TL`). Признаки — доходности SP, DAX, FTSE, NIKKEI, BOVESPA, EU и EM за тот же день. Перед обучением цель центрируется по среднему обучающей части. На тесте Kernel Ridge: MAE 0.00913, R² 0.330. Huber: MAE 0.00881, R² 0.418.

## Запуск

```
pip install -r requirements.txt
python classify.py
python regress.py
```

Метрики и рисунки пишутся в `out/`.
