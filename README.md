# ДЗ 5: Распределенный K-Means на PySpark

## Требования к окружению
- Python 3.12+
- PySpark 3.5.1
- pandas, numpy, scikit-learn, matplotlib, pytest, pyyaml
- Локальный режим Spark (`local[8]`) с 4GB RAM для драйвера

## Команды запуска

### 1. Генерация и подготовка данных

```bash
python src/generate_data.py
python src/prepare_data.py
```
*Результат:* `data/prepared.parquet`, `results/data_profile.json`, контрольная сумма в `data/control_checksum.txt`.

### 2. Запуск всех тестов (одной командой)
```bash
python -m pytest tests/test_kmeans.py -v
```
Результат: 8 passed (проверка корректности, границ, пустых кластеров, воспроизводимости).
3. Полный расчет (основной запуск + эксперименты)
```bash
python src/kmeans.py
python src/run_experiments.py
```
Результат: results/centers.json, results/history.csv, results/predictions.parquet, а также CSV-файлы с метриками экспериментов.
4. Остановка без удаления данных
Данные хранятся в data/ и results/. Для очистки кэша Spark можно удалить папку spark-warehouse/ (если создана), но сами данные останутся нетронутыми.
Ожидаемые выходные файлы
- results/data_profile.json – профиль подготовленных данных.
- results/history.csv – история итераций (iteration, WCSS, center_shift, elapsed_seconds).
- results/centers.json – финальные координаты центров.
- results/predictions.parquet – назначения кластеров для всех объектов.
- results/init_comparison.csv, elbow_curve.csv, silhouette_scores.csv – сырые измерения для отчета.
