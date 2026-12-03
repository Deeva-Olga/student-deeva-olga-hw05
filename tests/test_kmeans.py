"""
Автоматические тесты для распределенного K-Means.
8 групп проверок согласно заданию.
"""
import sys
import os
import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, DoubleType, LongType

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from kmeans import (
    kmeans_spark, kmeans_local, assign_point,
    compute_partial_aggregates, merge_aggregates,
    recompute_centers, compute_wcss, compute_center_shift,
    init_random
)

FEATURE_COLS = ['monthly_charge', 'total_minutes', 'data_usage_gb',
                'num_calls', 'num_sms', 'customer_service_calls',
                'tenure_months', 'num_complaints']

def make_spark_df(spark, data, feature_cols=FEATURE_COLS):
    """Создаёт Spark DataFrame из numpy array."""
    pdf = pd.DataFrame(data, columns=feature_cols)
    pdf['customer_id'] = np.arange(len(pdf))
    df = spark.createDataFrame(pdf)
    return df

# ============================================================
# ТЕСТ 1: Один очевидный кластер
# ============================================================
def test_one_obvious_cluster(spark):
    """Все точки в одном кластере → WCSS должен быть минимальным."""
    rng = np.random.RandomState(1)
    data = rng.normal(0, 0.1, size=(500, 8))  # все точки близки к нулю
    df = make_spark_df(spark, data)
    
    centers, history, assignments = kmeans_spark(df, k=1, max_iter=20, tol=1e-4, seed=42)
    
    assert len(centers) == 1
    assert len(centers[0]) == 8
    assert history[-1]['WCSS'] < 50  # близкие точки → маленький WCSS
    # Все точки должны быть в кластере 0
    labels = assignments.select('cluster_id').toPandas()['cluster_id'].unique()
    assert list(labels) == [0]

# ============================================================
# ТЕСТ 2: Два хорошо разделенных кластера
# ============================================================
def test_two_separated_clusters(spark):
    """Далекие кластеры → алгоритм должен их корректно разделить."""
    rng = np.random.RandomState(2)
    c1 = rng.normal(10, 0.5, size=(300, 8))
    c2 = rng.normal(-10, 0.5, size=(300, 8))
    data = np.vstack([c1, c2])
    df = make_spark_df(spark, data)
    
    centers, history, assignments = kmeans_spark(df, k=2, max_iter=50, tol=1e-4, seed=42)
    
    labels = assignments.orderBy('customer_id').select('cluster_id').toPandas()['cluster_id'].values
    # Первая половина (0-299) должна быть в одном кластере, вторая (300-599) — в другом
    assert len(set(labels[:300])) == 1
    assert len(set(labels[300:])) == 1
    assert labels[0] != labels[300]

# ============================================================
# ТЕСТ 3: Одинаковые точки
# ============================================================
def test_identical_points(spark):
    """Все точки одинаковые → WCSS должен быть 0, центры совпадают с точкой."""
    data = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], (200, 1))
    df = make_spark_df(spark, data)
    
    centers, history, assignments = kmeans_spark(df, k=2, max_iter=20, tol=1e-4, seed=42)
    
    # WCSS должен быть ~0 (все точки = центры)
    assert history[-1]['WCSS'] < 1e-6
    # Хотя бы один центр должен совпасть с точкой данных (второй может остаться пустым и случайным)
    target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    min_dist = min(np.sqrt(np.sum((np.array(c) - np.array(target))**2)) for c in centers)
    assert min_dist < 1e-6, f"Ни один центр не совпал с целевой точкой. Центры: {centers}"
    # И WCSS должен быть ~0, так как все точки идентичны и назначены в один кластер
    assert history[-1]['WCSS'] < 1e-6

# ============================================================
# ТЕСТ 4: Пустой вход
# ============================================================
def test_empty_input(spark):
    """Пустой DataFrame → должен быть понятный отказ или пустой результат."""
    schema = StructType([
        StructField('customer_id', LongType()),
        *[StructField(c, DoubleType()) for c in FEATURE_COLS]
    ])
    df = spark.createDataFrame([], schema)
    
    # Либо бросает исключение, либо возвращает пустые центры
    try:
        centers, history, assignments = kmeans_spark(df, k=2, max_iter=5, tol=1e-4, seed=42)
        # Если не бросил — centers должны быть пустыми или нулевыми
        assert len(centers) == 2  # пустые кластеры → случайные центры
        assert history[-1]['WCSS'] == 0.0
    except Exception as e:
        # Допустимо бросить понятную ошибку
        assert 'count' in str(e).lower() or 'empty' in str(e).lower() or 'zero' in str(e).lower()

# ============================================================
# ТЕСТ 5: Кластер без назначенных точек (пустой кластер)
# ============================================================
def test_empty_cluster_handling(spark):
    """Ситуация, где один центр так далеко, что к нему никто не присвоится."""
    rng = np.random.RandomState(5)
    data = rng.normal(0, 1, size=(300, 8))  # все точки вокруг нуля
    
    # Создаём RDD с centers вручную: 2 центра — один близко, другой далеко
    from pyspark.sql import SparkSession
    rdd = spark.createDataFrame(data.tolist(), schema=StructType(
        [StructField(f, DoubleType()) for f in FEATURE_COLS]
    )).rdd.map(lambda row: (0, list(row)))
    
    # Centers: первый близко к данным, второй очень далеко
    centers = [[0.0]*8, [1000.0]*8]
    bc = spark.sparkContext.broadcast(centers)
    
    # Назначаем все точки к первому центру
    assigned = rdd.map(lambda x: assign_point((x[0], x[1]), bc.value))
    partial = compute_partial_aggregates(assigned, bc, k=2, n_features=8)
    aggregates = merge_aggregates(partial, k=2, n_features=8)
    
    # Второй кластер должен быть пустым (count=0)
    assert aggregates[1][0] == 0
    
    # После пересчета пустой кластер должен получить новый центр (не nan)
    new_centers = recompute_centers(aggregates, k=2, n_features=8, seed=42)
    assert not any(np.isnan(c) for c in new_centers[0])
    assert not any(np.isnan(c) for c in new_centers[1])
    
    bc.unpersist()

# ============================================================
# ТЕСТ 6: NaN или бесконечное значение
# ============================================================
def test_nan_inf_handling(spark):
    """Проверка, что pipeline не ломается на NaN/Inf (данные должны быть очищены заранее)."""
    rng = np.random.RandomState(6)
    data = rng.normal(0, 1, size=(200, 8))
    # Добавляем NaN и Inf
    data[0, 0] = np.nan
    data[1, 1] = np.inf
    data[2, 2] = -np.inf
    
    df = make_spark_df(spark, data)
    
    # Фильтрация как в prepare_data
    from pyspark.sql.functions import isnan, when, col
    for c in FEATURE_COLS:
        df = df.withColumn(c, when(
            isnan(col(c)) | (col(c) == float('inf')) | (col(c) == float('-inf')),
            None
        ).otherwise(col(c)))
    df = df.na.drop(subset=FEATURE_COLS)
    
    # После очистки должно остаться 197 строк
    assert df.count() == 197
    
    # K-Means должен запуститься без ошибок
    centers, history, assignments = kmeans_spark(df, k=2, max_iter=20, tol=1e-4, seed=42)
    assert history[-1]['WCSS'] >= 0
    assert not any(np.isnan(c) for center in centers for c in center)

# ============================================================
# ТЕСТ 7: Совпадение локального и распределенного результата
# ============================================================
def test_local_vs_distributed(spark):
    """На малом наборе (1000 точек) результаты должны совпадать."""
    rng = np.random.RandomState(7)
    data = np.vstack([
        rng.normal(5, 1, size=(500, 8)),
        rng.normal(-5, 1, size=(500, 8))
    ])
    
    # Распределенный
    df = make_spark_df(spark, data)
    centers_dist, history_dist, assignments_dist = kmeans_spark(
        df, k=2, max_iter=50, tol=1e-4, seed=42, init_method='random'
    )
    
    # Локальный (numpy) — с той же инициализацией
    # Извлекаем начальные центры, чтобы сравнить корректно
    # Для чистоты эксперимента: используем те же начальные центры
    centers_local, labels_local, wcss_local = kmeans_local(data, k=2, max_iter=50, tol=1e-4, seed=42)
    
    # WCSS должен совпадать (с численным допуском)
    wcss_dist = history_dist[-1]['WCSS']
    assert abs(wcss_dist - wcss_local) / max(wcss_local, 1e-6) < 0.05, \
        f"WCSS различаются: dist={wcss_dist:.2f}, local={wcss_local:.2f}"
    
    # Центры должны быть близки (возможно, с перестановкой)
    # Проверяем, что каждый локальный центр имеет близкий распределенный
    for lc in centers_local:
        min_dist = min(np.sqrt(np.sum((lc - dc)**2)) for dc in centers_dist)
        assert min_dist < 0.5, f"Центр {lc} не имеет близкого распределенного центра"

# ============================================================
# ТЕСТ 8: Воспроизводимость при одном seed
# ============================================================
def test_reproducibility(spark):
    """Два запуска с одним seed дают одинаковые результаты."""
    rng = np.random.RandomState(8)
    data = rng.normal(0, 1, size=(500, 8))
    df = make_spark_df(spark, data)
    
    centers1, history1, _ = kmeans_spark(df, k=3, max_iter=20, tol=1e-4, seed=123)
    centers2, history2, _ = kmeans_spark(df, k=3, max_iter=20, tol=1e-4, seed=123)
    
    # WCSS должен быть идентичен
    assert history1[-1]['WCSS'] == history2[-1]['WCSS']
    assert len(history1) == len(history2)
    
    # Центры должны быть идентичны
    for c1, c2 in zip(centers1, centers2):
        assert np.allclose(c1, c2, atol=1e-10)
    
    # Разные seed → разные результаты (но не обязательно)
    centers3, history3, _ = kmeans_spark(df, k=3, max_iter=20, tol=1e-4, seed=999)
    # WCSS может быть близок, но не обязан различаться
    # Главное — что один seed даёт стабильный результат
    assert history3[-1]['WCSS'] >= 0
