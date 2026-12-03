"""
Распределенный K-Means на PySpark без MLlib.
Реализует полный цикл: инициализация, назначение, агрегация, пересчет центров.
"""
import json
import time
import csv
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.functions import col


def load_config():
    import yaml
    import os
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)


def init_random(df, k, seed, feature_cols):
    """Случайная инициализация: выбор k случайных точек из данных."""
    rng = np.random.RandomState(seed)
    n = df.count()
    indices = rng.choice(n, size=k, replace=False)
    
    pdf = df.select('customer_id', *feature_cols).toPandas()
    centers = pdf.iloc[indices][feature_cols].values.tolist()
    return centers


def init_kmeans_plus_plus(df, k, seed, feature_cols):
    """Инициализация k-means++."""
    rng = np.random.RandomState(seed)
    n = df.count()
    
    pdf = df.select('customer_id', *feature_cols).toPandas()
    data = pdf[feature_cols].values
    
    first_idx = rng.randint(0, n)
    centers = [data[first_idx].tolist()]
    
    for _ in range(1, k):
        dists = np.array([min(np.sum((x - c) ** 2) for c in centers) for x in data])
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centers.append(data[idx].tolist())
    
    return centers


def assign_point(point, centers):
    """Назначение точки ближайшему центру."""
    customer_id, features = point
    min_dist = float('inf')
    best_cluster = 0
    for i, center in enumerate(centers):
        dist = sum((f - c) ** 2 for f, c in zip(features, center))
        if dist < min_dist:
            min_dist = dist
            best_cluster = i
    return (customer_id, best_cluster, features)


def compute_partial_aggregates(rdd_with_assignments, centers_broadcast, k, n_features):
    """
    Локальное накопление для каждого кластера.
    Возвращает RDD с парами (cluster_id, (count, sum_vector, wcss)).
    """
    def accumulate_partition(partition):
        counts = [0] * k
        sums = [[0.0] * n_features for _ in range(k)]
        wcss = [0.0] * k
        
        centers = centers_broadcast.value
        
        for customer_id, cluster_id, features in partition:
            counts[cluster_id] += 1
            for j in range(n_features):
                sums[cluster_id][j] += features[j]
            dist_sq = sum((f - c) ** 2 for f, c in zip(features, centers[cluster_id]))
            wcss[cluster_id] += dist_sq
        
        for i in range(k):
            yield (i, (counts[i], sums[i], wcss[i]))
    
    return rdd_with_assignments.mapPartitions(accumulate_partition)


def merge_aggregates(partial_rdd, k, n_features):
    """
    Объединение частичных состояний.
    partial_rdd: RDD с парами (cluster_id, (count, sum_vector, wcss))
    Возвращает список из k кортежей: (count, sum_vector, wcss).
    """
    def reduce_func(acc1, acc2):
        c1, s1, w1 = acc1
        c2, s2, w2 = acc2
        merged_count = c1 + c2
        merged_sum = [s1[j] + s2[j] for j in range(n_features)]
        merged_wcss = w1 + w2
        return (merged_count, merged_sum, merged_wcss)
    
    aggregated = partial_rdd.reduceByKey(reduce_func).collect()
    aggregated.sort(key=lambda x: x[0])
    
    result = []
    for cluster_id, agg in aggregated:
        result.append(agg)
    
    return result


def recompute_centers(aggregates, k, n_features, seed=42):
    """Пересчет центров как среднее по кластеру."""
    rng = np.random.RandomState(seed)
    new_centers = []
    
    for cluster_id, (count, sum_vec, wcss) in enumerate(aggregates):
        if count == 0:
            new_center = rng.uniform(-1, 1, n_features).tolist()
        else:
            new_center = [s / count for s in sum_vec]
        new_centers.append(new_center)
    
    return new_centers


def compute_wcss(aggregates):
    """Суммарный WCSS по всем кластерам."""
    return sum(wcss for (_, _, wcss) in aggregates)


def compute_center_shift(old_centers, new_centers):
    """Максимальное смещение центров."""
    max_shift = 0.0
    for old, new in zip(old_centers, new_centers):
        shift = np.sqrt(sum((o - n) ** 2 for o, n in zip(old, new)))
        if shift > max_shift:
            max_shift = shift
    return max_shift


def kmeans_spark(df, k, max_iter=100, tol=1e-4, seed=42, init_method='random'):
    """
    Полный цикл K-Means на PySpark.
    """
    if df.count() == 0:
        raise ValueError("Input dataset is empty. Cannot cluster zero points.")
    feature_cols = [c for c in df.columns if c != 'customer_id']
    n_features = len(feature_cols)
    
    rdd = df.rdd.map(lambda row: (row['customer_id'], [row[c] for c in feature_cols]))
    
    print(f"Инициализация ({init_method})...")
    if init_method == 'random':
        centers = init_random(df, k, seed, feature_cols)
    elif init_method == 'kmeans++':
        centers = init_kmeans_plus_plus(df, k, seed, feature_cols)
    else:
        raise ValueError(f"Неизвестный метод инициализации: {init_method}")
    
    history = []
    broadcast_centers = None
    n_total = rdd.count()
    
    for iteration in range(1, max_iter + 1):
        iter_start = time.time()
        
        if broadcast_centers is not None:
            broadcast_centers.unpersist()
        broadcast_centers = rdd.context.broadcast(centers)
        
        def assign_with_bcast(point):
            return assign_point(point, broadcast_centers.value)
        
        rdd_with_assignments = rdd.map(assign_with_bcast)
        
        partial_rdd = compute_partial_aggregates(rdd_with_assignments, broadcast_centers, k, n_features)
        
        aggregates = merge_aggregates(partial_rdd, k, n_features)
        
        total_count = sum(c for c, _, _ in aggregates)
        assert total_count == n_total, f"Сумма count ({total_count}) != число объектов ({n_total})"
        
        wcss = compute_wcss(aggregates)
        new_centers = recompute_centers(aggregates, k, n_features, seed + iteration)
        center_shift = compute_center_shift(centers, new_centers)
        
        elapsed = time.time() - iter_start
        
        history.append({
            'iteration': iteration,
            'WCSS': wcss,
            'center_shift': center_shift,
            'elapsed_seconds': elapsed
        })
        
        print(f"Итерация {iteration}: WCSS={wcss:.2f}, shift={center_shift:.6f}, time={elapsed:.2f}s")
        
        centers = new_centers
        if center_shift < tol:
            print(f"✅ Сходимость достигнута на итерации {iteration}")
            break
    
    broadcast_centers = rdd.context.broadcast(centers)
    
    def final_assign(point):
        customer_id, features = point
        min_dist = float('inf')
        best_cluster = 0
        for i, center in enumerate(broadcast_centers.value):
            dist = sum((f - c) ** 2 for f, c in zip(features, center))
            if dist < min_dist:
                min_dist = dist
                best_cluster = i
        return (customer_id, best_cluster)
    
    assignments_rdd = rdd.map(final_assign)
    assignments_df = assignments_rdd.toDF(['customer_id', 'cluster_id'])
    
    return centers, history, assignments_df


def main():
    config = load_config()
    
    spark = SparkSession.builder \
        .appName("DZ5_KMeans") \
        .master("local[8]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "16") \
        .getOrCreate()
    
    print("Чтение данных...")
    df = spark.read.parquet('data/prepared.parquet')
    
    k = 5
    max_iter = 50
    tol = 1e-4
    seed = 42
    
    print(f"\nЗапуск K-Means: k={k}, max_iter={max_iter}, tol={tol}, seed={seed}")
    
    centers, history, assignments_df = kmeans_spark(
        df, k, max_iter, tol, seed, init_method='random'
    )
    
    print("\nСохранение результатов...")
    
    with open('results/centers.json', 'w') as f:
        json.dump({'centers': centers, 'k': k}, f, indent=2)
    
    with open('results/history.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['iteration', 'WCSS', 'center_shift', 'elapsed_seconds'])
        writer.writeheader()
        writer.writerows(history)
    
    assignments_df.write.parquet('results/predictions.parquet', mode='overwrite')
    
    print(f"✅ Готово! Centers: results/centers.json, History: results/history.csv")
    
    spark.stop()


if __name__ == '__main__':
    main()

def kmeans_local(data, k, max_iter=100, tol=1e-4, seed=42):
    """
    Локальный K-Means на numpy для сравнения с распределенной версией.
    data: numpy array shape (n, d)
    """
    rng = np.random.RandomState(seed)
    n_samples = data.shape[0]
    centers = data[rng.choice(n_samples, k, replace=False)].copy()
    
    for _ in range(max_iter):
        dists = np.array([[np.sum((x - c) ** 2) for c in centers] for x in data])
        labels = np.argmin(dists, axis=1)
        
        new_centers = []
        for i in range(k):
            mask = labels == i
            if mask.sum() == 0:
                new_centers.append(rng.uniform(-1, 1, data.shape[1]))
            else:
                new_centers.append(data[mask].mean(axis=0))
        new_centers = np.array(new_centers)
        
        shift = np.max(np.sqrt(np.sum((centers - new_centers) ** 2, axis=1)))
        centers = new_centers
        
        if shift < tol:
            break
    
    wcss = sum(np.sum((data[labels == i] - centers[i]) ** 2) for i in range(k))
    return centers, labels, wcss

