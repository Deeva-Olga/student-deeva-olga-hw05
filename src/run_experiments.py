"""
Эксперименты для Задания 4: сравнение инициализаций, кривая локтя, силуэт.
"""
import os
import sys
import json
import time
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession

# Добавляем src в путь для драйвера
SRC_DIR = os.path.dirname(__file__)
sys.path.insert(0, SRC_DIR)

def main():
    # Импортируем ПОСЛЕ настройки sys.path
    from kmeans import kmeans_spark, load_config
    
    spark = SparkSession.builder \
        .appName("DZ5_Experiments") \
        .master("local[8]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "16") \
        .getOrCreate()
    
    # 🔥 КРИТИЧЕСКИ ВАЖНО: Распространяем файл kmeans.py на все executor-ы
    kmeans_path = os.path.join(SRC_DIR, 'kmeans.py')
    spark.sparkContext.addPyFile(kmeans_path)
    
    print("Чтение подготовленных данных...")
    df = spark.read.parquet('data/prepared.parquet')
    n_total = df.count()
    print(f"Всего строк: {n_total}")
    
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)
    
    # ============================================================
    # 1. Сравнение инициализаций (5 seed)
    # ============================================================
    print("\n[1/3] Сравнение инициализаций (random vs k-means++)...")
    seeds = [42, 123, 456, 789, 999]
    k_fixed = 5
    init_results = []
    
    for method in ['random', 'kmeans++']:
        for seed in seeds:
            print(f"  Запуск: method={method}, seed={seed}")
            start_time = time.time()
            centers, history, _ = kmeans_spark(df, k=k_fixed, max_iter=50, tol=1e-4, seed=seed, init_method=method)
            elapsed = time.time() - start_time
            
            init_results.append({
                'method': method,
                'seed': seed,
                'k': k_fixed,
                'WCSS': history[-1]['WCSS'],
                'iterations': len(history),
                'time_seconds': round(elapsed, 2)
            })
    
    init_df = pd.DataFrame(init_results)
    init_df.to_csv(f'{results_dir}/init_comparison.csv', index=False)
    print("✅ Сохранено: results/init_comparison.csv")
    print(init_df.to_string(index=False))
    
    # ============================================================
    # 2. Кривая локтя (5 значений k)
    # ============================================================
    print("\n[2/3] Построение кривой локтя (k = 3, 4, 5, 6, 7)...")
    k_values = [3, 4, 5, 6, 7]
    elbow_results = []
    
    for k in k_values:
        print(f"  Запуск: k={k}")
        start_time = time.time()
        centers, history, _ = kmeans_spark(df, k=k, max_iter=50, tol=1e-4, seed=42, init_method='kmeans++')
        elapsed = time.time() - start_time
        
        elbow_results.append({
            'k': k,
            'WCSS': history[-1]['WCSS'],
            'iterations': len(history),
            'time_seconds': round(elapsed, 2)
        })
    
    elbow_df = pd.DataFrame(elbow_results)
    elbow_df.to_csv(f'{results_dir}/elbow_curve.csv', index=False)
    print("✅ Сохранено: results/elbow_curve.csv")
    print(elbow_df.to_string(index=False))
    
    # ============================================================
    # 3. Силуэт для двух соседних k на фиксированной выборке
    # ============================================================
    print("\n[3/3] Вычисление силуэта для k=4 и k=5 на выборке 10000 точек...")
    sample_df = df.sample(False, fraction=min(10000 / n_total, 1.0), seed=42).toPandas()
    features = sample_df.drop(columns=['customer_id']).values
    
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    
    silhouette_results = []
    for k in [4, 5]:
        print(f"  Расчет силуэта для k={k}...")
        kmeans_sk = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        labels = kmeans_sk.fit_predict(features)
        score = silhouette_score(features, labels)
        
        silhouette_results.append({
            'k': k,
            'silhouette_score': round(score, 4),
            'sample_size': len(sample_df)
        })
    
    sil_df = pd.DataFrame(silhouette_results)
    sil_df.to_csv(f'{results_dir}/silhouette_scores.csv', index=False)
    print("✅ Сохранено: results/silhouette_scores.csv")
    print(sil_df.to_string(index=False))
    
    print("\n🎉 Все эксперименты завершены!")
    spark.stop()

if __name__ == '__main__':
    main()
