"""
Подготовка данных: обработка пропусков, NaN, бесконечностей, выбросов, масштабирование.
"""
import pandas as pd
import numpy as np
import yaml
import json
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, isnan, when, lit
from pyspark.sql.types import DoubleType

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)

def prepare_with_spark(input_path, output_path, profile_path, config):
    """Подготовка данных через PySpark."""
    spark = SparkSession.builder \
        .appName("DZ5_Prepare") \
        .master("local[8]") \
        .config("spark.driver.memory", "4g") \
        .config("spark.sql.shuffle.partitions", "16") \
        .getOrCreate()
    
    print("Чтение данных...")
    df = spark.read.csv(input_path, header=True, inferSchema=True)
    
    feature_cols = [c for c in df.columns if c != 'customer_id']
    print(f"Признаки: {feature_cols}")
    print(f"Исходное число строк: {df.count()}")
    
    # Приводим все признаки к DoubleType (isnan работает только с double/float)
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast(DoubleType()))
    
    # 1. Замена NaN и бесконечностей на NULL
    print("Обработка NaN и Inf...")
    for c in feature_cols:
        df = df.withColumn(
            c,
            when(
                isnan(col(c)) | (col(c) == float('inf')) | (col(c) == float('-inf')),
                None
            ).otherwise(col(c))
        )
    
    # 2. Удаление строк с NULL
    if config['preprocessing']['drop_na']:
        df = df.na.drop(subset=feature_cols)
    
    # 3. Удаление выбросов через IQR
    print("Удаление выбросов (IQR)...")
    factor = config['preprocessing']['outlier_factor']
    for c in feature_cols:
        quantiles = df.approxQuantile(c, [0.25, 0.75], 0.01)
        q1, q3 = quantiles[0], quantiles[1]
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        df = df.filter((col(c) >= lower) & (col(c) <= upper))
    
    # 4. Стандартное масштабирование
    print("Масштабирование...")
    stats = {}
    for c in feature_cols:
        summary = df.select(col(c).alias('val')).summary('mean', 'stddev')
        mean_val = float(summary.filter(col('summary') == 'mean').select('val').first()[0])
        std_val = float(summary.filter(col('summary') == 'stddev').select('val').first()[0])
        
        # Защита от деления на ноль (если признак константный)
        if std_val == 0 or std_val is None:
            std_val = 1.0
        
        stats[c] = {'mean': mean_val, 'std': std_val}
        df = df.withColumn(c, (col(c) - mean_val) / std_val)
    
    # Сохраняем статистику масштабирования
    stats_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'scaler_stats.json')
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    # 5. Профиль данных
    print("Вычисление профиля...")
    n_rows = df.count()
    n_partitions = df.rdd.getNumPartitions()
    
    profile = {
        'n_rows': n_rows,
        'n_features': len(feature_cols),
        'n_partitions': n_partitions,
        'feature_stats': {}
    }
    
    for c in feature_cols:
        summary = df.select(c).summary('min', 'max', 'mean', 'stddev')
        profile['feature_stats'][c] = {
            'min': float(summary.filter(col('summary') == 'min').select(c).first()[0]),
            'max': float(summary.filter(col('summary') == 'max').select(c).first()[0]),
            'mean': float(summary.filter(col('summary') == 'mean').select(c).first()[0]),
            'stddev': float(summary.filter(col('summary') == 'stddev').select(c).first()[0])
        }
    
    with open(profile_path, 'w') as f:
        json.dump(profile, f, indent=2)
    
    # 6. Сохранение подготовленных данных в Parquet
    print(f"Сохранение в {output_path}...")
    df.write.parquet(output_path, mode='overwrite')
    
    print(f"✅ Готово: {n_rows} строк, {len(feature_cols)} признаков, {n_partitions} разделов")
    
    spark.stop()
    return profile

def main():
    config = load_config()
    base_dir = os.path.join(os.path.dirname(__file__), '..')
    
    input_path = os.path.join(base_dir, 'data', 'raw_data.csv')
    output_path = os.path.join(base_dir, 'data', 'prepared.parquet')
    profile_path = os.path.join(base_dir, 'results', 'data_profile.json')
    
    os.makedirs(os.path.join(base_dir, 'results'), exist_ok=True)
    
    profile = prepare_with_spark(input_path, output_path, profile_path, config)
    print("\nПрофиль данных:")
    print(json.dumps(profile, indent=2))

if __name__ == '__main__':
    main()
