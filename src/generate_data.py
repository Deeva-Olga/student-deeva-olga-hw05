"""
Воспроизводимый генератор синтетических данных для ДЗ 5.
Алгоритм: генерация 5 гауссовых кластеров с разными центрами и дисперсиями.
"""
import numpy as np
import pandas as pd
import yaml
import hashlib
import os

def load_config():
    config_path = os.path.join(os.path.dirname(__file__), '..', 'configs', 'data.yaml')
    with open(config_path) as f:
        return yaml.safe_load(f)

def generate_dataset(n_samples, n_clusters, seed):
    """Генерирует n_samples объектов из n_clusters гауссовых кластеров."""
    rng = np.random.RandomState(seed)
    
    # Определяем центры кластеров (8 признаков)
    centers = rng.uniform(low=0, high=100, size=(n_clusters, 8))
    # Разброс кластеров
    stds = rng.uniform(low=5, high=20, size=(n_clusters, 8))
    
    rows = []
    samples_per_cluster = n_samples // n_clusters
    remainder = n_samples % n_clusters
    
    for i in range(n_clusters):
        n_i = samples_per_cluster + (1 if i < remainder else 0)
        cluster_data = rng.normal(loc=centers[i], scale=stds[i], size=(n_i, 8))
        rows.append(cluster_data)
    
    data = np.vstack(rows)
    df = pd.DataFrame(data, columns=[
        'monthly_charge', 'total_minutes', 'data_usage_gb',
        'num_calls', 'num_sms', 'customer_service_calls',
        'tenure_months', 'num_complaints'
    ])
    df['customer_id'] = np.arange(len(df))
    return df

def add_noise_and_missing(df, seed):
    """Добавляет небольшой процент NaN и выбросов для реалистичности."""
    rng = np.random.RandomState(seed + 1)
    df = df.copy()
    
    # 0.5% NaN случайным образом
    n_nan = int(len(df) * 0.005)
    for _ in range(n_nan):
        row = rng.randint(0, len(df))
        col = rng.choice(df.columns[:-1])  # кроме customer_id
        df.loc[row, col] = np.nan
    
    # 0.2% выбросов (очень большие значения)
    n_outliers = int(len(df) * 0.002)
    for _ in range(n_outliers):
        row = rng.randint(0, len(df))
        col = rng.choice(df.columns[:-1])
        df.loc[row, col] = df[col].median() + rng.uniform(10, 50) * df[col].std()
    
    return df

def save_control_set(df, n_samples, seed):
    """Сохраняет контрольный набор до 10000 объектов."""
    rng = np.random.RandomState(seed)
    indices = rng.choice(len(df), size=min(n_samples, len(df)), replace=False)
    control = df.iloc[sorted(indices)].copy()
    return control

def compute_checksum(df):
    """Вычисляет SHA256 контрольную сумму для проверки воспроизводимости."""
    csv_bytes = df.to_csv(index=False).encode('utf-8')
    return hashlib.sha256(csv_bytes).hexdigest()

def main():
    config = load_config()
    
    print(f"Генерация {config['n_samples']} объектов...")
    df = generate_dataset(
        config['n_samples'],
        config['n_clusters_true'],
        config['generator_seed']
    )
    df = add_noise_and_missing(df, config['generator_seed'])
    
    # Сохраняем основной набор
    main_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw_data.csv')
    df.to_csv(main_path, index=False)
    print(f"Основной набор сохранён: {main_path} ({len(df)} строк)")
    
    # Контрольный набор
    control = save_control_set(
        df,
        config['control_set']['n_samples'],
        config['control_set']['seed']
    )
    control_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'control_set.csv')
    control.to_csv(control_path, index=False)
    checksum = compute_checksum(control)
    print(f"Контрольный набор: {control_path} ({len(control)} строк)")
    print(f"SHA256 контрольная сумма: {checksum}")
    
    # Сохраняем checksum для проверки
    checksum_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'control_checksum.txt')
    with open(checksum_path, 'w') as f:
        f.write(checksum)

if __name__ == '__main__':
    main()
