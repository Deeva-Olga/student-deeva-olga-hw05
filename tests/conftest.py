import sys
import os
import pytest
from pyspark.sql import SparkSession

# Добавляем src/ в PYTHONPATH, чтобы executors могли импортировать kmeans
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

@pytest.fixture(scope='session')
def spark():
    spark = SparkSession.builder \
        .appName("DZ5_Tests") \
        .master("local[2]") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "4") \
        .getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    
    # Распространяем kmeans.py на все executors
    kmeans_path = os.path.join(SRC_DIR, 'kmeans.py')
    if os.path.exists(kmeans_path):
        spark.sparkContext.addPyFile(kmeans_path)
    
    yield spark
    spark.stop()

@pytest.fixture(scope='session')
def feature_cols():
    return ['monthly_charge', 'total_minutes', 'data_usage_gb',
            'num_calls', 'num_sms', 'customer_service_calls',
            'tenure_months', 'num_complaints']
