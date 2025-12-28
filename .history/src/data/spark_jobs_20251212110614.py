from pyspark.sql import SparkSession, functions as F

BUCKET = "bala-fraud-detection-mlops-195937844014-aps1"

RAW_TXN = f"s3://{BUCKET}/raw/train_transaction.csv"
RAW_ID  = f"s3://{BUCKET}/raw/train_identity.csv"

BRONZE_TXN = f"s3://{BUCKET}/bronze/train_transaction/"
BRONZE_ID  = f"s3://{BUCKET}/bronze/train_identity/"

SILVER_JOINED = f"s3://{BUCKET}/silver/train_joined/"


def raw_to_bronze(spark):
    txn = (spark.read.option("header", True)
                 .option("inferSchema", True)
                 .csv(RAW_TXN))

    iden = (spark.read.option("header", True)
                  .option("inferSchema", True)
                  .csv(RAW_ID))

    txn.write.mode("overwrite").parquet(BRONZE_TXN)
    iden.write.mode("overwrite").parquet(BRONZE_ID)


def bronze_to_silver(spark):
    txn = spark.read.parquet(BRONZE_TXN)
    iden = spark.read.parquet(BRONZE_ID)

    # trim all string columns (basic standardization)
    for c, t in txn.dtypes:
        if t == "string":
            txn = txn.withColumn(c, F.trim(F.col(c)))
    for c, t in iden.dtypes:
        if t == "string":
            iden = iden.withColumn(c, F.trim(F.col(c)))

    # left join like pandas merge how="left"
    df = txn.join(iden, on="TransactionID", how="left")

    # fill nulls: strings -> "Unknown", numerics -> 0 (safe baseline)
    cat_cols = [c for c, t in df.dtypes if t == "string"]
    df = df.fillna("Unknown", subset=cat_cols)

    num_types = {"int", "bigint", "double", "float", "decimal", "smallint", "tinyint"}
    num_cols = [c for c, t in df.dtypes if t in num_types]
    df = df.fillna(0, subset=num_cols)

    # ensure no duplicate TransactionID (keep first)
    df = df.dropDuplicates(["TransactionID"])

    df.write.mode("overwrite").parquet(SILVER_JOINED)


if __name__ == "__main__":
    spark = SparkSession.builder.appName("fraud-etl-bronze-silver").getOrCreate()
    raw_to_bronze(spark)
    bronze_to_silver(spark)
    spark.stop()
