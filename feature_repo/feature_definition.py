from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32, Int64

# Define the data source (your S3 silver data)
transaction_source = FileSource(
    path="s3://bala-fraud-detection-mlops-195937844014-aps1/silver/train_joined/",
    event_timestamp_column="TransactionDT_timestamp", # Ensure you have a timestamp col
)

# Define the entity (The 'Subject' of the features)
transaction = Entity(name="transaction_id", join_keys=["TransactionID"])

# Define the Feature View
transaction_stats_view = FeatureView(
    name="transaction_stats",
    entities=[transaction],
    schema=[
        Field(name="TransactionAmt", dtype=Float32),
        Field(name="dist1", dtype=Float32),
        Field(name="card1", dtype=Int64),
    ],
    source=transaction_source,
)