from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

ml_client = MLClient(
    DefaultAzureCredential(),
    "0a94de80-6d3b-49f2-b3e9-ec5818862801",
    "buas-y2",
    "CV9-2025",
)
