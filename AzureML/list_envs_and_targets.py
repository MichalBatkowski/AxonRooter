from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

# Authenticate and connect (fill in your values)
ml_client = MLClient(
    DefaultAzureCredential(),
    "0a94de80-6d3b-49f2-b3e9-ec5818862801",
    "buas-y2",
    "CV9-2025",
)

# Code to list all of the envs, compute targets, etc.

# List all compute targets
for compute in ml_client.compute.list():
    print(compute.name, ":", compute.type)


# List all available environments
environments = ml_client.environments.list()
print("Environments:\n")
for environment in environments:
    print(
        environment.name,
        ":",
    )
print("-------------------")

# List all available datasets
datasets = ml_client.data.list()
print("Datasets:\n")
for dataset in datasets:
    print(dataset.name, ":", dataset.latest_version)
print("-------------------")

# List all available compute targets
compute_targets = ml_client.compute.list()
print("Compute targets:\n")
for compute_target in compute_targets:
    print(compute_target.name, "-", compute_target.type)
print("-------------------")

from azure.ai.ml import MLClient

compute = ml_client.compute.get("adsai-lambda-0")
print(compute.sku)
