from azure.ai.ml import MLClient
from azure.identity import DefaultAzureCredential

# Replace these with your real values:
subscription_id = "0a94de80-6d3b-49f2-b3e9-ec5818862801"
resource_group = "buas-y2"
workspace = "CV9-2025"

# Authenticate and connect
ml_client = MLClient(
    DefaultAzureCredential(),
    subscription_id=subscription_id,
    resource_group_name=resource_group,
    workspace_name=workspace,
)

# Test connection (optional)
print("Connected to workspace:", ml_client.workspaces.get(workspace).name)
