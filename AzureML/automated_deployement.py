#!/usr/bin/env python
"""
Automated Model Deployment Script

This script automatically promotes the latest high-performing model to the green deployment slot.
Uses environment variables for secure credential management.
"""

import os
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.entities import (
    CodeConfiguration,
    KubernetesOnlineDeployment,
    ResourceRequirementsSettings,
    ResourceSettings,
)
from azure.identity import ClientSecretCredential

# Load environment variables from .env file
try:
    from dotenv import load_dotenv

    # Look for .env in AxonRooter subdirectory
    current_dir = Path(__file__).parent
    env_path = current_dir.parent / "AxonRooter" / ".env"

    if env_path.exists():
        load_dotenv(env_path)
        print(f"📁 Loaded .env from: {env_path}")
    else:
        print(f"⚠️  .env file not found at: {env_path}")
except ImportError:
    print("⚠️  python-dotenv not available - install with: pip install python-dotenv")


def get_azure_config():
    """Get Azure configuration from environment variables."""
    config = {
        "tenant_id": os.getenv("AZURE_TENANT_ID"),
        "client_id": os.getenv("AZURE_CLIENT_ID"),
        "client_secret": os.getenv("AZURE_CLIENT_SECRET"),
        "subscription_id": os.getenv("AZURE_SUBSCRIPTION_ID"),
        "resource_group": os.getenv("AZURE_RESOURCE_GROUP"),
        "workspace_name": os.getenv("AZURE_WORKSPACE_NAME"),
    }

    missing_vars = [key for key, value in config.items() if not value]
    if missing_vars:
        raise ValueError(f"Missing environment variables: {', '.join(missing_vars)}")

    return config


# === Configuration Constants ===
MODEL_NAME = "axonrooter-finetuned"
ENV_NAME = "my-custom-env-2"
ENV_VERSION = "1.11"
ENDPOINT_NAME = "cv9-endpoint-06251752354033"
CODE_PATH = "AxonRooter/src/axonrooter"
SCORING_SCRIPT = "scoring.py"
ACCURACY_THRESHOLD = 0.80


def main():
    """Main deployment function."""
    print("🚀 Starting automated model deployment...")

    # Get configuration from environment
    config = get_azure_config()

    # Authenticate
    credential = ClientSecretCredential(
        tenant_id=config["tenant_id"],
        client_id=config["client_id"],
        client_secret=config["client_secret"],
    )

    ml_client = MLClient(
        credential=credential,
        subscription_id=config["subscription_id"],
        resource_group_name=config["resource_group"],
        workspace_name=config["workspace_name"],
    )

    print(f"✅ Connected to Azure ML workspace: {config['workspace_name']}")

    # Get latest registered model
    print(f"🔍 Searching for models with name: {MODEL_NAME}")
    models = list(ml_client.models.list(name=MODEL_NAME))
    if not models:
        print(f"❌ No models found with name: {MODEL_NAME}")
        return False

    latest_model = max(models, key=lambda m: int(m.version))
    print(f"🏆 Found latest model: {MODEL_NAME} v{latest_model.version}")

    # Check model accuracy
    accuracy_str = latest_model.tags.get("accuracy")
    if not accuracy_str:
        print("⚠️  No accuracy tag found. Skipping deployment.")
        return False

    accuracy = float(accuracy_str)
    print(f"📊 Model accuracy: {accuracy:.4f} (threshold: {ACCURACY_THRESHOLD})")

    if accuracy < ACCURACY_THRESHOLD:
        print(
            f"❌ Accuracy too low ({accuracy:.4f} < {ACCURACY_THRESHOLD}). Not promoting to green."
        )
        return False

    # Get environment and prepare deployment
    print(f"🌍 Getting environment: {ENV_NAME} v{ENV_VERSION}")
    env = ml_client.environments.get(name=ENV_NAME, version=ENV_VERSION)

    code_configuration = CodeConfiguration(
        code=CODE_PATH, scoring_script=SCORING_SCRIPT
    )

    # Create green deployment
    print(f"🟢 Creating green deployment for endpoint: {ENDPOINT_NAME}")
    green_deployment = KubernetesOnlineDeployment(
        name="green",
        endpoint_name=ENDPOINT_NAME,
        model=latest_model,
        environment=env,
        code_configuration=code_configuration,
        instance_count=1,
        resources=ResourceRequirementsSettings(
            requests=ResourceSettings(cpu="8", memory="0.5Gi")
        ),
    )

    # Deploy the model
    try:
        deployment_result = (  # noqa: F841
            ml_client.online_deployments.begin_create_or_update(green_deployment).wait()
        )
        print(f"✅ Successfully promoted model to green deployment!")
        print(
            f"📊 Model: {MODEL_NAME} v{latest_model.version} (accuracy: {accuracy:.4f})"
        )
        print(f"🔗 Endpoint: {ENDPOINT_NAME}")
        return True

    except Exception as e:
        print(f"❌ Failed to deploy model: {e}")
        return False


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
