#!/usr/bin/env python
"""
Model Registry Script

This script registers a model with Azure ML using environment variables for configuration.
Use this to register local models or update existing model versions.
"""

import os
from pathlib import Path

from azure.ai.ml import MLClient
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.entities import Model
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


def get_ml_client():
    """Create Azure ML client using environment variables."""
    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP")
    workspace_name = os.getenv("AZURE_WORKSPACE_NAME")
    tenant_id = os.getenv("AZURE_TENANT_ID")
    client_id = os.getenv("AZURE_CLIENT_ID")
    client_secret = os.getenv("AZURE_CLIENT_SECRET")

    if not all(
        [
            subscription_id,
            resource_group,
            workspace_name,
            tenant_id,
            client_id,
            client_secret,
        ]
    ):
        raise ValueError("Missing required Azure ML environment variables")

    credential = ClientSecretCredential(tenant_id, client_id, client_secret)
    return MLClient(credential, subscription_id, resource_group, workspace_name)


def get_model_path():
    """Get the path to the model file."""
    # Get the current script directory
    current_dir = Path(__file__).parent
    # Navigate to the model file
    model_path = (
        current_dir.parent
        / "AxonRooter"
        / "src"
        / "axonrooter"
        / "models"
        / "michal_232079_unet_model_v3_256px.h5"
    )

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    return str(model_path)


def main():
    """Register the model with Azure ML."""
    try:
        # Get Azure ML client
        ml_client = get_ml_client()

        # Get model path
        model_path = get_model_path()
        print(f"📁 Using model file: {model_path}")

        # Describe the model asset
        model_asset = Model(
            path=model_path,  # local file -> uploaded
            name="michal_unet_v3",  # registry name
            version="3",  # increment version
            description="UNet model for AxonRooter retraining - updated version",
            type=AssetTypes.CUSTOM_MODEL,
            tags={
                "model_type": "unet",
                "task": "segmentation",
                "framework": "keras",
                "input_size": "256x256",
                "purpose": "root_segmentation",
            },
        )

        # Register (creates or updates)
        print("🚀 Registering model with Azure ML...")
        registered = ml_client.models.create_or_update(model_asset)

        print("✅ Model registered successfully!")
        print(f"   Name: {registered.name}")
        print(f"   Version: {registered.version}")
        print(f"   ID: {registered.id}")
        print(f"   Description: {registered.description}")

        return registered

    except Exception as e:
        print(f"❌ Failed to register model: {e}")
        print("💡 Make sure:")
        print("   1. Azure ML environment variables are set")
        print("   2. Model file exists at the expected path")
        print("   3. You have permissions to register models")
        raise


if __name__ == "__main__":
    main()
