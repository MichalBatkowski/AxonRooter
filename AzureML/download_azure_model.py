#!/usr/bin/env python
"""
Azure ML Model Download Script

This script downloads models from Azure ML registry using the new Azure ML SDK v2.
Uses environment variables for secure configuration.
"""

import argparse
import os
from pathlib import Path

from azure.ai.ml import MLClient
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


def list_models(ml_client, model_name=None):
    """List all registered models or models with specific name."""
    print("📋 Listing registered models...")

    if model_name:
        models = list(ml_client.models.list(name=model_name))
        print(f"🔍 Models with name '{model_name}':")
    else:
        models = list(ml_client.models.list())
        print("📊 All registered models:")

    if not models:
        print("   No models found")
        return []

    for model in models[:20]:  # Limit to first 20
        print(
            f"   • {model.name} v{model.version} - {model.description or 'No description'}"
        )

    if len(models) > 20:
        print(f"   ... and {len(models) - 20} more models")

    return models


def download_model(ml_client, model_name, version=None, target_dir=None):
    """Download a specific model by name and version."""
    try:
        # Set default target directory
        if target_dir is None:
            target_dir = Path.cwd() / "downloaded_models"
        else:
            target_dir = Path(target_dir)

        target_dir.mkdir(parents=True, exist_ok=True)

        # Get the model
        if version:
            print(f"📦 Downloading model: {model_name} v{version}")
            model = ml_client.models.get(name=model_name, version=version)
        else:
            # Get latest version
            models = list(ml_client.models.list(name=model_name))
            if not models:
                raise ValueError(f"No models found with name: {model_name}")
            model = max(models, key=lambda m: int(m.version))
            print(f"📦 Downloading latest model: {model_name} v{model.version}")

        # Download the model
        download_path = target_dir / f"{model_name}_v{model.version}"
        ml_client.models.download(
            name=model.name, version=model.version, download_path=str(download_path)
        )

        print(f"✅ Model downloaded successfully!")
        print(f"   Location: {download_path}")
        print(f"   Model: {model.name} v{model.version}")

        return str(download_path)

    except Exception as e:
        print(f"❌ Failed to download model: {e}")
        raise


def main():
    """Main function with CLI interface."""
    parser = argparse.ArgumentParser(description="Download models from Azure ML")
    parser.add_argument(
        "--list", action="store_true", help="List all registered models"
    )
    parser.add_argument(
        "--model-name", type=str, help="Name of the model to download or list"
    )
    parser.add_argument(
        "--version", type=str, help="Specific version to download (default: latest)"
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        help="Target directory for download (default: ./downloaded_models)",
    )

    args = parser.parse_args()

    # Get Azure ML client
    ml_client = get_ml_client()

    if args.list:
        # List models
        list_models(ml_client, args.model_name)
    elif args.model_name:
        # Download specific model
        download_model(ml_client, args.model_name, args.version, args.target_dir)
    else:
        # Default: list all models
        print(
            "💡 Use --model-name to download a specific model, or --list to list all models"
        )
        list_models(ml_client)


if __name__ == "__main__":
    main()
