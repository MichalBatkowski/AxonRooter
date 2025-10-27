#!/usr/bin/env python
"""
Register Azure ML Component from YAML Definition

This script registers the training component using the YAML definition,
which is more reliable than the Python command() approach.
"""

import os
from pathlib import Path

from azure.ai.ml import MLClient, load_component
from azure.identity import ClientSecretCredential

# Load environment variables from .env file
try:
    from dotenv import load_dotenv

    # Look for .env in AxonRooter subdirectory
    current_dir = Path(__file__).parent
    env_path = current_dir.parent / "AxonRooter" / ".env"

    if env_path.exists():
        load_dotenv(env_path)
        print(f"✅ Loaded .env from: {env_path}")
    else:
        print(f"⚠️  .env file not found at: {env_path}")
        print("💡 Please ensure the .env file exists in AxonRooter directory")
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

    # Check which variables are missing for better debugging
    variables = {
        "AZURE_SUBSCRIPTION_ID": subscription_id,
        "AZURE_RESOURCE_GROUP": resource_group,
        "AZURE_WORKSPACE_NAME": workspace_name,
        "AZURE_TENANT_ID": tenant_id,
        "AZURE_CLIENT_ID": client_id,
        "AZURE_CLIENT_SECRET": client_secret,
    }

    missing_vars = [name for name, value in variables.items() if not value]

    if missing_vars:
        print("❌ Missing environment variables:")
        for var in missing_vars:
            print(f"   • {var}")
        print("\n💡 Make sure these are set in AxonRooter/.env file")
        raise ValueError(
            f"Missing required Azure ML environment variables: {', '.join(missing_vars)}"
        )

    print("🔑 All Azure ML environment variables loaded successfully")
    credential = ClientSecretCredential(tenant_id, client_id, client_secret)
    return MLClient(credential, subscription_id, resource_group, workspace_name)


def main():
    """Register the training component from YAML definition."""
    try:
        # Get Azure ML client
        ml_client = get_ml_client()

        # Get the YAML component file path
        current_dir = Path(__file__).parent
        component_yaml_path = current_dir / "train_component.yml"

        if not component_yaml_path.exists():
            raise FileNotFoundError(
                f"Component YAML file not found: {component_yaml_path}"
            )

        print(f"📁 Loading component from: {component_yaml_path}")

        # Load component from YAML
        train_component = load_component(str(component_yaml_path))

        print(
            f"🔧 Registering component: {train_component.name} v{train_component.version}"
        )
        print(f"   Display Name: {train_component.display_name}")
        print(f"   Environment: {train_component.environment}")

        # Register the component
        registered_component = ml_client.components.create_or_update(train_component)

        print(f"✅ Successfully registered component: {registered_component.name}")
        print(f"   Version: {registered_component.version}")
        print(f"   ID: {registered_component.id}")

        # Print component details
        print("\n📋 Component Details:")
        print(f"   Display Name: {registered_component.display_name}")
        print(f"   Description: {registered_component.description}")
        print(f"   Environment: {registered_component.environment}")

        print("\n🎯 Input Parameters:")
        for input_name, input_def in registered_component.inputs.items():
            default_val = getattr(input_def, "default", "N/A")
            print(f"   • {input_name}: {input_def.type} (default: {default_val})")

        print("\n📤 Outputs:")
        for output_name, output_def in registered_component.outputs.items():
            print(f"   • {output_name}: {output_def.type}")

        return registered_component

    except Exception as e:
        print(f"❌ Failed to register component: {e}")
        print(f"💡 Make sure:")
        print(f"   1. Azure ML environment variables are set")
        print(f"   2. YAML file exists: {component_yaml_path}")
        print(f"   3. Environment 'my-custom-env-2:1.11' exists in Azure ML")
        raise


if __name__ == "__main__":
    main()
