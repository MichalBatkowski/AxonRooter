#!/usr/bin/env python
"""
Azure ML Component Registration Script

This script registers the enhanced training component with hyperparameter support.
It uses environment variables for Azure ML workspace configuration.
"""

import os
from pathlib import Path

from azure.ai.ml import Input, MLClient, Output, command
from azure.ai.ml.entities import Environment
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


def get_code_path():
    """Get the relative path to the training code."""
    # Get the current script directory
    current_dir = Path(__file__).parent
    # Navigate to the AxonRooter source directory
    code_path = current_dir.parent / "AxonRooter" / "src" / "axonrooter"

    if not code_path.exists():
        raise FileNotFoundError(f"Training code directory not found: {code_path}")

    return str(code_path)


def create_training_component(code_path):
    """Create the training component definition."""
    return command(
        name="train2",  # Updated name to match existing pipeline
        display_name="Enhanced AxonRooter Training Component with Hyperparameters",
        version="6",  # Increment version for hyperparameter support
        description="Training component for AxonRooter with hyperparameter tuning support",
        inputs={
            # Data inputs
            "data_root": Input(
                type="uri_folder",
                description="Root directory containing train/val images and masks",
            ),
            "pretrained_model": Input(
                type="uri_file", description="Path to pretrained model file"
            ),
            # Hyperparameters for tuning
            "learning_rate": Input(
                type="number", default=0.001, description="Learning rate for optimizer"
            ),
            "batch_size": Input(
                type="integer", default=16, description="Batch size for training"
            ),
            "epochs": Input(
                type="integer",
                default=10,
                description="Maximum number of epochs to train",
            ),
            "optimizer": Input(
                type="string",
                default="adam",
                description="Optimizer type (adam, sgd, rmsprop)",
            ),
            "early_stopping_patience": Input(
                type="integer", default=3, description="Early stopping patience"
            ),
            # Fixed parameters
            "patch_size": Input(
                type="integer", default=256, description="Size of image patches"
            ),
        },
        outputs={
            "model": Output(
                type="uri_folder", description="Directory containing trained model"
            )
        },
        code=code_path,
        command=(
            "python train.py "
            "--pretrained-model ${{inputs.pretrained_model}} "
            "--data-root ${{inputs.data_root}} "
            "--model-dir ${{outputs.model}} "
            "--patch-size ${{inputs.patch_size}} "
            "--batch-size ${{inputs.batch_size}} "
            "--epochs ${{inputs.epochs}} "
            "--learning-rate ${{inputs.learning_rate}} "
            "--optimizer ${{inputs.optimizer}} "
            "--early-stopping-patience ${{inputs.early_stopping_patience}}"
        ),
        environment="azureml:my-custom-env-2:1.11",
    )


def main():
    """Register the enhanced training component."""
    try:
        # Get Azure ML client and code path
        ml_client = get_ml_client()
        code_path = get_code_path()

        print(f"📁 Using code path: {code_path}")

        # Create the training component
        train_component = create_training_component(code_path)

        # Fix for Azure ML SDK v2 compatibility issues
        print("🔧 Applying comprehensive SDK compatibility fixes...")

        # Force set ALL possible attributes that different SDK versions might expect
        sdk_attributes = {
            "_is_anonymous": False,
            "_intellectual_property": None,
            "_source": "REMOTE.WORKSPACE.COMPONENT",
            "_auto_increment_version": False,
            "_is_deterministic": True,
            "_creation_context": None,
            "_is_built_in": False,
            "_schema_url": None,
            "_yaml_str": None,
            "_is_pipeline_child_run": False,
        }

        for attr_name, attr_value in sdk_attributes.items():
            try:
                setattr(train_component, attr_name, attr_value)
                print(f"   ✓ Set {attr_name}")
            except Exception as e:
                print(f"   ⚠️ Could not set {attr_name}: {e}")

        print(
            f"🔧 Registering component: {train_component.name} v{train_component.version}"
        )

        # Register the component with comprehensive error handling
        try:
            registered_component = ml_client.components.create_or_update(
                train_component
            )
        except AttributeError as ae:
            print(f"⚠️  SDK compatibility issue detected: {ae}")
            print("🔄 Trying to set additional required attributes...")

            # Extract the missing attribute name from the error message
            error_msg = str(ae)
            if "has no attribute" in error_msg and "'" in error_msg:
                # Extract attribute name: "'Command' object has no attribute '_missing_attr'"
                parts = error_msg.split("'")
                if len(parts) >= 3:
                    missing_attr = parts[-2]  # Get the attribute name
                    print(f"   Setting missing attribute: {missing_attr}")
                    setattr(train_component, missing_attr, None)

                    # Try registration again
                    try:
                        registered_component = ml_client.components.create_or_update(
                            train_component
                        )
                        print(
                            f"   ✅ Registration successful after setting {missing_attr}"
                        )
                    except Exception as retry_error:
                        print(f"   ❌ Registration still failed: {retry_error}")
                        raise retry_error
                else:
                    raise ae
            else:
                raise ae
        except Exception as e:
            print(f"❌ Unexpected error during component registration: {e}")
            print("\n🔍 Troubleshooting suggestions:")
            print("   1. Check Azure ML SDK version: pip show azure-ai-ml")
            print("   2. Try updating: pip install --upgrade azure-ai-ml")
            print("   3. Verify environment exists in Azure ML workspace")
            raise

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
        print(f"   2. Code path exists: {code_path}")
        print(f"   3. Environment 'my-custom-env-2:1.11' exists in Azure ML")
        raise


if __name__ == "__main__":
    main()
