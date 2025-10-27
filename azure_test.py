#!/usr/bin/env python
"""
Azure ML Availability Verification Script
Tests connection to Azure ML workspace and available resources
"""
import os
import sys
from datetime import datetime

# Load environment variables from .env file in AxonRooter directory
try:
    from dotenv import load_dotenv

    # Look for .env in AxonRooter subdirectory
    env_path = os.path.join("AxonRooter", ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
        print(f"📁 Loaded .env from: {env_path}")
    else:
        print(f"⚠️  .env file not found at: {env_path}")
except ImportError:
    print("⚠️  python-dotenv not available - install with: pip install python-dotenv")

# Test if Azure ML SDK is installed
try:
    from azure.ai.ml import MLClient
    from azure.ai.ml.entities import Environment
    from azure.identity import ClientSecretCredential, DefaultAzureCredential

    print("✅ Azure ML SDK is installed")
    AZURE_SDK_AVAILABLE = True
except ImportError as e:
    print(f"❌ Azure ML SDK not available: {e}")
    AZURE_SDK_AVAILABLE = False


def test_environment_variables():
    """Test if required environment variables are set."""
    print("\n" + "=" * 50)
    print("🔍 TESTING ENVIRONMENT VARIABLES")
    print("=" * 50)

    required_vars = [
        "AZURE_SUBSCRIPTION_ID",
        "AZURE_RESOURCE_GROUP",
        "AZURE_WORKSPACE_NAME",
        "AZURE_TENANT_ID",
        "AZURE_CLIENT_ID",
        "AZURE_CLIENT_SECRET",
    ]

    missing_vars = []
    for var in required_vars:
        value = os.getenv(var)
        if value:
            # Mask sensitive values
            if "SECRET" in var or "ID" in var:
                masked_value = value[:8] + "***" if len(value) > 8 else "***"
                print(f"✅ {var}: {masked_value}")
            else:
                print(f"✅ {var}: {value}")
        else:
            print(f"❌ {var}: NOT SET")
            missing_vars.append(var)

    return len(missing_vars) == 0, missing_vars


def test_azure_ml_connection():
    """Test connection to Azure ML workspace."""
    print("\n" + "=" * 50)
    print("🔍 TESTING AZURE ML CONNECTION")
    print("=" * 50)

    if not AZURE_SDK_AVAILABLE:
        print("❌ Cannot test - Azure ML SDK not available")
        return False

    try:
        # Try environment variables first
        subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
        resource_group = os.getenv("AZURE_RESOURCE_GROUP")
        workspace_name = os.getenv("AZURE_WORKSPACE_NAME")
        tenant_id = os.getenv("AZURE_TENANT_ID")
        client_id = os.getenv("AZURE_CLIENT_ID")
        client_secret = os.getenv("AZURE_CLIENT_SECRET")

        if all(
            [
                subscription_id,
                resource_group,
                workspace_name,
                tenant_id,
                client_id,
                client_secret,
            ]
        ):
            print("🔑 Using ClientSecretCredential...")
            credential = ClientSecretCredential(tenant_id, client_id, client_secret)
        else:
            print("🔑 Using DefaultAzureCredential...")
            credential = DefaultAzureCredential()
            # Fallback to hardcoded values if env vars not set
            subscription_id = subscription_id or "0a94de80-6d3b-49f2-b3e9-ec5818862801"
            resource_group = resource_group or "buas-y2"
            workspace_name = workspace_name or "CV9-2025"

        print(f"🌐 Connecting to workspace: {workspace_name}")
        ml_client = MLClient(
            credential, subscription_id, resource_group, workspace_name
        )

        # Test basic workspace access
        workspace_info = ml_client.workspaces.get(workspace_name)
        print(f"✅ Successfully connected to Azure ML workspace")
        print(f"   Workspace: {workspace_info.name}")
        print(f"   Location: {workspace_info.location}")
        print(f"   Resource Group: {workspace_info.resource_group}")

        return True, ml_client

    except Exception as e:
        print(f"❌ Failed to connect to Azure ML: {str(e)}")
        return False, None


def test_compute_resources(ml_client):
    """Test available compute resources."""
    print("\n" + "=" * 50)
    print("🔍 TESTING COMPUTE RESOURCES")
    print("=" * 50)

    try:
        computes = list(ml_client.compute.list())
        if computes:
            print(f"✅ Found {len(computes)} compute resources:")
            for compute in computes:
                status = getattr(compute, "provisioning_state", "Unknown")
                compute_type = getattr(compute, "type", "Unknown")
                print(f"   - {compute.name}: {compute_type} ({status})")
        else:
            print("⚠️  No compute resources found")

        return len(computes) > 0

    except Exception as e:
        print(f"❌ Failed to list compute resources: {str(e)}")
        return False


def test_environments(ml_client):
    """Test available environments."""
    print("\n" + "=" * 50)
    print("🔍 TESTING ENVIRONMENTS")
    print("=" * 50)

    try:
        # Check for specific environment
        env_name = "my-custom-env-2"
        env_version = "1.11"

        env = ml_client.environments.get(env_name, version=env_version)
        print(f"✅ Found required environment: {env_name} v{env_version}")
        print(f"   Description: {env.description}")

        return True

    except Exception as e:
        print(f"❌ Environment {env_name} v{env_version} not found: {str(e)}")

        # List available environments
        try:
            envs = list(ml_client.environments.list())
            if envs:
                print(f"📋 Available environments ({len(envs)} found):")
                for env in envs[:5]:  # Show first 5
                    print(f"   - {env.name}")
                if len(envs) > 5:
                    print(f"   ... and {len(envs) - 5} more")
            else:
                print("⚠️  No environments found")
        except Exception:
            pass

        return False


def test_datasets(ml_client):
    """Test available datasets."""
    print("\n" + "=" * 50)
    print("🔍 TESTING DATASETS")
    print("=" * 50)

    try:
        # Check for specific dataset
        dataset_name = "bigger-segmentation-dataset-only-roots"

        try:
            dataset = ml_client.data.get(name=dataset_name, label="latest")
            print(f"✅ Found required dataset: {dataset_name}")
            print(f"   Version: {dataset.version}")
            print(f"   Description: {dataset.description}")
            return True
        except Exception:
            print(f"⚠️  Dataset {dataset_name} not found")

        # List available datasets
        datasets = list(ml_client.data.list())
        if datasets:
            print(f"📋 Available datasets ({len(datasets)} found):")
            for dataset in datasets[:5]:  # Show first 5
                print(f"   - {dataset.name} (v{dataset.version})")
            if len(datasets) > 5:
                print(f"   ... and {len(datasets) - 5} more")
        else:
            print("⚠️  No datasets found")

        return len(datasets) > 0

    except Exception as e:
        print(f"❌ Failed to list datasets: {str(e)}")
        return False


def test_models(ml_client):
    """Test available models."""
    print("\n" + "=" * 50)
    print("🔍 TESTING MODELS")
    print("=" * 50)

    try:
        # Check for specific model
        model_name = "axonrooter-finetuned"

        try:
            models = list(ml_client.models.list(name=model_name))
            if models:
                latest_model = max(models, key=lambda m: int(m.version))
                print(f"✅ Found required model: {model_name}")
                print(f"   Latest version: {latest_model.version}")
                print(f"   Total versions: {len(models)}")
                return True
            else:
                print(f"⚠️  Model {model_name} not found")
        except Exception:
            print(f"⚠️  Model {model_name} not found")

        # List available models
        all_models = list(ml_client.models.list())
        if all_models:
            unique_models = {}
            for model in all_models:
                if model.name not in unique_models:
                    unique_models[model.name] = []
                unique_models[model.name].append(model.version)

            print(f"📋 Available models ({len(unique_models)} found):")
            for name, versions in list(unique_models.items())[:5]:
                print(f"   - {name} ({len(versions)} versions)")
            if len(unique_models) > 5:
                print(f"   ... and {len(unique_models) - 5} more")
        else:
            print("⚠️  No models found")

        return len(all_models) > 0

    except Exception as e:
        print(f"❌ Failed to list models: {str(e)}")
        return False


def main():
    """Run all Azure ML verification tests."""
    print("🧪 AZURE ML AVAILABILITY VERIFICATION")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    results = {}

    # Test 1: Environment Variables
    env_vars_ok, missing_vars = test_environment_variables()
    results["env_vars"] = env_vars_ok

    if not env_vars_ok:
        print(f"\n⚠️  Missing environment variables: {', '.join(missing_vars)}")
        print("💡 Set these variables or Azure ML will use default credentials")

    # Test 2: Azure ML Connection
    connection_ok, ml_client = test_azure_ml_connection()
    results["connection"] = connection_ok

    if not connection_ok:
        print("\n❌ Cannot proceed with resource tests - no Azure ML connection")
        print_summary(results)
        return

    # Test 3-6: Azure ML Resources
    results["compute"] = test_compute_resources(ml_client)
    results["environments"] = test_environments(ml_client)
    results["datasets"] = test_datasets(ml_client)
    results["models"] = test_models(ml_client)

    # Summary
    print_summary(results)


def print_summary(results):
    """Print test summary."""
    print("\n" + "=" * 60)
    print("📊 VERIFICATION SUMMARY")
    print("=" * 60)

    total_tests = len(results)
    passed_tests = sum(1 for result in results.values() if result)

    status_icon = (
        "✅" if passed_tests == total_tests else "⚠️" if passed_tests > 0 else "❌"
    )
    print(f"{status_icon} Overall Status: {passed_tests}/{total_tests} tests passed")

    for test_name, result in results.items():
        icon = "✅" if result else "❌"
        print(
            f"{icon} {test_name.replace('_', ' ').title()}: {'PASS' if result else 'FAIL'}"
        )

    if results.get("connection", False):
        print("\n🎯 HYPERPARAMETER TUNING READINESS:")
        if all(results.values()):
            print("✅ Ready for hyperparameter tuning implementation!")
        elif results.get("compute") and results.get("environments"):
            print("⚠️  Mostly ready - may need to create missing datasets/models")
        else:
            print("❌ Not ready - missing critical resources")
    else:
        print("\n❌ Cannot implement hyperparameter tuning - no Azure ML access")

    print("\n💡 Next Steps:")
    if not results.get("connection"):
        print("   1. Fix Azure ML connection issues")
        print("   2. Check credentials and network access")
    else:
        print("   1. Implement hyperparameter tuning with available resources")
        print("   2. Create missing resources if needed")


if __name__ == "__main__":
    main()
