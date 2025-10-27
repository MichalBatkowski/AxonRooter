#!/usr/bin/env python
"""
Azure ML Hyperparameter Sweep Configuration for AxonRooter Model

This script configures and submits a hyperparameter tuning job using Azure ML Hyperdrive.
It searches over learning rates, batch sizes, and optimizers to find optimal training parameters.
"""

import os
from pathlib import Path

from azure.ai.ml import Input, MLClient, command
from azure.ai.ml.constants import AssetTypes
from azure.ai.ml.sweep import Choice, Uniform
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
    """
    Create Azure ML client using environment variables.

    Returns
    -------
    MLClient
        Configured Azure ML client
    """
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


def create_hyperparameter_sweep_job():
    """
    Create and configure the hyperparameter sweep job.

    Returns
    -------
    command
        Configured Azure ML sweep job
    """
    ml_client = get_ml_client()

    # Get the latest model and dataset
    model_name = "axonrooter-finetuned"
    dataset_name = "bigger-segmentation-dataset-only-roots"

    # Get latest versions
    models = list(ml_client.models.list(name=model_name))
    if not models:
        raise ValueError(f"No models found with name: {model_name}")
    latest_model = max(models, key=lambda m: int(m.version))

    dataset = ml_client.data.get(name=dataset_name, label="latest")
    environment = ml_client.environments.get("my-custom-env-2", version="1.11")

    print(f"Using model: {model_name} v{latest_model.version}")
    print(f"Using dataset: {dataset_name} v{dataset.version}")

    # Define the base training command
    base_command = command(
        code="./AxonRooter/src/axonrooter",
        command=(
            "python train.py "
            "--pretrained-model ${{inputs.pretrained_model}} "
            "--data-root ${{inputs.data_root}} "
            "--model-dir ${{outputs.model}} "
            "--patch-size ${{search_space.patch_size}} "
            "--batch-size ${{search_space.batch_size}} "
            "--epochs ${{search_space.epochs}} "
            "--learning-rate ${{search_space.learning_rate}} "
            "--optimizer ${{search_space.optimizer}} "
            "--early-stopping-patience ${{search_space.early_stopping_patience}}"
        ),
        inputs={
            "pretrained_model": Input(type=AssetTypes.URI_FILE, path=latest_model.path),
            "data_root": Input(type=AssetTypes.URI_FOLDER, path=dataset.id),
        },
        outputs={"model": {"type": AssetTypes.URI_FOLDER}},
        environment=environment,
        compute="adsai-lambda-2",  # Primary compute target
        display_name="AxonRooter Hyperparameter Sweep",
    )

    # Configure hyperparameter search space
    base_command.search_space = {
        # Learning rate search space (log scale)
        "learning_rate": Uniform(min_value=0.0001, max_value=0.01),
        # Batch size options
        "batch_size": Choice(values=[8, 16, 32]),
        # Optimizer choices
        "optimizer": Choice(values=["adam", "sgd", "rmsprop"]),
        # Fixed parameters that work well
        "patch_size": Choice(values=[256]),  # Keep patch size fixed
        "epochs": Choice(values=[10]),  # Reasonable epoch count for sweep
        "early_stopping_patience": Choice(values=[3, 5]),  # Allow some variation
    }

    # Configure sweep settings
    base_command.sweep = {
        "sampling_algorithm": "random",  # Random sampling for efficiency
        "primary_metric": "final_val_f1",  # Optimize for validation F1 score
        "goal": "maximize",
    }

    # Sweep limits
    base_command.limits = {
        "max_total_trials": 25,  # Total number of hyperparameter combinations to try
        "max_concurrent_trials": 3,  # Run up to 3 trials simultaneously
        "timeout": 7200,  # 2 hours maximum per sweep
    }

    # Early termination policy to stop poorly performing runs
    base_command.early_termination = {
        "type": "bandit",
        "evaluation_interval": 2,  # Evaluate every 2 epochs
        "slack_factor": 0.1,  # Stop if 10% worse than best performing run
        "delay_evaluation": 5,  # Don't terminate until at least 5 epochs
    }

    return base_command


def submit_hyperparameter_sweep():
    """
    Submit the hyperparameter sweep job to Azure ML.

    Returns
    -------
    str
        Job name/ID of the submitted sweep
    """
    ml_client = get_ml_client()

    # Create the sweep job
    sweep_job = create_hyperparameter_sweep_job()

    # Submit the job
    print("🚀 Submitting hyperparameter sweep job...")
    submitted_job = ml_client.jobs.create_or_update(
        sweep_job, experiment_name="axonrooter_hyperparameter_sweep"
    )

    print(f"✅ Hyperparameter sweep submitted successfully!")
    print(f"Job name: {submitted_job.name}")
    print(f"Job URL: {submitted_job.studio_url}")
    print(f"Status: {submitted_job.status}")

    return submitted_job.name


def get_best_hyperparameters(job_name=None):
    """
    Retrieve the best hyperparameters from a completed sweep job.

    Parameters
    ----------
    job_name : str, optional
        Specific job name to query. If None, gets the latest completed sweep.

    Returns
    -------
    dict
        Dictionary containing the best hyperparameters and their performance
    """
    ml_client = get_ml_client()

    if job_name:
        job = ml_client.jobs.get(job_name)
    else:
        # Get the most recent completed hyperparameter sweep
        jobs = list(
            ml_client.jobs.list(experiment_name="axonrooter_hyperparameter_sweep")
        )
        completed_jobs = [j for j in jobs if j.status == "Completed"]
        if not completed_jobs:
            raise ValueError("No completed hyperparameter sweep jobs found")
        job = max(completed_jobs, key=lambda j: j.creation_context.created_at)

    # Get the best child run
    best_child = None
    best_metric = 0

    for child_job in ml_client.jobs.list(parent_job_name=job.name):
        if hasattr(child_job, "outputs") and child_job.outputs:
            # This would need to be adapted based on actual Azure ML SDK behavior
            metric_value = getattr(child_job, "final_val_f1", 0)
            if metric_value > best_metric:
                best_metric = metric_value
                best_child = child_job

    if not best_child:
        raise ValueError("No child jobs found or no metrics available")

    # Extract hyperparameters (this would need to be adapted to actual SDK structure)
    best_params = {
        "learning_rate": getattr(best_child, "learning_rate", None),
        "batch_size": getattr(best_child, "batch_size", None),
        "optimizer": getattr(best_child, "optimizer", None),
        "early_stopping_patience": getattr(best_child, "early_stopping_patience", None),
        "final_val_f1": best_metric,
        "job_name": best_child.name,
    }

    return best_params


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Azure ML Hyperparameter Sweep for AxonRooter"
    )
    parser.add_argument(
        "--action",
        choices=["submit", "get-best"],
        default="submit",
        help="Action to perform: submit new sweep or get best parameters",
    )
    parser.add_argument(
        "--job-name", type=str, help="Specific job name to query for best parameters"
    )

    args = parser.parse_args()

    if args.action == "submit":
        job_name = submit_hyperparameter_sweep()
        print(f"\n🎯 To check results later, run:")
        print(f"python hyperparameter_sweep.py --action get-best --job-name {job_name}")

    elif args.action == "get-best":
        try:
            best_params = get_best_hyperparameters(args.job_name)
            print("\n🏆 Best Hyperparameters Found:")
            for key, value in best_params.items():
                print(f"  {key}: {value}")
        except Exception as e:
            print(f"❌ Error retrieving best parameters: {e}")
            print("💡 Make sure the sweep job has completed successfully")
