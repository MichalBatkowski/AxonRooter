import json
import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.hooks.base import BaseHook
from airflow.operators.python import PythonOperator
from azure.ai.ml import Input, MLClient, Output, dsl
from azure.ai.ml.constants import AssetTypes
from azure.identity import ClientSecretCredential

# === Constants ===
DATA_ASSET_NAME = "bigger-segmentation-dataset-only-roots"
HYPERPARAMETER_STORE_PATH = "/opt/airflow/AxonRooter/best_hyperparameters.json"

# Default hyperparameters (used if monthly sweep hasn't run yet)
DEFAULT_HYPERPARAMETERS = {
    "learning_rate": 0.001,
    "batch_size": 16,
    "optimizer": "adam",
    "early_stopping_patience": 3,
    "epochs": 10,
}

# === DAG Default Args ===
default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "start_date": datetime(2025, 1, 1),
}


def load_best_hyperparameters():
    """
    Load the best hyperparameters from the monthly hyperparameter sweep.

    Returns
    -------
    dict
        Dictionary containing the best hyperparameters, or defaults if not available
    """
    try:
        if os.path.exists(HYPERPARAMETER_STORE_PATH):
            with open(HYPERPARAMETER_STORE_PATH, "r") as f:
                best_params = json.load(f)

            print(f"🎯 Using optimal hyperparameters from monthly sweep:")
            print(f"   Learning Rate: {best_params.get('learning_rate', 'N/A')}")
            print(f"   Batch Size: {best_params.get('batch_size', 'N/A')}")
            print(f"   Optimizer: {best_params.get('optimizer', 'N/A')}")
            print(
                f"   Early Stopping Patience: {best_params.get('early_stopping_patience', 'N/A')}"
            )
            print(f"   Best F1 Score: {best_params.get('final_val_f1', 'N/A')}")
            print(f"   From Sweep: {best_params.get('sweep_job_name', 'N/A')}")

            return best_params
        else:
            print(f"⚠️  No hyperparameter file found at {HYPERPARAMETER_STORE_PATH}")
            print(f"📋 Using default hyperparameters for training")
            return DEFAULT_HYPERPARAMETERS

    except Exception as e:
        print(f"❌ Error loading hyperparameters: {e}")
        print(f"📋 Falling back to default hyperparameters")
        return DEFAULT_HYPERPARAMETERS


def run_pipeline():
    # Load Azure ML connection credentials
    conn = BaseHook.get_connection("azure_ml_conn")
    extra = conn.extra_dejson

    credential = ClientSecretCredential(
        tenant_id=extra["tenant_id"],
        client_id=extra["client_id"],
        client_secret=extra["client_secret"],
    )

    ml_client = MLClient(
        credential=credential,
        subscription_id=extra["subscription_id"],
        resource_group_name=extra["resource_group"],
        workspace_name=extra["workspace_name"],
    )

    # Get the latest version of the user-uploaded dataset (already registered by the app)
    dataset = ml_client.data.get(name=DATA_ASSET_NAME, label="latest")

    # Load best hyperparameters from monthly sweep
    best_hyperparams = load_best_hyperparameters()

    # Load components (using updated version with hyperparameter support)
    train_component = ml_client.components.get("train2", version="6")
    eval_component = ml_client.components.get("evaluate2", version="2")
    register_component = ml_client.components.get("register2", version="2")

    pretrained_model = ml_client.models.get(name="axonrooter-finetuned", version="8")

    @dsl.pipeline(
        compute="adsai-lambda-2",
        description="Weekly retraining pipeline with optimal hyperparameters",
    )
    def retraining_pipeline():
        # Create training component inputs with optimal hyperparameters
        train_inputs = {
            "data_root": Input(type=AssetTypes.URI_FOLDER, path=dataset.id),
            "pretrained_model": Input(
                type=AssetTypes.URI_FILE, path=pretrained_model.path
            ),
        }

        # Add hyperparameters if the component supports them
        # Note: This assumes the train2 component has been updated to accept these parameters
        # If not, you would need to update the component definition as well
        if "learning_rate" in best_hyperparams:
            train_inputs["learning_rate"] = best_hyperparams["learning_rate"]
        if "batch_size" in best_hyperparams:
            train_inputs["batch_size"] = best_hyperparams["batch_size"]
        if "optimizer" in best_hyperparams:
            train_inputs["optimizer"] = best_hyperparams["optimizer"]
        if "early_stopping_patience" in best_hyperparams:
            train_inputs["early_stopping_patience"] = best_hyperparams[
                "early_stopping_patience"
            ]
        if "epochs" in best_hyperparams:
            train_inputs["epochs"] = best_hyperparams.get("epochs", 10)

        train = train_component(**train_inputs)

        eval = eval_component(
            model=train.outputs.model,  # <-- use correct output name
            data=Input(
                type=AssetTypes.URI_FOLDER,
                path="azureml:bigger-test-segmentation-dataset-only-roots:1",
            ),
            # accuracy=Output(type=AssetTypes.URI_FOLDER),  # <-- match output name if needed
        )

        # Create enhanced tags with hyperparameter information
        enhanced_tags = {
            "experiment": "weekly-retrain-with-optimal-hyperparams",
            "learning_rate": str(best_hyperparams.get("learning_rate", "default")),
            "batch_size": str(best_hyperparams.get("batch_size", "default")),
            "optimizer": str(best_hyperparams.get("optimizer", "default")),
            "hyperparameter_source": (
                "monthly_sweep"
                if os.path.exists(HYPERPARAMETER_STORE_PATH)
                else "defaults"
            ),
            "sweep_job": best_hyperparams.get("sweep_job_name", "none"),
        }

        register = register_component(
            model=train.outputs.model,
            accuracy=eval.outputs.accuracy,
            tags=json.dumps(enhanced_tags),
        )
        return register

    # Submit the pipeline with enhanced experiment tracking
    job = retraining_pipeline()
    submitted_job = ml_client.jobs.create_or_update(
        job, experiment_name="axonrooter_weekly_retrain"
    )

    print("🚀 Submitted weekly retraining pipeline job with optimal hyperparameters!")
    print(f"📊 Job name: {submitted_job.name}")
    print(f"🎯 Using hyperparameters:")
    for key, value in best_hyperparams.items():
        if key not in [
            "job_name",
            "sweep_job_name",
            "extraction_timestamp",
            "experiment_name",
        ]:
            print(f"   {key}: {value}")

    return submitted_job.name


# === DAG Definition ===
with DAG(
    dag_id="axonrooter_weekly_retraining",
    default_args=default_args,
    description="Weekly retraining with optimal hyperparameters from monthly sweeps",
    schedule_interval="@weekly",
    catchup=False,
    tags=["axonrooter", "azureml", "retraining", "optimized"],
) as dag:
    step_run_pipeline = PythonOperator(
        task_id="run_retraining_pipeline",
        python_callable=run_pipeline,
    )

    step_run_pipeline
