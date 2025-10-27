from azure.ai.ml.entities import Environment

custom_env = Environment(
    name="cv_env_inline",
    image="mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04",
    version="1",
    conda_file="AzureML/environment.yml",
)
