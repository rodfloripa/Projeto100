import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker import image_uris
from src.config_loader import load_config

def main():
    print("A carregar configurações...")
    config = load_config()
    
    aws_cfg = config.get("aws", {})
    sm_cfg = config.get("sagemaker", {})
    
    region = aws_cfg.get("region", "us-east-1")
    role_name = aws_cfg.get("role_name", "AmazonSageMaker-ExecutionRole")
    
    sts = boto3.client('sts', region_name=region)
    account_id = sts.get_caller_identity()['Account']
    
    s3_bucket = f"titanic-model-bucket-{account_id}"
    endpoint_name = sm_cfg.get("endpoint_name", "titanic-endpoint-v2") # Usando um nome novo para evitar conflito
    instance_type = "ml.m5.large"
    
    model_s3_key = sm_cfg.get("model_s3_key", "titanic/model/model.tar.gz")
    model_data_path = f"s3://{s3_bucket}/{model_s3_key}"
    
    # Usar a imagem genérica de Python do SageMaker em vez do container restrito de Scikit-Learn
    image_uri = image_uris.retrieve(
        framework="python",
        region=region,
        version="3.10"
    )
    
    print(f"Imagem Python genérica obtida: {image_uri}")
    
    role_arn = f"arn:aws:iam::{account_id}:role/{role_name}"
    sagemaker_session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    
    sm_client = boto3.client('sagemaker', region_name=region)
    try:
        sm_client.delete_endpoint(EndpointName=endpoint_name)
    except Exception:
        pass
    try:
        sm_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
    except Exception:
        pass

    model = Model(
        model_data=model_data_path,
        role=role_arn,
        image_uri=image_uri,
        entry_point="inference.py",
        source_dir="src",
        sagemaker_session=sagemaker_session
    )

    print(f"A criar o endpoint na nuvem '{endpoint_name}'...")
    model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        container_startup_health_check_timeout=600,
        wait=True
    )
    print(f"Endpoint '{endpoint_name}' criado com sucesso!")

if __name__ == "__main__":
    main()
