import boto3
import sagemaker
from sagemaker.model import Model
from sagemaker.sklearn.model import SKLearnModel
from src.config_loader import load_config

def _resolve_s3_bucket(cfg, region):
    import boto3
    cfg = cfg or {}
    bucket = (cfg.get("aws") or {}).get("s3_bucket", "")
    if not bucket or bucket == "seu-bucket-aqui":
        account_id = boto3.client("sts", region_name=region).get_caller_identity()["Account"]
        bucket = f"titanic-sagemaker-{region}-{account_id}"
    return bucket
def main():
    cfg = load_config()
    print("A carregar configurações...")
    config = load_config()
    
    aws_cfg = config.get("aws", {})
    sm_cfg = config.get("sagemaker", {})
    
    region = aws_cfg.get("region", "us-east-1")
    role_name = aws_cfg.get("role_name", "AmazonSageMaker-ExecutionRole")
    
    sts = boto3.client('sts', region_name=region)
    account_id = sts.get_caller_identity()['Account']
    
    s3_bucket = _resolve_s3_bucket(config, region)
    endpoint_name = sm_cfg.get("endpoint_name", "titanic-endpoint-v3")
    instance_type = "ml.m5.large"
    
    model_s3_key = sm_cfg.get("model_s3_key", "titanic/model/model.tar.gz")
    model_data_path = f"s3://{s3_bucket}/{model_s3_key}"
    
    image_uri = "683313688378.dkr.ecr.us-east-1.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
    
    print(f"Utilizando imagem ECR direta: {image_uri}")
    print(f"Modo CLOUD: Utilizando S3 -> {model_data_path}")
    
    role_arn = f"arn:aws:iam::{account_id}:role/{role_name}"
    sagemaker_session = sagemaker.Session(boto_session=boto3.Session(region_name=region))
    
    sm_client = boto3.client('sagemaker', region_name=region)
    
    # Limpa recursos anteriores para evitar conflitos
    for name in [endpoint_name, f"{endpoint_name}-config"]:
        try:
            sm_client.delete_endpoint(EndpointName=name)
        except Exception:
            pass
        try:
            sm_client.delete_endpoint_config(EndpointConfigName=name)
        except Exception:
            pass

    # Usando o Model genérico apontando diretamente para o S3 sem source_dir (evitando upload para bucket temporário)
    model = SKLearnModel(
        model_data=model_data_path,
        role=role_arn,
        entry_point="inference.py",
        source_dir="src",
        framework_version="1.2-1",
        py_version="py3",
        sagemaker_session=sagemaker_session,
    )

    print(f"A criar o endpoint na nuvem '{endpoint_name}' (Isto pode demorar alguns minutos)...")
    model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        container_startup_health_check_timeout=600,
        wait=True
    )
    print(f"Endpoint '{endpoint_name}' criado com sucesso na nuvem!")

if __name__ == "__main__":
    main()
