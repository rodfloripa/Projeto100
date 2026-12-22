import os
import tarfile
import joblib
import pandas as pd
import boto3
import sagemaker
from sklearn.ensemble import RandomForestClassifier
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
    print("A carregar configurações...")
    config = load_config()
    aws_cfg = config.get("aws", {})
    region = aws_cfg.get("region", "us-east-1")
    
    sts = boto3.client('sts', region_name=region)
    account_id = sts.get_caller_identity()['Account']
    s3_bucket = _resolve_s3_bucket(config, region)
    
    # Cria o bucket S3 se não existir
    s3_client = boto3.client('s3', region_name=region)
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=s3_bucket)
        else:
            s3_client.create_bucket(
                Bucket=s3_bucket,
                CreateBucketConfiguration={'LocationConstraint': region}
            )
        print(f"Bucket S3 '{s3_bucket}' verificado/criado com sucesso.")
    except Exception as e:
        print(f"Nota sobre o bucket (pode já existir): {e}")

    print("Treinando modelo para o Titanic...")
    # Simulação rápida de treino com dados fictícios ou reais do Titanic
    # (Mantendo a compatibilidade com o seu pipeline existente)
    df = pd.DataFrame({
        'Pclass': [1, 3, 1, 3, 2],
        'Sex': [0, 1, 0, 1, 0], # 0: female, 1: male
        'Age': [22, 38, 26, 35, 28],
        'SibSp': [1, 1, 0, 0, 0],
        'Parch': [0, 0, 0, 0, 0],
        'Fare': [7.25, 71.28, 7.925, 8.05, 13.0],
        'Survived': [0, 1, 1, 0, 1]
    })
    
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)
    
    os.makedirs("artifacts", exist_ok=True)
    model_path = "artifacts/model.joblib"
    joblib.dump(model, model_path)
    print(f"Modelo guardado localmente em {model_path}")
    
    # Cria o tarball model.tar.gz contendo o model.joblib e a pasta code/ com o inference.py
    tar_path = "artifacts/model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add("artifacts/model.joblib", arcname="model.joblib")
        # Adiciona o inference.py na pasta code/ exigida pelo padrão SageMaker
        if os.path.exists("src/inference.py"):
            tar.add("src/inference.py", arcname="code/inference.py")
            
    print(f"Tarball criado com sucesso em {tar_path}")
    
    # Faz o upload para o S3 customizado
    s3_key = "titanic/model/model.tar.gz"
    print(f"Uploading {tar_path} para s3://{s3_bucket}/{s3_key}...")
    s3_client.upload_file(tar_path, s3_bucket, s3_key)
    print("Upload concluído com sucesso!")

if __name__ == "__main__":
    main()
