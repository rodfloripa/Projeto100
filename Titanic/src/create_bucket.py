import yaml
import boto3
import os

def main():
    config_path = 'config.yaml'
    if not os.path.exists(config_path):
        print("Erro: config.yaml não encontrado.")
        return

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    bucket = cfg['aws']['s3_bucket']
    region = cfg['aws'].get('region', 'us-east-1')
    
    s3 = boto3.client('s3', region_name=region)
    
    try:
        s3.head_bucket(Bucket=bucket)
        print(f"Bucket {bucket} já existe.")
    except Exception:
        print(f"Criando bucket {bucket} na região {region}...")
        if region == 'us-east-1':
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={'LocationConstraint': region}
            )
        print(f"Bucket {bucket} criado com sucesso.")

if __name__ == '__main__':
    main()
