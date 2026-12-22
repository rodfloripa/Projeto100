import os
import sys
import boto3
import yaml

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.config_loader import load_config


def main():
    config_path = os.path.join(ROOT_DIR, "config.yaml")
    cfg = load_config(config_path)

    aws_cfg = cfg["aws"]
    region = aws_cfg["region"]
    current_bucket = aws_cfg.get("s3_bucket", "")

    sts = boto3.client("sts", region_name=region)
    account_id = sts.get_caller_identity()["Account"]

    if not current_bucket or current_bucket == "seu-bucket-aqui":
        bucket = f"titanic-sagemaker-{region}-{account_id}"
    else:
        bucket = current_bucket

    print(f"Verificando/criando bucket {bucket} na região {region}...")
    s3 = boto3.client("s3", region_name=region)

    try:
        s3.head_bucket(Bucket=bucket)
        print(f"Bucket {bucket} já existe e está acessível.")
    except Exception:
        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
        print(f"Bucket {bucket} criado com sucesso.")

    if cfg["aws"].get("s3_bucket") != bucket:
        cfg["aws"]["s3_bucket"] = bucket
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        print(f"config.yaml atualizado com s3_bucket: {bucket}")


if __name__ == "__main__":
    main()
