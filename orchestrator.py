import os
import tarfile
import boto3
import pandas as pd
from src.config_loader import load_config
from src.trainer import ReproducibleTrainer


def build_training_data(config):
    data_cfg = getattr(config, "data", None)
    if data_cfg and getattr(data_cfg, "train_csv", None) and os.path.exists(data_cfg.train_csv):
        df = pd.read_csv(data_cfg.train_csv)
        target_col = getattr(data_cfg, "target_col", "Survived")
        return df.drop(columns=[target_col]), df[target_col]

    df = pd.DataFrame({
        "Pclass": [1, 3, 1, 3, 2],
        "Sex": [0, 1, 0, 1, 0],
        "Age": [22, 38, 26, 35, 28],
        "SibSp": [1, 1, 0, 0, 0],
        "Fare": [7.25, 71.28, 7.925, 8.05, 13.0],
        "Survived": [0, 1, 1, 0, 1],
    })
    return df.drop(columns=["Survived"]), df["Survived"]


def package_and_upload_model(config):
    aws_cfg = config.aws
    sm_cfg = config.sagemaker
    paths_cfg = config.paths

    region = aws_cfg.region
    sts = boto3.client("sts", region_name=region)
    account_id = sts.get_caller_identity()["Account"]

    s3_bucket = (
        aws_cfg.s3_bucket
        if getattr(aws_cfg, "s3_bucket", None) and aws_cfg.s3_bucket != "seu-bucket-aqui"
        else f"{getattr(aws_cfg, 'bucket_prefix', 'titanic-model-bucket')}-{account_id}"
    )

    s3_client = boto3.client("s3", region_name=region)
    try:
        if region == "us-east-1":
            s3_client.create_bucket(Bucket=s3_bucket)
        else:
            s3_client.create_bucket(
                Bucket=s3_bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
    except Exception:
        pass

    model_path = os.path.join(paths_cfg.artifacts_dir, paths_cfg.model_filename)
    tar_path = os.path.join(paths_cfg.artifacts_dir, paths_cfg.tar_filename)

    inference_src = (
        "src/inference.py" if os.path.exists("src/inference.py") else "inference.py"
    )

    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(model_path, arcname=paths_cfg.model_filename)
        if os.path.exists(inference_src):
            tar.add(inference_src, arcname="code/inference.py")

    s3_client.upload_file(tar_path, s3_bucket, sm_cfg.model_s3_key)
    print(f"Artefato enviado para s3://{s3_bucket}/{sm_cfg.model_s3_key}")


def main():
    config = load_config(as_object=True)

    X_train, y_train = build_training_data(config)
    trainer = ReproducibleTrainer(config)
    trainer.train(X_train, y_train)

    package_and_upload_model(config)

    if getattr(getattr(config, "sagemaker", None), "deploy_on_run", True):
        import deploy_endpoint
        deploy_endpoint.main()


if __name__ == "__main__":
    main()
