import boto3
import json
import yaml

def main():
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)
    
    role_name = cfg['aws']['role_name']
    bucket_name = cfg['aws']['s3_bucket']
    
    iam = boto3.client('iam')
    
    trust_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {
                    "Service": "sagemaker.amazonaws.com"
                },
                "Action": "sts:AssumeRole"
            }
        ]
    }
    
    try:
        response = iam.get_role(RoleName=role_name)
        role_arn = response['Role']['Arn']
        print(f"IAM Role '{role_name}' já existe: {role_arn}")
        # Atualizar trust policy se necessário
        iam.update_assume_role_policy(
            RoleName=role_name,
            PolicyDocument=json.dumps(trust_policy)
        )
    except iam.exceptions.NoSuchEntityException:
        print(f"Criando IAM Role '{role_name}'...")
        response = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust_policy),
            Description='Role para execução do SageMaker no Titanic Pipeline'
        )
        role_arn = response['Role']['Arn']
    
    # Política de acesso ao S3 e SageMaker Full Access
    s3_policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:ListBucket",
                    "s3:DeleteObject"
                ],
                "Resource": [
                    f"arn:aws:s3:::{bucket_name}",
                    f"arn:aws:s3:::{bucket_name}/*"
                ]
            },
            {
                "Effect": "Allow",
                "Action": [
                    "sagemaker:*",
                    "cloudwatch:PutMetricData",
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents"
                ],
                "Resource": "*"
            }
        ]
    }
    
    policy_name = f"{role_name}-S3Policy"
    print(f"Aplicando política inline '{policy_name}' para o bucket {bucket_name}...")
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName=policy_name,
        PolicyDocument=json.dumps(s3_policy)
    )
    print("IAM Role configurada com sucesso!")

if __name__ == "__main__":
    main()
