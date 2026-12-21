import boto3

def cleanup():
    region = "us-east-1"
    sm_client = boto3.client('sagemaker', region_name=region)
    s3_client = boto3.client('s3', region_name=region)
    sts = boto3.client('sts', region_name=region)
    
    account_id = sts.get_caller_identity()['Account']
    s3_bucket = f"titanic-model-bucket-{account_id}"
    
    print("A iniciar a limpeza dos recursos na AWS...")
    
    # 1. Apagar Endpoints do SageMaker
    endpoints_to_delete = ["titanic-endpoint", "titanic-endpoint-v2", "titanic-endpoint-v3"]
    for ep in endpoints_to_delete:
        try:
            print(f"A apagar endpoint: {ep}...")
            sm_client.delete_endpoint(EndpointName=ep)
            print(f"Endpoint {ep} apagado com sucesso.")
        except Exception as e:
            print(f"Endpoint {ep} não encontrado ou já apagado: {e}")

    # 2. Apagar Configurações de Endpoint
    for cfg in endpoints_to_delete:
        try:
            print(f"A apagar config de endpoint: {cfg}...")
            sm_client.delete_endpoint_config(EndpointConfigName=cfg)
            print(f"Config {cfg} apagada com sucesso.")
        except Exception as e:
            print(f"Config {cfg} não encontrada: {e}")

    # 3. Apagar Modelos do SageMaker
    models_to_delete = ["titanic-model-v3"]
    for model in models_to_delete:
        try:
            print(f"A apagar modelo SageMaker: {model}...")
            sm_client.delete_model(ModelName=model)
            print(f"Modelo {model} apagado com sucesso.")
        except Exception as e:
            print(f"Modelo {model} não encontrado: {e}")

    # 4. Esvaziar e apagar o Bucket S3 customizado
    try:
        print(f"A verificar o bucket S3: {s3_bucket}...")
        # Lista e apaga todos os objetos dentro do bucket
        objects = s3_client.list_objects_v2(Bucket=s3_bucket)
        if 'Contents' in objects:
            delete_keys = [{'Key': obj['Key']} for obj in objects['Contents']]
            print(f"A apagar {len(delete_keys)} ficheiros do S3...")
            s3_client.delete_objects(
                Bucket=s3_bucket,
                Delete={'Objects': delete_keys}
            )
        
        # Apaga o bucket vazio
        print(f"A apagar o bucket S3 {s3_bucket}...")
        s3_client.delete_bucket(Bucket=s3_bucket)
        print(f"Bucket {s3_bucket} apagado com sucesso.")
    except Exception as e:
        print(f"Erro ao apagar bucket S3 (pode já estar vazio ou não existir): {e}")

    print("Limpeza concluída com sucesso! Todos os recursos do projeto foram removidos da AWS.")

if __name__ == "__main__":
    cleanup()
