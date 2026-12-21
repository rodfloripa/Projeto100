import boto3
from src.config_loader import load_config

def main():
    print("A carregar configurações do config.yaml...")
    config = load_config()
    
    endpoint_name = config.get("sagemaker", {}).get("endpoint_name", "titanic-endpoint")
    region = config.get("aws", {}).get("region", "us-east-1")
    payload = config.get("inference", {}).get("sample_payload", "3,22.0,1,0,7.25,0")
    
    print(f"Conectando ao endpoint SageMaker '{endpoint_name}' na região {region}...")
    client = boto3.client('sagemaker-runtime', region_name=region)
    
    print("Enviando dados de teste...")
    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='text/csv',
        Body=payload
    )
    
    result = response['Body'].read().decode('utf-8')
    print("\n--- Resultado da Inferência ---")
    print(result)
    print("-------------------------------")

if __name__ == '__main__':
    main()
