import time
import boto3
from botocore.exceptions import ClientError
from src.config_loader import load_config

def main():
    print("A carregar configurações do config.yaml para limpeza profunda...")
    try:
        config = load_config()
    except Exception as e:
        print(f"Aviso ao carregar config.yaml: {e}. Usando valores padrão.")
        config = {}
    
    aws_cfg = config.get("aws", {})
    sm_cfg = config.get("sagemaker", {})
    
    region = aws_cfg.get("region", "us-east-1")
    endpoint_name = sm_cfg.get("endpoint_name", "titanic-endpoint")
    
    sagemaker_client = boto3.client('sagemaker', region_name=region)
    
    # 1. Apagar o Endpoint (lendo por nome exato para garantir que apaga mesmo se estiver a criar)
    print(f"\n[1/3] Verificando e apagando o Endpoint: {endpoint_name}...")
    try:
        # Tenta apagar diretamente
        sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
        print(f"-> Comando de eliminação enviado para o endpoint '{endpoint_name}'.")
        
        # Opcional: aguardar alguns segundos caso esteja em 'Creating' para garantir a remoção
        print("A aguardar que a AWS processe a remoção do endpoint...")
        for _ in xrange(12) if 'xrange' in globals() else range(12):
            try:
                desc = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
                status = desc.get('EndpointStatus')
                print(f"   Estado atual: {status}...")
                time.sleep(5)
            except ClientError as e:
                if e.response['Error']['Code'] == 'ValidationException':
                    print("-> Endpoint totalmente eliminado com sucesso!")
                    break
                else:
                    raise e
    except ClientError as e:
        code = e.response['Error']['Code']
        if code in ['ValidationException', 'ResourceNotFound']:
            print(f"-> Endpoint '{endpoint_name}' não encontrado (já estava limpo).")
        else:
            print(f"-> Aviso ao eliminar endpoint: {e}")
            
    # 2. Apagar a Configuração do Endpoint
    print(f"\n[2/3] Apagando a Configuração do Endpoint: {endpoint_name}...")
    try:
        sagemaker_client.delete_endpoint_config(EndpointConfigName=endpoint_name)
        print(f"-> Configuração do Endpoint '{endpoint_name}' eliminada.")
    except ClientError:
        print(f"-> Configuração do Endpoint '{endpoint_name}' não encontrada ou já eliminada.")
        
    # 3. Apagar o Modelo SageMaker
    print(f"\n[3/3] Apagando o Modelo SageMaker: {endpoint_name}...")
    try:
        sagemaker_client.delete_model(ModelName=endpoint_name)
        print(f"-> Modelo SageMaker '{endpoint_name}' eliminado.")
    except ClientError:
        print(f"-> Modelo SageMaker '{endpoint_name}' não encontrado ou já eliminado.")

    # --- VERIFICAÇÃO FINAL DE SEGURANÇA ---
    print("\n==============================================")
    print("RELATÓRIO DE VERIFICAÇÃO FINAL NA AWS:")
    print("==============================================")
    
    remaining_endpoints = sagemaker_client.list_endpoints(NameContains=endpoint_name).get('Endpoints', [])
    remaining_configs = sagemaker_client.list_endpoint_configs(NameContains=endpoint_name).get('EndpointConfigs', [])
    remaining_models = sagemaker_client.list_models(NameContains=endpoint_name).get('Models', [])
    
    all_clear = True
    
    if remaining_endpoints:
        print(f"[!] ATENÇÃO: Ainda existem endpoints ativos: {[e['EndpointName'] for e in remaining_endpoints]}")
        all_clear = False
    else:
        print("[OK] Nenhum endpoint ativo encontrado.")
        
    if remaining_configs:
        print(f"[!] ATENÇÃO: Ainda existem configurações ativas: {[c['EndpointConfigName'] for c in remaining_configs]}")
        all_clear = False
    else:
        print("[OK] Nenhuma configuração de endpoint ativa encontrada.")
        
    if remaining_models:
        print(f"[!] ATENÇÃO: Ainda existem modelos registados: {[m['ModelName'] for m in remaining_models]}")
        all_clear = False
    else:
        print("[OK] Nenhum modelo SageMaker registado encontrado.")
        
    print("==============================================")
    if all_clear:
        print("SUCESSO: Tudo limpo! Nenhum recurso gerador de custos permanece ativo na AWS.")
    else:
        print("AVISO: Alguns recursos ainda estão a ser eliminados em segundo plano pela AWS.")
    print("==============================================")

if __name__ == '__main__':
    main()
