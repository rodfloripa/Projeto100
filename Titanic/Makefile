.PHONY: setup create-bucket train deploy-endpoint test-api clean destroy

# Instalação e configuração do ambiente virtual
setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

# Cria o bucket S3 e atualiza o config.yaml com o Account ID dinâmico
create-bucket:
	.venv/bin/python src/create_bucket.py

# Treina o modelo RandomForest do Titanic e faz o upload do model.tar.gz para o S3
train: create-bucket
	.venv/bin/python src/train_and_upload.py

# Realiza o deploy do endpoint (pode ser executado após o train)
deploy-endpoint: train
	.venv/bin/python deploy_endpoint.py

# Testa o endpoint com uma requisição de exemplo
test-api:
	.venv/bin/python src/test_endpoint.py

# Limpa arquivos temporários locais (artifacts, cache, etc)
clean:
	rm -rf artifacts/ __pycache__/ src/__pycache__/ *.tar.gz

# Remove o endpoint da AWS e limpa recursos para evitar custos
destroy:
	.venv/bin/python -c "import boto3; client = boto3.client('sagemaker'); client.delete_endpoint(EndpointName='titanic-endpoint')" 2>/dev/null || true
