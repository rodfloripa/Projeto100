.PHONY: setup create-bucket train deploy-endpoint test-api clean destroy

PYTHON := .venv/bin/python
ENV_RUN := PYTHONPATH=. $(PYTHON)

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

create-bucket:
	$(ENV_RUN) src/create_bucket.py

train: create-bucket
	$(ENV_RUN) src/train_and_upload.py

deploy-endpoint: train
	$(ENV_RUN) deploy_endpoint.py

test-api:
	$(ENV_RUN) src/test_endpoint.py

clean:
	rm -rf artifacts/ __pycache__/ src/__pycache__/ *.tar.gz

destroy:
	$(ENV_RUN) -c "import boto3; from src.config_loader import load_config; cfg = load_config(); boto3.client('sagemaker', region_name=cfg['aws']['region']).delete_endpoint(EndpointName=cfg['sagemaker']['endpoint_name'])" 2>/dev/null || true
