import os
import joblib
import pandas as pd
import json
from flask import Flask, request, jsonify

app = Flask(__name__)

# Variável global para armazenar o modelo carregado em memória
model = None

def model_fn(model_dir):
    """Carrega o modelo joblib salvo durante o treino."""
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)

def input_fn(request_body, request_content_type):
    """Deserializa o payload JSON enviado na requisição."""
    if request_content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, dict):
            return pd.DataFrame([data])
        return pd.DataFrame(data)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Realiza a predição usando o modelo Scikit-Learn."""
    return model.predict(input_data)

def output_fn(prediction, content_type):
    """Serializa o resultado da predição para JSON."""
    return json.dumps({"prediction": prediction.tolist()}), "application/json"

# Carrega o modelo no arranque do container (procurando no diretório padrão do SageMaker /opt/ml/model)
@app.before_first_request
def load_model_once():
    global model
    model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
    model = model_fn(model_dir)

@app.route("/ping", methods=["GET"])
def ping():
    """Rota de Health Check exigida pelo SageMaker."""
    global model
    # Se o modelo já foi carregado ou se consegue carregar, responde 200 OK
    if model is not None or os.path.exists(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")):
        return jsonify({"status": "Healthy"}), 200
    return jsonify({"status": "Unhealthy"}), 500

@app.route("/invocations", methods=["POST"])
def invocations():
    """Rota de Inferência exigida pelo SageMaker."""
    global model
    if model is None:
        model_dir = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
        model = model_fn(model_dir)
        
    try:
        content_type = request.content_type or "application/json"
        body = request.data.decode("utf-8")
        
        # Executa o pipeline padrão do SageMaker
        data = input_fn(body, content_type)
        prediction = predict_fn(data, model)
        result_body, result_mime = output_fn(prediction, "application/json")
        
        return result_body, 200, {"Content-Type": result_mime}
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    # O SageMaker envia requisições para a porta 8080
    app.run(host="0.0.0.0", port=8080)
