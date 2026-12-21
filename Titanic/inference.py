import os
import joblib
import json
import pandas as pd

def model_fn(model_dir):
    """Carrega o modelo joblib descompactado pelo SageMaker a partir do model.tar.gz"""
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)

def input_fn(request_body, request_content_type):
    """Processa o payload de entrada (JSON para DataFrame)"""
    if request_content_type == "application/json":
        if isinstance(request_body, bytes):
            request_body = request_body.decode('utf-8')
        
        # Tenta carregar o JSON (suporta dict único ou lista)
        data_json = json.loads(request_body)
        if isinstance(data_json, dict):
            data = pd.DataFrame([data_json])
        else:
            data = pd.DataFrame(data_json)
        return data
    raise ValueError(f"Content-type não suportado: {request_content_type}")

def predict_fn(input_data, model):
    """Realiza a predição usando o modelo carregado"""
    predictions = model.predict(input_data)
    return predictions

def output_fn(prediction, accept="application/json"):
    """Formata a saída para o cliente em JSON válido"""
    prediction_list = prediction.tolist() if hasattr(prediction, "tolist") else list(prediction)
    response_body = json.dumps({"predictions": prediction_list})
    return response_body, "application/json"
