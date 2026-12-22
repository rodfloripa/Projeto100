import io
import json
import os
import joblib
import pandas as pd


def model_fn(model_dir):
    """Carrega o modelo joblib salvo na raiz de /opt/ml/model."""
    model_path = os.path.join(model_dir, "model.joblib")
    return joblib.load(model_path)


def input_fn(request_body, request_content_type):
    """Deserializa JSON ou CSV (sem cabeçalho) em DataFrame."""
    if request_content_type == "application/json":
        data = json.loads(request_body)
        if isinstance(data, dict):
            return pd.DataFrame([data])
        return pd.DataFrame(data)

    if request_content_type in ("text/csv", "text/csv; charset=utf-8"):
        body = request_body.decode("utf-8") if isinstance(request_body, bytes) else request_body
        return pd.read_csv(io.StringIO(body.strip()), header=None)

    raise ValueError(f"Unsupported content type: {request_content_type}")


def _align_features(df, model):
    names = getattr(model, "feature_names_in_", None)
    if names is None and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            if hasattr(step, "feature_names_in_"):
                names = step.feature_names_in_
                break

    if names is None:
        return df

    expected = list(names)
    if len(df.columns) == len(expected):
        df = df.copy()
        df.columns = expected
        return df

    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing expected features: {missing}. Got columns: {list(df.columns)}"
        )
    return df[expected]


def predict_fn(input_data, model):
    """Executa a inferência alinhando features quando necessário."""
    aligned = _align_features(input_data, model)
    return model.predict(aligned)


def output_fn(prediction, content_type):
    """Serializa a resposta em JSON."""
    payload = json.dumps({"prediction": prediction.tolist()})
    return payload, "application/json"
