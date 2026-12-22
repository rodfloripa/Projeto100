import os
import joblib
import xgboost as xgb


class ReproducibleTrainer:

    def __init__(self, config):
        self.config = config

    def train(self, X_train, y_train):
        params = self.config.params

        model = xgb.XGBClassifier(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
            learning_rate=params.learning_rate,
            random_state=42,
            eval_metric="logloss"
        )

        model.fit(X_train, y_train)

        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(model, "artifacts/model.joblib")

        print("Modelo salvo em artifacts/model.joblib")

        return model
