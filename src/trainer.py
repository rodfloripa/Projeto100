import os
import joblib
import xgboost as xgb


class ReproducibleTrainer:

    def __init__(self, config):
        self.config = config

    def train(self, X_train, y_train):
        params = self.config.params
        paths = self.config.paths

        model = xgb.XGBClassifier(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
            learning_rate=params.learning_rate,
            random_state=params.random_state,
            eval_metric=params.eval_metric,
        )

        model.fit(X_train, y_train)

        os.makedirs(paths.artifacts_dir, exist_ok=True)
        model_path = os.path.join(paths.artifacts_dir, paths.model_filename)
        joblib.dump(model, model_path)

        print(f"Modelo salvo em {model_path}")
        return model
