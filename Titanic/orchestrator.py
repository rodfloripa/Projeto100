from pathlib import Path
from src.config_loader import AppConfig
from src.preprocessing import TitanicDataTransformer
from src.train import ReproducibleTrainer
from sklearn.metrics import accuracy_score

def main():
    # 1. Carregar configuração validada
    config_path = Path("config/config.yaml")
    config = AppConfig.from_yaml(config_path)
    print("Configuração carregada e validada com sucesso via Pydantic!")

    # 2. Transformar dados
    transformer = TitanicDataTransformer(config.data)
    X_train, X_test, y_train, y_test = transformer.transform()

    # 3. Treinar modelo
    trainer = ReproducibleTrainer(config.model)
    model = trainer.train(X_train, y_train)

    # 4. Avaliar
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Pipeline executado com sucesso! Acurácia no teste: {acc:.4f}")

if __name__ == "__main__":
    main()
