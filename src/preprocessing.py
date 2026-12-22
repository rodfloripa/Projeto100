import pandas as pd
from sklearn.model_selection import train_test_split
from src.config_loader import DataConfig

class TitanicDataTransformer:
    def __init__(self, config: DataConfig):
        self.config = config

    def transform(self):
        print(f"A carregar dados brutos de: {self.config.raw_path}")
        df = pd.read_csv(self.config.raw_path)
        
        # Engenharia de atributos básica
        df['Age'] = df['Age'].fillna(df['Age'].median())
        df['Fare'] = df['Fare'].fillna(df['Fare'].median())
        df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
        
        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
        X = df[features]
        y = df[self.config.target_column]
        
        return train_test_split(
            X, y, 
            test_size=self.config.test_size, 
            random_state=self.config.random_state
        )
