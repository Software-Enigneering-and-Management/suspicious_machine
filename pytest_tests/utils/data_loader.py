import pandas as pd


class DataLoader:
    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.data = None
        self.features = None
        self.target = None

    def load_csv(self) -> pd.DataFrame:
        self.data = pd.read_csv(self.csv_path)
        self.target = self.data['checked']

        feature_cols = [col for col in self.data.columns if col not in ['Ja', 'Nee', 'checked']]
        self.features = self.data[feature_cols]

        return self.data

    def validate_schema(self) -> bool:
        required_cols = ['persoon_geslacht_vrouw', 'relatie_kind_heeft_kinderen', 'checked']
        missing = [col for col in required_cols if col not in self.data.columns]
        if missing:
            return False
        return True

    def get_features(self) -> pd.DataFrame:
        return self.features

    def get_target(self) -> pd.Series:
        return self.target
