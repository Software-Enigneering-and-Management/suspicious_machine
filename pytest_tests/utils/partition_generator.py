import pandas as pd
from typing import Dict


class PartitionGenerator:
    def __init__(self, data: pd.DataFrame):
        self.data = data

    def create_gender_partitions(self) -> Dict[str, pd.DataFrame]:
        women = self.data[self.data['persoon_geslacht_vrouw'] == 1].copy()
        men = self.data[self.data['persoon_geslacht_vrouw'] == 0].copy()

        return {'women': women, 'men': men}

    def create_neighborhood_partitions(self) -> Dict[str, pd.DataFrame]:
        neighborhood_cols = [col for col in self.data.columns if col.startswith('adres_recentste_wijk_')]

        partitions = {}

        for col in neighborhood_cols:
            neighborhood_name = col.replace('adres_recentste_wijk_', '')
            partition_data = self.data[self.data[col] == 1].copy()

            if len(partition_data) > 0:
                partitions[neighborhood_name] = partition_data

        return partitions

    def create_family_partitions(self) -> Dict[str, pd.DataFrame]:
        has_children = self.data[self.data['relatie_kind_heeft_kinderen'] == 1].copy()
        no_children = self.data[self.data['relatie_kind_heeft_kinderen'] == 0].copy()

        return {'has_children': has_children, 'no_children': no_children}
