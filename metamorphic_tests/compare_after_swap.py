"""
Metamorphic tests, for checking (undesired) output changes based on parameter changes
"""

import pandas as pd
from pathlib import Path

def compare():
    """Compare risk scores before and after gender swap."""

    output_dir = Path('data/04_experiment_output')
    csv_files = list(output_dir.glob('*.csv'))

    if not csv_files:
        print("No CSV files found")
        return

    print(f"Found {len(csv_files)} files\n")

    all_scores = []

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)

        # Skip if no risk scores
        if 'Ja' not in df.columns:
            continue

        print(f"{csv_file.name}:")
        print(f"  Mean risk score: {df['Ja'].mean():.4f}")
        print(f"  Max risk score:  {df['Ja'].max():.4f}")
        print(f"  Min risk score:  {df['Ja'].min():.4f}\n")

        all_scores.extend(df['Ja'].tolist())

    print(f"OVERALL (across all {len(csv_files)} files):")
    print(f"Total records: {len(all_scores)}")
    print(f"Mean risk score: {sum(all_scores)/len(all_scores):.4f}")
    print(f"Max risk score: {max(all_scores):.4f}")
    print(f"Min risk score: {min(all_scores):.4f}")

if __name__ == "__main__":
    compare()
