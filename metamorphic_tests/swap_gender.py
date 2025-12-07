from pathlib import Path
import pandas as pd

def gender_swap():
    """Swap gender in all CSVs in experiment_output and replace them."""

    output_dir = Path('data/03_experiment_input')
    csv_files = list(output_dir.glob('*.csv'))

    if not csv_files:
        print("No CSV files found, aborting")
        return

    print(f"Found {len(csv_files)} CSV files to process")

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        print(f"Processing {csv_file.name}")

        if 'persoon_geslacht_vrouw' in df.columns:
            # Swap gender (0 -> 1, 1 -> 0)
            df['persoon_geslacht_vrouw'] = 1 - df['persoon_geslacht_vrouw']

            # Replace the file
            df.to_csv(csv_file, index=False)
            print("swapped and saved")
        else:
            print("no gender column found, skipping")

    print(f"\nCompleted processing {len(csv_files)} files")

if __name__ == "__main__":
    gender_swap()
