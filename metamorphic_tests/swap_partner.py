from pathlib import Path
import pandas as pd

def partner_swap():
    """Swap partner marital status in all CSVs in experiment_output and replace them."""

    output_dir = Path('data/03_experiment_input')
    csv_files = list(output_dir.glob('*.csv'))

    if not csv_files:
        print("No CSV files found, aborting")
        return

    print(f"Found {len(csv_files)} CSV files to process")

    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        print(f"Processing {csv_file.name}")

        if 'relatie_partner_huidige_partner___partner__gehuwd_' in df.columns:
            # Swap marital partner status
            df['relatie_partner_huidige_partner___partner__gehuwd_'] = \
                1 - df['relatie_partner_huidige_partner___partner__gehuwd_']

            # Replace the file
            df.to_csv(csv_file, index=False)
            print("swapped and saved")
        else:
            print("no marital partner status column found, skipping")

    print(f"\nCompleted processing {len(csv_files)} files")

if __name__ == "__main__":
    partner_swap()
