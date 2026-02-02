#!/usr/bin/env python3
"""
Script to split the investigation_train_large_checked.csv dataset 
into training and test sets.
"""

import pandas as pd
import os
from sklearn.model_selection import train_test_split

# Paths
INPUT_FILE = 'assignment_1/data/investigation_train_large_checked.csv'
OUTPUT_DIR = 'assignment_1/data'
TRAIN_FILE = os.path.join(OUTPUT_DIR, 'investigation_train.csv')
TEST_FILE = os.path.join(OUTPUT_DIR, 'investigation_test.csv')

# Split ratio
TEST_SIZE = 0.2
RANDOM_STATE = 42

def main():
    print(f"Loading data from {INPUT_FILE}...")
    df = pd.read_csv(INPUT_FILE)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.shape[1]}")
    print(f"Rows: {df.shape[0]}")
    
    # Split the data
    print(f"\nSplitting data with test_size={TEST_SIZE} and random_state={RANDOM_STATE}...")
    train_df, test_df = train_test_split(
        df, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=df['checked'] if 'checked' in df.columns else None
    )
    
    print(f"Train set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")
    
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save the splits
    print(f"\nSaving train set to {TRAIN_FILE}...")
    train_df.to_csv(TRAIN_FILE, index=False)
    
    print(f"Saving test set to {TEST_FILE}...")
    test_df.to_csv(TEST_FILE, index=False)
    
    print("\nData split completed successfully!")
    print(f"Train set: {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Test set: {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    # Show class distribution if 'checked' column exists
    if 'checked' in df.columns:
        print("\nClass distribution in original data:")
        print(df['checked'].value_counts(normalize=True))
        print("\nClass distribution in train set:")
        print(train_df['checked'].value_counts(normalize=True))
        print("\nClass distribution in test set:")
        print(test_df['checked'].value_counts(normalize=True))

if __name__ == '__main__':
    main()
