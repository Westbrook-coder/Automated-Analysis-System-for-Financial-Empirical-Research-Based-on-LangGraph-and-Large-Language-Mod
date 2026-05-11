#!/usr/bin/env python3
import sys
sys.path.insert(0, '/workspace/projects/src')

import pandas as pd

# Test data_processor.py code
print("Testing data_processor code...")
df = pd.read_csv('assets/test_panel_data.csv')
is_null_df = df.isnull()
has_any_nan = is_null_df.any().any()
print(f"has_any_nan type: {type(has_any_nan)}, value: {has_any_nan}")
print(f"bool(has_any_nan): {bool(has_any_nan)}")
print("✓ data_processor code works\n")

# Test visualization.py code
print("Testing visualization code...")
df_clean = df[['RD_Spend', 'ROA']].dropna()
selected_df = df_clean[['RD_Spend', 'ROA']]
corr_matrix = selected_df.corr()
print(f"corr_matrix type: {type(corr_matrix)}")
print(f"corr_matrix:\n{corr_matrix}")
correlation = float(corr_matrix.iloc[0, 1])
print(f"correlation: {correlation}")
print("✓ visualization code works\n")

print("All tests passed!")
