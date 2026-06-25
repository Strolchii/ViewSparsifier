import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Seed for reproducibility
seed = 42

# File paths
meta_file = 'wheat_fixed.csv'
input_path = './data/csv files/cleaned/'
output_path = './data/csv files/splits/'

# Target evaluation ratio (20% of total data)
eval_target_ratio = 0.20
eval_target_ratio_abw = 0.025

# Load the CSV file
df = pd.read_csv(os.path.join(input_path, meta_file))

# Helper function to extract a grouping level from a path
def extract_group(path, level):
    parts = path.strip('/').split('/')
    return '/'.join(parts[:level]) if len(parts) >= level else path

# --- Step 1: Primary split by mustard/pX (level=2) ---
# Create a grouping column at the p-level
df['group_p'] = df['dir_path'].apply(lambda x: extract_group(x, level=2))
unique_p_groups = df['group_p'].unique()

# Split the unique p-level groups based on the desired evaluation ratio
if len(unique_p_groups) > 1:
    train_p, eval_p = train_test_split(unique_p_groups, test_size=eval_target_ratio, random_state=seed)
    # Assign rows to train and evaluation sets based on these groups
    train_df = df[df['group_p'].isin(train_p)].copy()
    eval_df  = df[df['group_p'].isin(eval_p)].copy()
else:
    # If there is only one p-level group, assign all samples to the eval set
    train_df = df.iloc[0:0].copy() # Create empty train_df
    eval_df = df.copy()

# Check the current evaluation ratio
eval_ratio = len(eval_df) / len(df)
print(f"Initial eval ratio (p-level only): {eval_ratio:.2%}")

# --- Step 2: If eval set is too large, further refine using d-level groups ---
# Here we decide to adjust if the eval ratio is more than 25 percentage points above target
if abs(eval_ratio - eval_target_ratio) > eval_target_ratio_abw:
    print("Evaluation set is significantly larger than target. Refining using d-level groups...")
    
    # For rows already in eval, extract a d-level grouping (e.g. mustard/pX/dX)
    eval_df['group_d'] = eval_df['dir_path'].apply(lambda x: extract_group(x, level=3))
    unique_d_groups = eval_df['group_d'].unique()
    
    # Adjust the eval set size by reducing the number of d-level groups to match the desired target ratio
    excess_eval_samples = len(eval_df) - len(df) * eval_target_ratio
    adjusted_fragment_ratio = (len(eval_df) - excess_eval_samples) / len(eval_df)
    train_d, eval_d = train_test_split(unique_d_groups, test_size=adjusted_fragment_ratio, random_state=seed)
    
    # Rows belonging to d-groups in train_d will be moved from eval to train
    rows_to_move = eval_df[eval_df['group_d'].isin(train_d)]
    
    # Update eval_df: keep only rows from the d-level groups selected for eval
    eval_df = eval_df[eval_df['group_d'].isin(eval_d)]
    
    # Add the moved rows to the training set
    train_df = pd.concat([train_df, rows_to_move])
    
    # Recalculate the evaluation ratio after refinement
    new_eval_ratio = len(eval_df) / len(df)
    print(f"After d-level refinement, eval ratio: {new_eval_ratio:.2%}")

    if abs(new_eval_ratio - eval_target_ratio) > eval_target_ratio_abw:
        raise ValueError("Evaluation ratio deviation too high! (abw too big)")

# --- Cleanup temporary columns ---
train_df.drop(columns=['group_p', 'group_d'], inplace=True)
eval_df.drop(columns=['group_p', 'group_d'], inplace=True)

# --- Save output ---
os.makedirs(output_path, exist_ok=True)
base_name = os.path.splitext(meta_file)[0]
train_output_file = os.path.join(output_path, base_name + "_train_split.csv")
eval_output_file  = os.path.join(output_path, base_name + "_eval_split.csv")

train_df = train_df.sort_index()
eval_df = eval_df.sort_index()

train_df.to_csv(train_output_file, index=False)
eval_df.to_csv(eval_output_file, index=False)

# --- Final status ---
final_eval_ratio = len(eval_df) / len(df)
print(f"✅ Splits created. Final eval size: {len(eval_df)}/{len(df)} = {final_eval_ratio:.2%}")
print(f"📁 Train file saved to: {train_output_file}")
print(f"📁 Eval file saved to: {eval_output_file}")
