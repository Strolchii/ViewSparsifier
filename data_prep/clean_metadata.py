import os
import pandas as pd

meta_file = 'mustard_fixed.csv'
input_path = './data/csv files/uncleaned/'
output_path = './data/csv files/cleaned/'

# Read the CSV file from the uncleaned folder
df = pd.read_csv(os.path.join(input_path, meta_file))

def correct_component(comp, age):
    if comp == age:
        return 'd' + age
    return comp

def get_dir_path(row):
    original_filename = row['filename']
    age = str(row['Age'])
    
    # Split the full path by '/'
    components = original_filename.split('/')
    
    # Correct each component individually
    corrected_components = [correct_component(comp, age) for comp in components]
    
    # Reassemble the full corrected path
    return os.path.dirname('/'.join(corrected_components))

# Create a new column with the dir_path )
df['dir_path'] = df.apply(get_dir_path, axis=1)

# Drop the filename column
df.drop(columns=['filename'], inplace=True)

# remove multiple rows
df = df.drop_duplicates()

# Reorder columns so that 'dir_path' is the first column
df = df[['dir_path', 'leaf_count', 'Age']]

# Save the cleaned DataFrame to the output folder
df.to_csv(os.path.join(output_path, meta_file), index=False)
