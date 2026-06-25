import os
import cv2
import torch
import pickle

import numpy as np
import pandas as pd

from torch.utils.data import Dataset


class CropDataset(Dataset):
    def __init__(self, input_model, prediction_type, selection_matrix, using_permutations, data_path, csv_file, crop, center_cropping, transform=None):
        """
        Args:
            input_model (str): Name or identifier of the input model
            prediction_type (str): 'Leafs' for leaf count as label_id or 'Days' for days as label_id
            using_permutations (bool): If false -> no permutation of selection matrix will be used
            selection_matrix (np.array): Binary matrix of shape (view_levels x view_angles), indicating which images to use per crop sample.
            data_path (str): Directory with all the images (within subdirs named after the crops).
            csv_file (str): Path to the CSV file containing ground truth (filename, leaf_count, age).
            crop (str): Name of the crop category (e.g., 'mustard', 'wheat').
            center_cropping (bool): If false -> original images (not cropped) will be used.
            transform (callable, optional): Transform to be applied on a sample.
        """
        self.input_model = input_model
        self.prediction_type = prediction_type
        self.selection_matrix = selection_matrix
        self.data_path = data_path
        self.csv_file = csv_file
        self.crop = crop
        self.center_cropping = center_cropping
        self.transform = transform

        # Load the CSV
        meta = pd.read_csv(self.csv_file)
        # Reduce dir_path to parent directories (i.e., remove level-specific subfolders)
        meta['dir_path'] = meta['dir_path'].apply(os.path.dirname)
        # Remove duplicates caused by collapsing directory levels
        meta = meta.drop_duplicates()
        # Create a new column 'identifier_idx' that assigns a unique index from 0 to n-1 for each row
        meta['identifier_idx'] = range(len(meta)) # used during evaluation to accumulate predictions for each instance.

        if using_permutations:
            # For each unique cyclic right-shift of the selection_matrix, add its index to self.perm_indices.
            self.perm_indices = list(range(selection_matrix.shape[1]))
            # Calculate the original number of rows and the number of unique permutations found
            p, n = len(self.perm_indices), len(meta)
            # Repeat each row for all unique permutations and add a column for the permutation index
            self.meta = pd.DataFrame(np.tile(meta.values, (p, 1)), columns=meta.columns)
            self.meta['selection_mat_offset'] = np.repeat(self.perm_indices, n)
        else:
            self.meta = meta
            self.meta['selection_mat_offset'] = 0

    def __len__(self):
        return len(self.meta) 
    
    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        dir_path = row['dir_path']

        parts = dir_path.strip('/').split('/')
        pX = parts[1].lstrip('p') # plant number
        dX = parts[2].lstrip('d') # day number

        image_folder = 'images-cutted' if self.center_cropping else 'images'

        tensor_list = []
        degree_offset_idx = row['selection_mat_offset']

        for degree_idx, vec in enumerate(self.selection_matrix.T):
            for lX, selection in enumerate(vec, start=1):
                sub_dir = os.path.join(dir_path, f'L{lX}')
                if selection == 1:
                    file_name_wo_ext = f'{self.crop}_p{pX}_d{dX}_L{lX}_{((degree_idx + degree_offset_idx) * 15) % 360}'
                    if 'precalc' not in self.input_model:
                        image = cv2.imread(os.path.join(self.data_path, image_folder, sub_dir, file_name_wo_ext + '.png'))
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        if self.transform:
                            image_tensor = self.transform(image=image)['image']
                        else:
                            image_tensor = torch.from_numpy(image)
                            image_tensor = image_tensor.permute(2, 0, 1)
                        tensor_list.append(image_tensor)
                    else:
                        # load precalculated features
                        pkl_path = os.path.join(self.data_path, 'precalculated_features', self.input_model.split('/')[-1], image_folder, sub_dir, file_name_wo_ext + '.pkl')
                        with open(pkl_path, 'rb') as f:
                            features = pickle.load(f)

                        tensor_list.append(features)
        
        images_tensor = torch.stack(tensor_list, dim=0)

        # Set the label based on the prediction type
        if self.prediction_type == 'Leafs':
            label_id_tensor = torch.tensor(row['leaf_count'], dtype=torch.float32)
        elif self.prediction_type == 'Days':
            label_id_tensor = torch.tensor(row['Age'], dtype=torch.float32)

        # will be used only during evaluation to accumulate predictions for each instance.
        identifier_tensor = torch.tensor(row['identifier_idx'], dtype=torch.int)

        return images_tensor, label_id_tensor, identifier_tensor

    # function is used during evaluation to compute the cumulative weights for the predicitons, etc.
    def len_of_perm_indices(self):
        # Returns the number of unique cyclic permutations of the selection matrix.
        return len(self.perm_indices)
    
    def get_all_labels(self):
        if self.prediction_type == 'Leafs':
            return self.meta[self.meta['selection_mat_offset'] == 0]['leaf_count']
        elif self.prediction_type == 'Days':
            return self.meta[self.meta['selection_mat_offset'] == 0]['Age']


class CropDatasetLevelwise(Dataset):
    def __init__(self, input_model, prediction_type, selection_vector, using_permutations, data_path, csv_file, crop, center_cropping, transform=None):
        """
        Args:
            input_model (str): Name or identifier of the input model
            prediction_type (str): 'Leafs' for leaf count as label_id or 'Days' for days as label_id
            using_permutations (bool): If false -> no permutation of selection vector will be used
            selection_vector (np.array): Binary vector indicating which images to use per crop sample (levelwise).
            data_path (str): Directory with all the images (within subdirs named after the crops).
            csv_file (str): Path to the CSV file containing ground truth (filename, leaf_count, age).
            crop (str): Name of the crop category (e.g., 'mustard', 'wheat').
            center_cropping (bool): If false -> original images (not cropped) will be used.
            transform (callable, optional): Transform to be applied on a sample.
        """
        self.input_model = input_model
        self.prediction_type = prediction_type
        self.selection_vector = selection_vector
        self.data_path = data_path
        self.csv_file = csv_file
        self.crop = crop
        self.center_cropping = center_cropping
        self.transform = transform

        # Load the CSV
        meta = pd.read_csv(self.csv_file)

        # Adjusted (Removed Code here!): Each level is now handled as an individual sample (in contrast to CropDataset)
        # Create a new column 'identifier_idx' that assigns a unique index from 0 to n-1 for each row
        meta['identifier_idx'] = range(len(meta)) # used during evaluation to accumulate predictions for each instance.

        if using_permutations:
            # For each unique cyclic shift of the selection_vector, add its index to self.perm_indices.
            self.perm_indices = list(range(len(selection_vector)))
            # Calculate the original number of rows and the number of unique permutations found
            p, n = len(self.perm_indices), len(meta)
            # Repeat each row for all unique permutations and add a column for the permutation index
            self.meta = pd.DataFrame(np.tile(meta.values, (p, 1)), columns=meta.columns)
            self.meta['selection_vec_offset'] = np.repeat(self.perm_indices, n)
        else:
            self.meta = meta
            self.meta['selection_vec_offset'] = 0

    def __len__(self):
        return len(self.meta) 
    
    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        dir_path = row['dir_path']

        parts = dir_path.strip('/').split('/')
        pX = parts[1].lstrip('p') # plant number
        dX = parts[2].lstrip('d') # day number
        lX = parts[3].lstrip('L') # level number

        image_folder = 'images-cutted' if self.center_cropping else 'images'

        tensor_list = []
        degree_offset_idx = row['selection_vec_offset']

        for degree_idx, selection in enumerate(self.selection_vector):
            if selection == 1:
                file_name_wo_ext = f'{self.crop}_p{pX}_d{dX}_L{lX}_{((degree_idx + degree_offset_idx) * 15) % 360}'

                #print(file_name_wo_ext)
                if 'precalc' not in self.input_model:
                    image = cv2.imread(os.path.join(self.data_path, image_folder, dir_path, file_name_wo_ext + '.png'))
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    if self.transform:
                        image_tensor = self.transform(image=image)['image']
                    else:
                        image_tensor = torch.from_numpy(image)
                        image_tensor = image_tensor.permute(2, 0, 1)
                    tensor_list.append(image_tensor)
                else:
                    # load precalculated features
                    pkl_path = os.path.join(self.data_path, 'precalculated_features', self.input_model.split('/')[-1], image_folder, dir_path, file_name_wo_ext + '.pkl')
                    with open(pkl_path, 'rb') as f:
                        features = pickle.load(f)
                    tensor_list.append(features)
        
        images_tensor = torch.stack(tensor_list, dim=0)

        # Set the label based on the prediction type
        if self.prediction_type == 'Leafs':
            label_id_tensor = torch.tensor(row['leaf_count'], dtype=torch.float32)
        elif self.prediction_type == 'Days':
            label_id_tensor = torch.tensor(row['Age'], dtype=torch.float32)

        # will be used only during evaluation to accumulate predictions for each instance.
        identifier_tensor = torch.tensor(row['identifier_idx'], dtype=torch.int)

        return images_tensor, label_id_tensor, identifier_tensor

    # function is used during evaluation to compute the cumulative weights for the predicitons, etc.
    def len_of_perm_indices(self):
        # Returns the number of unique cyclic permutations of the selection vector.
        return len(self.perm_indices)
    
    def get_all_labels(self):
        if self.prediction_type == 'Leafs':
            return self.meta[(self.meta['selection_vec_offset'] == 0)]['leaf_count']
        elif self.prediction_type == 'Days':
            return self.meta[(self.meta['selection_vec_offset'] == 0)]['Age']