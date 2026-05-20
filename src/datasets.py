import numpy as np
import h5py
from torch.utils.data import Dataset

def numpy_collate(batch):
    """
    Collate function to yield numpy arrays instead of PyTorch tensors.
    This avoids the PyTorch-to-JAX overhead.
    """
    if isinstance(batch[0], np.ndarray):
        return np.stack(batch)
    elif isinstance(batch[0], (tuple, list)):
        transposed = zip(*batch)
        return tuple(numpy_collate(samples) for samples in transposed)
    elif isinstance(batch[0], (int, np.int32, np.int64)):
        return np.array(batch, dtype=np.int32)
    elif isinstance(batch[0], (float, np.float32, np.float64)):
        return np.array(batch, dtype=np.float32)
    else:
        return np.array(batch)

class InMemoryLaguerreDataset(Dataset):
    def __init__(self, data_paths: list, sample_indices: list):
        print(f"Loading {len(sample_indices)} samples from {len(data_paths)} files into RAM... This will take a moment.")
        
        all_x = []
        all_y = []
        
        for path in data_paths:
            with h5py.File(path, 'r') as f:
                filtered_data = f['psi_finals'][sample_indices]
                
            N, C, H, W = filtered_data.shape
            flattened = filtered_data.reshape(N * C, H, W)
            flattened_abs = np.abs(flattened)
            
            # Min-Max scaling per image to [0, 1] range
            #max_vals = flattened_abs.max(axis=(1, 2), keepdims=True)
            #flattened_abs = flattened_abs / (max_vals + 1e-8)
            
            x_array = flattened_abs[:, None, :, :].astype(np.float32)
            y_array = np.tile(np.arange(C), N).astype(np.int32)
            
            all_x.append(x_array)
            all_y.append(y_array)
            
        self.x_data = np.concatenate(all_x, axis=0)
        self.y_data = np.concatenate(all_y, axis=0)
        
        print(f"Finished loading! Data shape in RAM: {self.x_data.shape}")

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        return self.x_data[idx], self.y_data[idx]

class InMemoryLaguerreFiLMDataset(Dataset):
    def __init__(self, data_paths: list, sample_indices: list, num_cond_samples=1):
        print(f"Loading {len(sample_indices)} samples from {len(data_paths)} files into RAM... This will take a moment.")
        self.num_cond_samples = num_cond_samples
        
        all_x = []
        all_y = []
        
        for path in data_paths:
            with h5py.File(path, 'r') as f:
                filtered_data = f['psi_finals'][sample_indices]
                
            N, C, H, W = filtered_data.shape
            
            self.samples_per_file = N
            self.num_classes = C
            
            flattened = filtered_data.reshape(N * C, H, W)
            flattened_abs = np.abs(flattened)
            
            #max_vals = flattened_abs.max(axis=(1, 2), keepdims=True)
            #flattened_abs = flattened_abs / (max_vals + 1e-8)
            
            x_array = flattened_abs[:, None, :, :].astype(np.float32)
            y_array = np.tile(np.arange(C), N).astype(np.int32)
            
            all_x.append(x_array)
            all_y.append(y_array)
            
        self.x_data = np.concatenate(all_x, axis=0)
        self.y_data = np.concatenate(all_y, axis=0)
        
        self.chunk_size = self.samples_per_file * self.num_classes
        
        print(f"Finished loading! Data shape in RAM: {self.x_data.shape}")

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        chunk_idx = idx // self.chunk_size
        chunk_start = chunk_idx * self.chunk_size
        chunk_end = chunk_start + self.chunk_size
        
        # Sample without replacing the target idx to prevent data leakage
        valid_indices = np.delete(np.arange(chunk_start, chunk_end), idx - chunk_start)
        
        # Use replace=False so we don't pick the same conditioning sample multiple times
        cond_indices = np.random.choice(valid_indices, size=self.num_cond_samples, replace=False)
        x_cond = self.x_data[cond_indices]
            
        return self.x_data[idx], x_cond, self.y_data[idx]

class UnifiedInMemoryLaguerreDataset(Dataset):
    def __init__(self, data_path, test_indices, is_film=False, cond_indices=None, num_cond_samples=None):
        print(f"Loading {len(test_indices)} test samples into RAM... This will take a moment.")
        self.is_film = is_film
        
        with h5py.File(data_path, 'r') as f:
            all_data = f['psi_finals'][:]
            
        filtered_test_data = all_data[test_indices]
        N_test, C, H, W = filtered_test_data.shape
        flattened_test = filtered_test_data.reshape(N_test * C, H, W)
        flattened_test_abs = np.abs(flattened_test)
        
        # Min-Max scaling to [0, 1]
        #max_vals = flattened_test_abs.max(axis=(1, 2), keepdims=True)
        #flattened_test_abs = flattened_test_abs / (max_vals + 1e-8)
        
        self.x_data = flattened_test_abs[:, None, :, :].astype(np.float32)
        
        labels = np.tile(np.arange(C), N_test)
        self.y_data = labels.astype(np.int32)
        
        if self.is_film:
            filtered_cond_data = all_data[cond_indices]
            N_cond, C, H, W = filtered_cond_data.shape
            flattened_cond = filtered_cond_data.reshape(N_cond * C, H, W)
            flattened_cond_abs = np.abs(flattened_cond)
            
            # Min-Max scaling to [0, 1]
            #max_vals_cond = flattened_cond_abs.max(axis=(1, 2), keepdims=True)
            #flattened_cond_abs = flattened_cond_abs / (max_vals_cond + 1e-8)
            
            self.x_cond_pool = flattened_cond_abs[:, None, :, :].astype(np.float32)
            self.num_cond_samples = num_cond_samples
            
        print(f"Finished loading! Data shape in RAM: {self.x_data.shape}")

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        if self.is_film:
            # Dynamically draw conditioning samples from the pool (like in training)
            cond_indices = np.random.randint(0, len(self.x_cond_pool), size=self.num_cond_samples)
            x_cond = self.x_cond_pool[cond_indices]
            return self.x_data[idx], x_cond, self.y_data[idx]
        else:
            return self.x_data[idx], self.y_data[idx]
