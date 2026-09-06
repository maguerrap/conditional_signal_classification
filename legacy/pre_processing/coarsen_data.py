import os
import glob
import h5py
import torch
import torch.nn.functional as F
import numpy as np
import argparse

def coarsen_complex_tensor(tensor, pool_size=5, target_size=(500, 500)):
    """
    Coarsens a complex-valued PyTorch tensor by downsampling and upsampling.
    tensor shape: (N, C, H, W)
    """
    # Separate real and imaginary parts
    real_part = tensor.real
    imag_part = tensor.imag
    
    # Downsample (simulate larger sensor pixels using average pooling)
    # Average pooling makes sense to average the light over the block
    real_down = F.avg_pool2d(real_part, kernel_size=pool_size, stride=pool_size)
    imag_down = F.avg_pool2d(imag_part, kernel_size=pool_size, stride=pool_size)
    
    # Upsample (restore original shape using nearest-neighbor to keep it blocky)
    real_up = F.interpolate(real_down, size=target_size, mode='nearest')
    imag_up = F.interpolate(imag_down, size=target_size, mode='nearest')
    
    # Recombine
    coarse_tensor = torch.complex(real_up, imag_up)
    return coarse_tensor

def process_file(input_path, output_path, pool_size=5):
    print(f"Processing {input_path}...")
    with h5py.File(input_path, 'r') as f_in:
        psi_finals = f_in['psi_finals'][:]
        
        # Original shape is (N, C, 500, 500)
        N, C, H, W = psi_finals.shape
        
        # We perform operations on CPU using PyTorch
        tensor = torch.from_numpy(psi_finals)
        
        coarse_tensor = coarsen_complex_tensor(tensor, pool_size=pool_size, target_size=(H, W))
        coarse_numpy = coarse_tensor.numpy()
        
    print(f"Saving to {output_path}...")
    with h5py.File(output_path, 'w') as f_out:
        # Use compression to keep file sizes manageable
        f_out.create_dataset('psi_finals', data=coarse_numpy, compression="gzip")
    print(f"Done: {output_path}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Coarsen HDF5 grid data")
    parser.add_argument('--input_dir', type=str, default='new_data', help='Input directory containing .h5 files')
    parser.add_argument('--output_dir', type=str, default='new_data_coarse', help='Output directory for coarsened files')
    parser.add_argument('--pool_size', type=int, default=5, help='Pooling size (e.g. 5 means 500x500 -> 100x100 -> 500x500)')
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    POOL_SIZE = args.pool_size
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all h5 files in input_dir
    h5_files = glob.glob(os.path.join(input_dir, "*.h5"))
    
    print(f"Found {len(h5_files)} .h5 files in '{input_dir}'.")
    print(f"Coarsening with factor {POOL_SIZE}x{POOL_SIZE} (simulates a {500//POOL_SIZE}x{500//POOL_SIZE} sensor)...")
    print(f"Output will be saved to '{output_dir}'.\n")
    
    for file_path in h5_files:
        filename = os.path.basename(file_path)
        out_path = os.path.join(output_dir, filename)
        process_file(file_path, out_path, pool_size=POOL_SIZE)
        
    print("All files processed successfully!")
