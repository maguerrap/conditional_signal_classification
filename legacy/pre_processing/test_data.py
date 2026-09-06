import os
import h5py
import matplotlib.pyplot as plt
import numpy as np
import argparse

def plot_comparison(original_file, coarse_file, output_image="coarse_comparison.png", sample_idx=0, channel_idx=0):
    if not os.path.exists(original_file):
        print(f"Error: Original file '{original_file}' not found.")
        return
        
    if not os.path.exists(coarse_file):
        print(f"Error: Coarse file '{coarse_file}' not found. Did you run coarsen_data.py?")
        return

    print(f"Loading sample {sample_idx}, channel {channel_idx}...")
    with h5py.File(original_file, 'r') as f_orig, h5py.File(coarse_file, 'r') as f_coarse:
        orig_data = f_orig['psi_finals'][sample_idx, channel_idx]
        coarse_data = f_coarse['psi_finals'][sample_idx, channel_idx]
        
    # We plot the amplitude (intensity) of the complex fields
    orig_abs = np.abs(orig_data)
    coarse_abs = np.abs(coarse_data)
    
    plt.figure(figsize=(18, 6))
    
    plt.subplot(1, 3, 1)
    plt.imshow(orig_abs, cmap='viridis')
    plt.title(f"Original (500x500)")
    plt.colorbar(fraction=0.046, pad=0.04)
    
    plt.subplot(1, 3, 2)
    plt.imshow(coarse_abs, cmap='viridis')
    plt.title(f"Coarse / Pixelated (250x250)")
    plt.colorbar(fraction=0.046, pad=0.04)

    plt.subplot(1, 3, 3)
    plt.imshow(np.abs(orig_abs-coarse_abs), cmap='viridis')
    plt.title(f"Difference (Original - Coarse)")
    plt.colorbar(fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(output_image, dpi=150)
    print(f"Saved comparison plot to {output_image}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot comparison of original and coarse data")
    parser.add_argument('--orig', type=str, default='new_data/laguerre_gaussian_data_test_easy.h5', help='Path to original h5 file')
    parser.add_argument('--coarse', type=str, default='new_data_coarse/100x100/laguerre_gaussian_data_test_easy.h5', help='Path to coarse h5 file')
    parser.add_argument('--out', type=str, default='coarse_comparison.png', help='Output image filename')
    parser.add_argument('--sample', type=int, default=0, help='Sample index to plot')
    parser.add_argument('--channel', type=int, default=0, help='Channel index to plot')
    
    args = parser.parse_args()
    
    plot_comparison(args.orig, args.coarse, args.out, args.sample, args.channel)
