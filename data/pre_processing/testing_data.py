import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import h5py




if __name__ == "__main__":

    data_path = "new_data/laguerre_gaussian_data_train.h5"
    with h5py.File(data_path, 'r') as f:
        total_samples = f['psi_finals'][:101]

    print(total_samples.shape)
    sample_1 = total_samples[0, 0, :, :]
    sample_101 = total_samples[99, 0, :, :]
    # check they are different by computing the L2 norm of the difference
    print(jnp.linalg.norm(sample_1 - sample_101))
    