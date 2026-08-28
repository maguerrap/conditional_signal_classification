import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import jax
import jax.numpy as jnp
import equinox as eqx
import h5py
import optax  # https://github.com/deepmind/optax
from typing import Callable
from jaxtyping import Array, Float, Int, PyTree, PRNGKeyArray  # https://github.com/google/jaxtyping
from tqdm import tqdm

from models.cnn import CNN, loss

from data.datasets import InMemoryLaguerreDataset, numpy_collate

@jax.jit
def add_measurement_noise(x: Array, key: PRNGKeyArray, noise_std: float = 0.05) -> Array:
    """Adds Gaussian measurement noise to the input data."""
    noise = jax.random.normal(key, x.shape) * noise_std
    return x + noise


if __name__ == "__main__":
    BATCH_SIZE = 64  # Reduced batch size guarantees more gradient updates per epoch
    LEARNING_RATE = 1e-3
    SEED = 5678
    
    # 5.2. Initialize the dataset
    train_indices = list(range(200))

    data_paths = ['new_data_coarse/100x100/laguerre_gaussian_data_train_easy.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_e-m_1.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_e-m_2.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_e-m_3.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_e-m_4.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_medium.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_m-h_1.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_m-h_2.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_m-h_3.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_m-h_4.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_hard.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_v-hard.h5',
    'new_data_coarse/100x100/laguerre_gaussian_data_train_v-hard_1.h5']

    train_dataset = InMemoryLaguerreDataset(data_paths, train_indices)

    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE,       
        shuffle=True,        
        num_workers=0,
        pin_memory=True,
        collate_fn=numpy_collate
    )

    key = jax.random.PRNGKey(SEED)
    model = CNN(key)
    
    epochs = 100
    total_steps = epochs * len(train_loader)
    lr_schedule = optax.cosine_decay_schedule(init_value=LEARNING_RATE, decay_steps=total_steps)
    
    optim = optax.adamw(lr_schedule, weight_decay=1e-4)
    opt_state = optim.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def make_step(model: eqx.Module, opt_state, x: Float[Array, "batch 1 500 500"], y: Int[Array, " batch"],
                    key: PRNGKeyArray | None=None, enable_dropout: bool=True):
        loss_value, grads = eqx.filter_value_and_grad(loss)(model, x, y, key, enable_dropout)
        updates, opt_state = optim.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss_value

    print("Starting training...")
    progress_bar = tqdm(range(epochs), desc="Training", leave=True)

    for epoch in progress_bar:
        epoch_loss = 0.0
        
        for batch_idx, (batch_X, batch_y) in enumerate(train_loader):
            X_jax = jnp.array(batch_X)
            y_jax = jnp.array(batch_y)
            
            #key, noise_key, subkey = jax.random.split(key, 3)
            #X_jax = add_measurement_noise(X_jax, noise_key, noise_std=0.05)
            
            # Take a training step
            model, opt_state, loss_value = make_step(model, opt_state, X_jax, y_jax, key)
            
            epoch_loss += loss_value.item()
            
        progress_bar.set_postfix(loss=f"Average Loss: {epoch_loss / len(train_loader):.4f}")
    model_save_path = "trained_small_cnn_model_all_levels_100x100.eqx"
    eqx.tree_serialise_leaves(model_save_path, model)
    print(f"Model successfully saved to {model_save_path}")
