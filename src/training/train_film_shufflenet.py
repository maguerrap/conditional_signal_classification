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
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray
from tqdm import tqdm

from models.film_cnn import FiLM_ShuffleNet, loss

from data.datasets import InMemoryLaguerreFiLMDataset, numpy_collate

@jax.jit
def add_measurement_noise(x: Array, key: PRNGKeyArray, noise_std: float = 0.05) -> Array:
    """Adds Gaussian measurement noise to the input data."""
    noise = jax.random.normal(key, x.shape) * noise_std
    return x + noise

if __name__ == "__main__":
    BATCH_SIZE = 64
    SEED = 5678

    #data_path = 'new_data/laguerre_gaussian_data_train.h5'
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

    for num_samples in [1,2]:
        print(f"\n=========================================")
        print(f"Starting training for {num_samples} samples")
        print(f"=========================================\n")
        
        train_dataset = InMemoryLaguerreFiLMDataset(data_paths, train_indices, num_cond_samples=num_samples)

        train_loader = DataLoader(
            train_dataset, 
            batch_size=BATCH_SIZE,       
            shuffle=True,        
            num_workers=0,
            pin_memory=True,
            collate_fn=numpy_collate
        )

        epochs = 100
        total_steps = epochs * len(train_loader)
        lr_schedule = optax.cosine_decay_schedule(init_value=1e-3, decay_steps=total_steps)
        optim = optax.adamw(lr_schedule, weight_decay=1e-4)

        @eqx.filter_jit
        def make_step(model: eqx.Module, opt_state, x: Float[Array, "batch 1 500 500"], x_cond: Float[Array, "batch K 1 500 500"], y: Int[Array, " batch"],
                        key: PRNGKeyArray | None=None, enable_dropout: bool=True):
            loss_value, grads = eqx.filter_value_and_grad(loss)(model, x, x_cond, y, key, enable_dropout)
            updates, opt_state = optim.update(grads, opt_state, model)
            model = eqx.apply_updates(model, updates)
            return model, opt_state, loss_value

        key = jax.random.PRNGKey(SEED)
        model = FiLM_ShuffleNet(key)
        opt_state = optim.init(eqx.filter(model, eqx.is_array))

        progress_bar = tqdm(range(epochs), desc=f"Training ({num_samples} samples)", leave=True)

        for epoch in progress_bar:
            epoch_loss = 0.0
            
            for batch_idx, (batch_X, batch_X_cond, batch_y) in enumerate(train_loader):
                X_jax = jnp.array(batch_X)
                X_cond_jax = jnp.array(batch_X_cond)
                y_jax = jnp.array(batch_y)
                
                #key, noise_key1, noise_key2, subkey = jax.random.split(key, 4)
                #X_jax = add_measurement_noise(X_jax, noise_key1, noise_std=0.05)
                #X_cond_jax = add_measurement_noise(X_cond_jax, noise_key2, noise_std=0.05)
                
                model, opt_state, loss_value = make_step(model, opt_state, X_jax, X_cond_jax, y_jax, key)
                
                epoch_loss += loss_value.item()
                
            progress_bar.set_postfix(loss=f"Average Loss: {epoch_loss / len(train_loader):.4f}")        

        if num_samples == 1:
            model_save_path = "trained_film_shufflenet_model_all_levels_100x100.eqx"
        else:
            model_save_path = f"trained_film_shufflenet_model_{num_samples}_all_levels_100x100.eqx"
            
        eqx.tree_serialise_leaves(model_save_path, model)
        print(f"Model successfully saved to {model_save_path}")
