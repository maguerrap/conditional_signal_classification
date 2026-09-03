import os
import sys
#os.environ['MKL_THREADING_LAYER'] = 'GNU'
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

# Ensure src is in sys.path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "100x100")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import jax
import jax.numpy as jnp
import equinox as eqx
import h5py
from jaxtyping import Array, Float, Int, PRNGKeyArray
import matplotlib.pyplot as plt

# Import model architectures and dataset
from models.cnn import CNN
from models.film_cnn import FiLM_CNN, FiLM_ShuffleNet
from models.shufflenet import ShuffleNetV2

# Import evaluation steps
from models.cnn import evaluate_step as evaluate_step_std
from models.film_cnn import evaluate_step as evaluate_step_film

from data.datasets import UnifiedInMemoryLaguerreDataset, numpy_collate

# ==========================================
# Testing loops
# ==========================================
def testing_function_std(ModelClass, model_path: str, test_datasets_info: list, BATCH_SIZE: int):
    test_indices = list(range(95))
    test_loaders = []
    for name, path, cn2 in test_datasets_info:
        dataset = UnifiedInMemoryLaguerreDataset(path, test_indices, is_film=False)
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=numpy_collate
        )
        test_loaders.append((name, loader, cn2))

    key = jax.random.PRNGKey(0)
    skeleton_model = ModelClass(key)
    model = eqx.tree_deserialise_leaves(model_path, skeleton_model)
    print(f"Model {ModelClass.__name__} loaded from {model_path}!")

    test_losses = []
    test_accuracies = []
    cn2_values = []
    
    for name, loader, cn2 in test_loaders:
        test_loss = 0.0
        test_accuracy = 0.0
        
        for batch_idx, (batch_X, batch_y) in enumerate(loader):
            X_jax = jnp.array(batch_X)
            y_jax = jnp.array(batch_y)
            
            key, subkey = jax.random.split(key)
            batch_loss, batch_acc = evaluate_step_std(model, X_jax, y_jax, subkey)
            
            test_loss += batch_loss.item()
            test_accuracy += batch_acc.item()
            
        avg_test_loss = test_loss / len(loader)
        avg_test_accuracy = test_accuracy / len(loader)
        
        print(f"[{ModelClass.__name__}] Test Loss {name}: {avg_test_loss:.4f} | Accuracy: {avg_test_accuracy * 100:.2f}%")
        
        test_losses.append(avg_test_loss)
        test_accuracies.append(avg_test_accuracy)
        cn2_values.append(cn2)
    
    return test_losses, test_accuracies, cn2_values

def testing_function_film(ModelClass, model_path: str, test_datasets_info: list, BATCH_SIZE: int, num_cond_samples=4):
    torch.manual_seed(42)  # Maintain deterministic conditioning pool sampling across evaluations
    test_indices = list(range(95))
    cond_indices = list(range(95, 100))
    
    test_loaders = []
    for name, path, cn2 in test_datasets_info:
        dataset = UnifiedInMemoryLaguerreDataset(path, test_indices, is_film=True, cond_indices=cond_indices, num_cond_samples=num_cond_samples)
        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=numpy_collate
        )
        test_loaders.append((name, loader, cn2))
        
    key = jax.random.PRNGKey(0)
    skeleton_model = ModelClass(key)
    model = eqx.tree_deserialise_leaves(model_path, skeleton_model)
    print(f"Model {ModelClass.__name__} loaded from {model_path}!")

    test_losses = []
    test_accuracies = []
    cn2_values = []
    
    for name, loader, cn2 in test_loaders:
        test_loss = 0.0
        test_accuracy = 0.0
        
        for batch_idx, (batch_X, batch_X_cond, batch_y) in enumerate(loader):
            X_jax = jnp.array(batch_X)
            X_cond_jax = jnp.array(batch_X_cond)
            y_jax = jnp.array(batch_y)
            
            key, subkey = jax.random.split(key)
            
            batch_loss, batch_acc = evaluate_step_film(model, X_jax, X_cond_jax, y_jax, subkey)
            
            test_loss += batch_loss.item()
            test_accuracy += batch_acc.item()
            
        avg_test_loss = test_loss / len(loader)
        avg_test_accuracy = test_accuracy / len(loader)
        
        print(f"[{ModelClass.__name__}] Test Loss {name}: {avg_test_loss:.4f} | Accuracy: {avg_test_accuracy * 100:.2f}%")
        
        test_losses.append(avg_test_loss)
        test_accuracies.append(avg_test_accuracy)
        cn2_values.append(cn2)
    
    return test_losses, test_accuracies, cn2_values

if __name__ == "__main__":
    BATCH_SIZE = 50
    test_datasets_info = [
        ('Easy', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_easy.h5'), 4.4e-10),
        ('E-M 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_1.h5'), 6e-10),
        ('E-M 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_2.h5'), 8e-10),
        ('E-M 3', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_3.h5'), 1e-9),
        ('E-M 4', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_e-m_4.h5'), 3e-9),
        ('Medium', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_medium.h5'), 4.4e-9),
        ('M-H 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_1.h5'), 6e-9),
        ('M-H 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_2.h5'), 8e-9),
        ('M-H 3', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_3.h5'), 1e-8),
        ('M-H 4', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_m-h_4.h5'), 3e-8),
        ('Hard', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_hard.h5'), 4.4e-8),
        ('V-Hard 1', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_v-hard.h5'), 6e-8),
        ('V-Hard 2', os.path.join(DATA_DIR, 'laguerre_gaussian_data_test_v-hard_1.h5'), 8e-8)
    ]

    models_to_test = [
        {"name": "CNN", "class": CNN, "path": os.path.join(MODELS_DIR, "trained_small_cnn_model_all_levels_100x100.eqx"), "is_film": False},
        {"name": "FiLM CNN (1 sample)", "class": FiLM_CNN, "path": os.path.join(MODELS_DIR, "trained_small_film_cnn_model_all_levels_100x100.eqx"), "is_film": True, "num_cond_samples": 1},
        {"name": "FiLM CNN (2 samples)", "class": FiLM_CNN, "path": os.path.join(MODELS_DIR, "trained_small_film_cnn_model_2_all_levels_100x100.eqx"), "is_film": True, "num_cond_samples": 2},
        #{"name": "FiLM CNN (3 samples)", "class": FiLM_CNN, "path": os.path.join(MODELS_DIR, "trained_film_cnn_model_3_all_levels_250x250.eqx"), "is_film": True, "num_cond_samples": 3},
        #{"name": "FiLM CNN (4 samples)", "class": FiLM_CNN, "path": os.path.join(MODELS_DIR, "trained_film_cnn_model_4_all_levels_250x250.eqx"), "is_film": True, "num_cond_samples": 4},
        
        #{"name": "ShuffleNet", "class": ShuffleNetV2, "path": os.path.join(MODELS_DIR, "trained_shufflenet_model_all_levels.eqx"), "is_film": False},
        #{"name": "FiLM ShuffleNet (1 sample)", "class": FiLM_ShuffleNet, "path": os.path.join(MODELS_DIR, "trained_film_shufflenet_model_all_levels.eqx"), "is_film": True, "num_cond_samples": 1},
        #{"name": "FiLM ShuffleNet (2 samples)", "class": FiLM_ShuffleNet, "path": os.path.join(MODELS_DIR, "trained_film_shufflenet_model_2_all_levels.eqx"), "is_film": True, "num_cond_samples": 2},
        #{"name": "FiLM ShuffleNet (3 samples)", "class": FiLM_ShuffleNet, "path": os.path.join(MODELS_DIR, "trained_film_shufflenet_model_3_all_levels_250x250.eqx"), "is_film": True, "num_cond_samples": 3},
        #{"name": "FiLM ShuffleNet (4 samples)", "class": FiLM_ShuffleNet, "path": os.path.join(MODELS_DIR, "trained_film_shufflenet_model_4_all_levels_250x250.eqx"), "is_film": True, "num_cond_samples": 4},
    ]

    results = {}

    print("Beginning Evaluation Multi-Model Suite...")
    for m in models_to_test:
        print(f"\n--- Testing {m['name']} ---")
        if m["is_film"]:
            losses, accs, cn2s = testing_function_film(m["class"], m["path"], test_datasets_info, BATCH_SIZE, num_cond_samples=m["num_cond_samples"])
        else:
            losses, accs, cn2s = testing_function_std(m["class"], m["path"], test_datasets_info, BATCH_SIZE)
        results[m["name"]] = {"losses": losses, "accuracies": accs, "cn2s": cn2s}

    def plot_group(model_names, title_prefix, filename):
        plt.figure(figsize=(12, 6))
        
        # 1. Plot Losses
        plt.subplot(1, 2, 1)
        for name in model_names:
            res = results[name]
            plt.plot(res["cn2s"], res["losses"], marker='o', label=name)
            
        plt.title(f"{title_prefix} - Test Loss")
        plt.xlabel("$C_n^2$ (m$^{-2/3}$)")
        plt.xscale("log")
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.legend()
        
        # 2. Plot Accuracies
        plt.subplot(1, 2, 2)
        for name in model_names:
            res = results[name]
            plt.plot(res["cn2s"], res["accuracies"], marker='o', label=name)
            
        plt.title(f"{title_prefix} - Test Accuracy")
        plt.xlabel("$C_n^2$ (m$^{-2/3}$)")
        plt.xscale("log")
        plt.ylabel("Accuracy")
        plt.legend()
        
        plt.tight_layout()
        out_path = os.path.join(RESULTS_DIR, filename)
        plt.savefig(out_path)
        print(f"Saved benchmark plot to {out_path}")

    # Plot CNN Comparison
    cnn_models = ["CNN", "FiLM CNN (1 sample)", "FiLM CNN (2 samples)"]#, "FiLM CNN (3 samples)", "FiLM CNN (4 samples)"]
    plot_group(cnn_models, "CNN Comparison", "CNN_Comparison_small_100x100.png")

    # Plot ShuffleNet Comparison
    #shufflenet_models = ["ShuffleNet", "FiLM ShuffleNet (1 sample)", "FiLM ShuffleNet (2 samples)"]#, "FiLM ShuffleNet (3 samples)", "FiLM ShuffleNet (4 samples)"]
    #plot_group(shufflenet_models, "ShuffleNet Comparison", "ShuffleNet_Comparison.png")
