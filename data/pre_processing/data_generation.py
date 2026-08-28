import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt

import h5py
from scipy.special import genlaguerre
from math import factorial
from tqdm import tqdm
import itertools

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paraxial_wave_solver as pws
from paraxial_wave_solver.src.utils import random_medium_spectral
Field = pws.Field



def get_laguerre_gaussian_analytical(
    sim_config: pws.SimulationConfig, 
    w0: float,
    power: float,
    p: int, 
    l: int, 
    z: float
) -> Field:
  """Computes the analytical Laguerre-Gaussian (LG_pl) beam solution."""
  k0 = sim_config.k0 * sim_config.n0
  z_R = k0 * w0**2 / 2.0
  
  # Grid
  x = jnp.arange(sim_config.nx) * sim_config.dx
  y = jnp.arange(sim_config.ny) * sim_config.dy
  X, Y = jnp.meshgrid(x, y, indexing='ij')
  
  # Center coordinates
  x0 = sim_config.lx / 2.0
  y0 = sim_config.ly / 2.0
  dx = X - x0
  dy = Y - y0
  r2 = dx**2 + dy**2
  r = jnp.sqrt(r2)
  phi = jnp.arctan2(dy, dx)
  
  # Beam parameters at z
  w_z = w0 * jnp.sqrt(1 + (z/z_R)**2)
  R_z = z * (1 + (z_R/z)**2) if z != 0 else jnp.inf
  zeta_z = jnp.arctan(z/z_R)
  
  # Generalized Laguerre polynomial L_p^|l|(x)
  # Argument is 2 * r^2 / w(z)^2
  arg = 2 * r2 / w_z**2
  Lpl = jnp.polyval(jnp.array(genlaguerre(p, abs(l)).coef), arg)
  
  # Amplitude terms.
  # term: (r * sqrt(2) / w(z))^|l|
  term_r = (r * jnp.sqrt(2) / w_z)**abs(l)
  
  # Normalization Constant: sqrt(2 * p! / (pi * (p + |l|)!))
  norm_factor = jnp.sqrt(2 * factorial(p) / (jnp.pi * factorial(p + abs(l))))
  
  amplitude = norm_factor * (w0 / w_z) * term_r * Lpl * jnp.exp(-r2 / w_z**2)
  
  # Phase terms
  # Gouy phase: (2p + |l| + 1) * zeta_z
  gouy_phase = (2 * p + abs(l) + 1) * zeta_z
  
  # Propagation phase
  propagation_phase = k0 * z

  # Curvature phase: k * r^2 / 2R
  curvature_phase = k0 * r2 / (2 * R_z) if z != 0 else 0.0
  
  # Azimuthal phase: l * phi
  azimuthal_phase = l * phi
  
  # Total field
  psi = amplitude * \
        jnp.exp(1j * curvature_phase) * \
        jnp.exp(-1j * gouy_phase) * \
        jnp.exp(1j * azimuthal_phase) * \
        jnp.exp(1j * propagation_phase)

  # Normalize to desired power  
  P_current = jnp.sum(jnp.abs(psi)**2) * sim_config.dx * sim_config.dy
  scale = jnp.sqrt(power / (P_current))
  psi *= scale
  return psi



def run_simulation(sim_config, Cn2, a1, a2, a3, a4, seed=0, output_filename=None, title_suffix=""):
  """Runs the simulation for a given LG mode and saves the plot."""
  
  # Setup Configuration
  #sim_config = pws.SimulationConfig(
  #  nx=500, ny=500,
  #  dx=1e-4, dy=1e-4, dz=2.5e-2, 
  #  nz=100, # propagation length (2.5 m)
  #  wavelength=632.8e-9, # Wavelength in meters (632.8 nm)
  #  n0=1.33 # refractive index (underwater=1.33, vacuum=1.0)
  #)
  power = 2e-3  # Total laser power in Watts
  pml_config = pws.PMLConfig(width_x=40, width_y=40, strength=2.0)
  solver_config = pws.SolverConfig(method='spectral', stepper='split_step')
#  solver_config = pws.SolverConfig(method='finite_difference', fd_order=4)

  w0 = 3.0e-3 # Beam waist in meters (3 mm)

  #Cn2=4.4e-10 # Measured Cn2 [m^-2/3]
  # Estimated scales for tank experiment
  L0=2e-2     # Outer scale (0.02 m) - Estimate for size of tank (5x5 cm^2)
  l0=1e-3    # Inner scale (0.001 m) - Estimate for size of discretization (0.0001 m)


  # Initial Condition (z=0)
  #print(f"\n--- Running Simulation for LG {a1}{a2}{a3}{a4} ---")
  #print(f"Initializing Laguerre-Gaussian LG {a1}{a2}{a3}{a4} beam...")
  p_mode = 0
  l_mode = 1
  psi_0 = a1*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z=0.0)
  p_mode = 1
  l_mode = 4
  psi_0 += a2*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z=0.0)
  p_mode = 0
  l_mode = -6
  psi_0 += a3*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z=0.0)
  p_mode = 1
  l_mode = 9
  psi_0 += a4*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z=0.0)


  # Refractive Index (Vacuum)
  #def n_ref_fn(z):
  #  return jnp.ones((sim_config.nx, sim_config.ny))

  # Refracive Index (Random media given Cn2)
  def n_ref_fn_r(z):
    key = jr.PRNGKey(seed)
    delta_n = random_medium_spectral(
        sim_config, Cn2=Cn2, L0=L0, l0=l0, key=key
    )
   # Find index
    idx = jnp.clip(jnp.round(z / sim_config.dz).astype(int), 0, 
                   sim_config.nz - 1)
    return delta_n[:,:,idx]

  # Run Simulation
  #print("Running simulation...")
  solver = pws.ParaxialWaveSolver(sim_config, solver_config, pml_config, n_ref_fn_r)
  psi_final, psi_history = solver.solve(psi_0, z_0=0.0)
  #print("Simulation complete.")

  # Analytical Solution at final z
  z_final = sim_config.lz

  # For plotting and final error report, use the final step
  p_mode = 0
  l_mode = 1
  psi_analytical_full = a1*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z_final)
  p_mode = 1
  l_mode = 4
  psi_analytical_full += a2*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z_final)
  p_mode = 0
  l_mode = -6
  psi_analytical_full += a3*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z_final)
  p_mode = 1
  l_mode = 9
  psi_analytical_full += a4*get_laguerre_gaussian_analytical(sim_config, w0, power, p_mode, l_mode, z_final)
  psi_analytical = psi_analytical_full * jnp.exp(-1j * sim_config.k0 * sim_config.n0 * z_final)

  # Compute Error
  #error_field = jnp.abs(psi_final - psi_analytical)
  #l2_norm_ana = jnp.linalg.norm(psi_analytical)
  #l2_error = jnp.linalg.norm(error_field) / l2_norm_ana
  #print(f"\nFinal Relative L2 Error at z={z_final:.2f}: {l2_error:.2e}")

  # Visualize
  #plt.figure(figsize=(15, 10))
  #plt.suptitle(f"LG {a1}{a2}{a3}{a4}")

  # 1. Intensity at z=0
  #plt.subplot(2, 3, 1)
  #plt.imshow(jnp.abs(psi_0).T, origin='lower', cmap='inferno')
  #plt.title(f'Initial Intensity (z=0)')
  #plt.axis('off')

  # 2. Numerical Intensity at z=final
  #plt.subplot(2, 3, 2)
  #plt.imshow(jnp.abs(psi_final).T, origin='lower', cmap='inferno')
  #plt.title(f'Turbulent Intensity (z={z_final})')
  #plt.axis('off')

  # 3. Analytical Intensity at z=final
  #plt.subplot(2, 3, 3)
  #plt.imshow(jnp.abs(psi_analytical).T, origin='lower', cmap='inferno')
  #plt.title(f'Analytical Intensity (z={z_final})')
  #plt.axis('off')

  # 4. Error Field
  #plt.subplot(2, 3, 4)
  #plt.imshow(error_field.T, origin='lower', cmap='viridis')
  #plt.colorbar(label='|Error|')
  #plt.title('Absolute Error Field')
  #plt.axis('off')

  # 5. XZ Slice of Intensity History
  #intensity_history = jnp.abs(psi_history)**2
  #x_center = sim_config.nx // 2
  #xz_slice = intensity_history[:, x_center, :].T  # Shape (nz+1, ny)
  #plt.subplot(2, 3, 5)
  #plt.imshow(xz_slice, origin='lower', cmap='inferno')
  #plt.title('XZ Slice of Intensity History')
  #plt.axis('off')
  #plt.xlabel('Propagation Distance (z)')
  #plt.ylabel('x')

  # 6. YZ Slice of Intensity History
  #y_center = sim_config.ny // 2
  #yz_slice = intensity_history[:, :, y_center].T  # Shape (nz+1, nx)
  #plt.subplot(2, 3, 6)
  #plt.imshow(yz_slice, origin='lower', cmap='inferno')
  #plt.title('YZ Slice of Intensity History')
  #plt.axis('off')
  #plt.xlabel('Propagation Distance (z)')
  #plt.ylabel('x')

  #plt.tight_layout()
  #plt.savefig(output_filename)
  #print(f"Saved benchmark plot to {output_filename}")

  return psi_0, psi_final, psi_analytical, psi_history

def main(Cn2, h5_filename):

  # Setup Configuration
  sim_config = pws.SimulationConfig(
    nx=500, ny=500,
    dx=1e-4, dy=1e-4, dz=2.5e-2, 
    nz=100, # propagation length (2.5 m)
    wavelength=632.8e-9, # Wavelength in meters (632.8 nm)
    n0=1.33 # refractive index (underwater=1.33, vacuum=1.0)
  )
  # Run all 16 cases
  # Outer loop to make 100 at a time (current seed=20)
  for j in range(21,22):
    total_samples = 100
    psi_0s = np.zeros((total_samples, 15, sim_config.nx, sim_config.ny), dtype=np.complex64)
    psi_finals = np.zeros((total_samples, 15, sim_config.nx, sim_config.ny), dtype=np.complex64)
    psi_analyticals = np.zeros((total_samples, 15, sim_config.nx, sim_config.ny), dtype=np.complex64)
    for i in tqdm(range(total_samples)):
      idx = 0
      # Iterate over all combinations of a1, a2, a3, a4 (0 or 1), skipping the all-zero case
      for a4, a3, a2, a1 in itertools.product(range(2), repeat=4):
        if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
          continue
        seed = j*100 + i
        psi_0, psi_final, psi_analytical, _ = run_simulation(sim_config, Cn2, a1=a1, a2=a2, a3=a3, a4=a4, seed=seed)
        #psi_0s[i, idx, :, :] = jax.device_get(psi_0)
        psi_finals[i, idx, :, :] = jax.device_get(psi_final)
        #psi_analyticals[i, idx, :, :] = jax.device_get(psi_analytical)
        idx += 1
    # Save all data to .h5 file
    #h5_filename = 'new_data/laguerre_gaussian_data_test_easy.h5'
    with h5py.File(h5_filename, 'a') as f:
      if 'psi_finals' in f:
        # Resize dataset and add new data
        f['psi_finals'].resize((f['psi_finals'].shape[0] + psi_finals.shape[0]), axis=0)
        f['psi_finals'][-psi_finals.shape[0]:] = psi_finals
      else:
        # Create a resizable dataset
        f.create_dataset('psi_finals', data=psi_finals, maxshape=(None, *psi_finals.shape[1:]))
    # Wait until save is complete
    #jax.block_until_ready(psi_0s)
    #jax.block_until_ready(psi_finals)
    #jax.block_until_ready(psi_analyticals)
    #print(f"Saved all simulation data to {npz_filename}")
  print(f"Saved all simulation data to {h5_filename}")
  # Plot all 16 combinations in one plot 
  #plt.figure(figsize=(15, 10))
  #for a4 in range(0, 2):
  #  for a3 in range(0, 2):
  #    for a2 in range(0, 2):
  #      for a1 in range(0, 2):
  #        if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
  #          continue
  #        else:
  #          idx = a1*1+ a2*2 + a3*4 + a4*8
  #          plt.subplot(3, 5, idx)
  #          plt.imshow(jnp.abs(psi_0s[idx-1]).T, origin='lower', cmap='inferno')
  #          plt.title(f'LG {a1}{a2}{a3}{a4} Initial Intensity')
  #          plt.axis('off')
  #plt.tight_layout()
  #plt.savefig('laguerre_gaussian_all_initials.png')
  #print("Saved all initial condition plots to laguerre_gaussian_all_initials.png")

  #plt.figure(figsize=(15, 10))
  #for a4 in range(0, 2):
  #  for a3 in range(0, 2):
  #    for a2 in range(0, 2):
  #      for a1 in range(0, 2):
  #        if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
  #          continue
  #        else:
  #          idx = a1*1+ a2*2 + a3*4 + a4*8
  #          plt.subplot(3, 5, idx)
  #          plt.imshow(jnp.abs(psi_finals[idx-1]).T, origin='lower', cmap='inferno')
  #          plt.title(f'LG {a1}{a2}{a3}{a4} Turbulent Intensity')
  #          plt.axis('off')
  #plt.tight_layout()
  #plt.savefig('laguerre_gaussian_all_finals.png')
  #print("Saved all final condition plots to laguerre_gaussian_all_finals.png")

  #plt.figure(figsize=(15, 10))
  #for a4 in range(0, 2):
  #  for a3 in range(0, 2):
  #    for a2 in range(0, 2):
  #      for a1 in range(0, 2):
  #        if a1 == 0 and a2 == 0 and a3 == 0 and a4 == 0:
  #          continue
  #        else:
  #          idx = a1*1+ a2*2 + a3*4 + a4*8
  #          plt.subplot(3, 5, idx)
  #          plt.imshow(jnp.abs(psi_analyticals[idx-1]).T, origin='lower', cmap='inferno')
  #          plt.title(f'LG {a1}{a2}{a3}{a4} Analytical Intensity')
  #          plt.axis('off')
  #plt.tight_layout()
  #plt.savefig('laguerre_gaussian_all_analyticals.png')
  #print("Saved all analytical condition plots to laguerre_gaussian_all_analyticals.png")

if __name__ == "__main__":
  #main(Cn2=4.4e-10, h5_filename='new_data/laguerre_gaussian_data_train_easy.h5')
  #main(Cn2=6e-10, h5_filename='new_data/laguerre_gaussian_data_train_e-m_1.h5')
  #main(Cn2=8e-10, h5_filename='new_data/laguerre_gaussian_data_train_e-m_2.h5')
  #main(Cn2=1e-9, h5_filename='new_data/laguerre_gaussian_data_train_e-m_3.h5')
  #main(Cn2=3e-9, h5_filename='new_data/laguerre_gaussian_data_train_e-m_4.h5')
  #main(Cn2=4.4e-9, h5_filename='new_data/laguerre_gaussian_data_train_medium.h5')
  #main(Cn2=6e-9, h5_filename='new_data/laguerre_gaussian_data_train_m-h_1.h5')
  #main(Cn2=8e-9, h5_filename='new_data/laguerre_gaussian_data_train_m-h_2.h5')
  #main(Cn2=1e-8, h5_filename='new_data/laguerre_gaussian_data_train_m-h_3.h5')
  #main(Cn2=3e-8, h5_filename='new_data/laguerre_gaussian_data_train_m-h_4.h5')
  #main(Cn2=4.4e-8, h5_filename='new_data/laguerre_gaussian_data_train_hard.h5')
  main(Cn2=6e-8, h5_filename='new_data/laguerre_gaussian_data_test_v-hard.h5')
  main(Cn2=8e-8, h5_filename='new_data/laguerre_gaussian_data_test_v-hard_1.h5')
