# Joint reconstruction of H(z) and fσ8(z) with a physics-informed neural network

Code accompanying the paper:

> *Joint model-independent reconstruction of H(z) and fσ8(z) via a physics-informed neural network*
> K. Dialektopoulos, submitted to JCAP (2026)

## What this does

A dual-head physics-informed neural network (PINN) reconstructs H(z) and fσ8(z) simultaneously from observational data, without assuming a cosmological model. The two output heads share a common backbone and are coupled through a physics penalty: the network is penalized at every training step for violating the linear growth ODE. This enforces internal consistency between the Hubble expansion and the growth of structure, rather than checking it after the fact.

The uncertainty is quantified by an ensemble of 100 independently initialized networks trained from different random seeds.

## Repository layout

```
dual_head_pinn/
  config.yaml           # all hyperparameters and run settings
  train_ensemble.py     # main entry point
  pinn/
    model.py            # dual-head network architecture
    physics.py          # growth ODE residual and physics loss
    train.py            # training loop with LR scheduling and checkpointing
    data_loader.py      # data loading and H0 prior injection
    utils.py            # seeds, config I/O, directory helpers
  data/
    hz_data.txt         # H(z) compilation (32 CC + 18 BAO measurements)
    fsigma8_data.txt    # fσ8(z) RSD compilation (Kazantzidis & Perivolaropoulos 2018)
  null_tests.py         # Om(z) and Omfσ8(z) null test diagnostics
  plot_results.py       # reconstruction figures (single run)
  plot_hz_comparison.py
  plot_fs8_comparison.py
  plot_om_comparison.py
  plot_omfs8_comparison.py
  tests/                # unit tests for model, physics, ensemble
```

## Requirements

```
torch>=2.0
numpy>=1.24
scipy>=1.10
matplotlib>=3.7
pyyaml>=6.0
```

Install with:

```bash
pip install torch numpy scipy matplotlib pyyaml
```

## Reproducing the results

All three runs use `λ=0.1` and 100 ensemble members (50 000 epochs each). Run from inside `dual_head_pinn/`.

**No H0 prior (free reconstruction):**
```bash
python train_ensemble.py --lambda_physics 0.1 --results_dir results/lambda_0.1
```

**SH0ES prior (H0 = 73.04 ± 1.04 km/s/Mpc):**
```bash
python train_ensemble.py --lambda_physics 0.1 --h0_prior SH0ES --results_dir results/lambda_0.1_SH0ES
```

**H0dN prior (H0 = 73.50 ± 0.81 km/s/Mpc):**
```bash
python train_ensemble.py --lambda_physics 0.1 --h0_prior H0dN --results_dir results/lambda_0.1_H0dN
```

The number of parallel workers defaults to 4. On a machine with more CPU cores or a GPU, increase it:

```bash
python train_ensemble.py --n_workers 8 ...
```

After training, generate the comparison figures:

```bash
python plot_hz_comparison.py
python plot_fs8_comparison.py
python plot_om_comparison.py
python plot_omfs8_comparison.py
```

## Key results

| Run | H0 [km/s/Mpc] | fσ8(0) |
|-----|--------------|--------|
| No prior | 48.1 ± 1.4 | 0.512 ± 0.005 |
| SH0ES prior | 73.04 (fixed) | 0.397 ± 0.007 |
| H0dN prior | 73.50 (fixed) | 0.397 ± 0.008 |

When anchored to a high H0, the network recovers a suppressed fσ8, consistent with the σ8 tension reported in the literature.

## Data sources

**H(z):** 32 cosmic chronometer measurements (Moresco et al. 2012, 2015, 2016, 2020; Borghi et al. 2022) and 18 BAO-derived points (Gaztañaga et al. 2009; Blake et al. 2012; Alam et al. 2017; du Mas des Bourboux et al. 2020; Font-Ribera et al. 2014), converted using a fiducial sound horizon r_d = 147.09 Mpc (Planck 2018).

**fσ8(z):** RSD compilation from Kazantzidis & Perivolaropoulos (2018).

## Reference

The main methodological comparison is:

Kazantzidis & Perivolaropoulos (2022), *Constraining power of cosmological observables: blind redshift spots and optimal cosmological parameter extractors*, JCAP 02 (2022) 023, [arXiv:2111.11462](https://arxiv.org/abs/2111.11462)
