# mdext-ddft

Molecular dynamics in external potentials using PyLAMMPS. This is a fork of
[mdext](https://github.com/shankar1729/mdext), extended to generate the reference data
for **underdamped dynamical density functional theory (DDFT)**: time-resolved density,
current and internal-force profiles of a Lennard-Jones fluid in 1D external potentials, simulated
with a Langevin thermostat.

The data is used by [neural-ddft-pcm](https://github.com/Sidlertime/neural-ddft-pcm) to
train and evaluate a hybrid DDFT model (PCM free-energy functional + learned
superadiabatic force). Changes compared to upstream:
- current profiles `vz` (= n⟨v_z⟩) in the collected HDF5 files;
- force sampling: internal force density `fz_int` and kinetic stress `kzz` (`--sample_forces`);
- corrected temperature: strong thermostat during equilibration (`--Tdamp_equil`) and a
  correction of the noise lost at LAMMPS run boundaries (see
  [Temperature](#temperature-corrected-protocol-v20-and-the-report-data-v10-report));
- tabulated external potentials (`InterpolatedPotential`, `lj.py --h5_file`);
- Green-Kubo viscosity with independent replicas;
- the potential definitions and run scripts in `examples/lj/` (`run_collection.sh`, `average_chunks.py`).

## Installation

**Platforms:** Linux and macOS. LAMMPS is not available for Windows on conda-forge; on
Windows, use WSL2.

The repository works on its own. `environment.yml` installs LAMMPS (with its Python module),
mpi4py and the other dependencies from conda-forge, and installs this package in editable
mode:

```bash
git clone https://github.com/Sidlertime/mdext-ddft.git
cd mdext-ddft
mamba env create -f environment.yml      # or: conda env create -f environment.yml
mamba activate mdext-ddft
```

Together with the other two project repositories, clone all three next to each other:

```
workspace/
├── neural-ddft-pcm/   git clone https://github.com/Sidlertime/neural-ddft-pcm.git
├── goddard/           git clone https://github.com/Sidlertime/goddard-ddft.git goddard
└── mdext-ddft/        git clone https://github.com/Sidlertime/mdext-ddft.git
```

On Linux you can also add LAMMPS to the `neural-ddft` environment of neural-ddft-pcm instead
of using a second environment:
`mamba install -n neural-ddft -c conda-forge lammps=2024.08.29 mpi4py`, then run
`pip install -e .` here.

### Quick test

There is no unit-test suite. A short simulation (1 trial, 10 cycles, a few seconds) checks
the whole chain: LAMMPS, the external potential and the HDF5 output.

```bash
cd examples/lj
python potentials.py mg1
TRIALS=1 EQUIL=10 COLLECT=10 TAG=smoketest ./run_collection.sh mg1
```

`logs/smoketest_mg1_c0.log` should contain `Using InterpolatedPotential from mg1.h5`, and
`results/<date>_smoketest_mg1/avg_1/` should contain `collection.000.h5` to `collection.009.h5`
with the keys `n`, `vz`, `fz_int`, `kzz`, `r` and `V`.

## Reproducing the reference data

All commands run in `examples/lj/`. Units are reduced Lennard-Jones units (T = 2,
bulk density 0.6, periodic box of 10σ). The density grid spacing is σ/32, and the MD time
step is 0.001τ. Every saved frame is one collection cycle of 10 MD steps (0.01τ).

### 1. External potentials

```bash
python potentials.py              # writes mg1, mg2, s1, s2, s3, gausin1 (.h5)
python potentials.py --reference  # downloads 3a-3d from Zenodo, writes 3a.h5-3d.h5
python potentials.py --list       # prints all names and value ranges
```

- `gaussian` is built into `lj.py` (U0 = 5, μ = 5, σ = 2) and needs no file. It is wider
  than the Gaussian of Ram et al. (2025), which has σ = 1.
- `3a`–`3d` are the reference potentials of
  [Ram et al. (2025)](https://doi.org/10.1103/22fd-ykkb) (Fig. 3a–d). They are not
  analytic, but are stored in every frame of the authors' Brownian dynamics data on
  [Zenodo](https://doi.org/10.5281/zenodo.17116150) (CC BY 4.0):

  | Potential | Zenodo archive |
  |---|---|
  | 3a | `bd-g28-closed-dz100.zip` |
  | 3b | `bd-g3-closed-dz100.zip` |
  | 3c | `bd-g4-closed-dz100.zip` |
  | 3d | `bd-g14-closed-dz100.zip` |

  `python potentials.py --reference` downloads the four archives (about 8 MB each) and writes
  `3a.h5`–`3d.h5` from the stored `r` and `V`. Add `--cache_dir <folder>` to keep the archives.

| Name | Definition V(z), with g(μ,s) = exp(−(z−μ)²/2s²) and L = 10 |
|---|---|
| mg1 | 4 g(2.5, 0.8) + 6 g(7, 1.2) |
| mg2 | 4 g(1.5, 0.6) + 6 g(5, 0.9) + 5 g(8.5, 0.7) |
| s1 | 3 [1 − cos(4πz/L)] |
| s2 | 2 [1 − cos(4πz/L)] + 1.5 [1 − cos(10πz/L + 0.7)] |
| s3 | 1.5 [1 − cos(2πz/L)] + 1.5 [1 − cos(8πz/L + 1.1)] + [1 − cos(14πz/L + 2.3)] |
| gausin1 | 4 g(3, 1) + 4 g(7, 1) + 0.75 [1 − cos(12πz/L)] |

### 2. Langevin reference trajectories

`run_collection.sh` simulates one or more potentials with the settings of the reference data:
- each trial starts from a minimised configuration and equilibrates for 200 cycles (2τ) without
  the external potential, under a strong Langevin thermostat (Tdamp = 0.1);
- the potential is then switched on and 400 frames (4τ) are collected at the physical friction
  γ = 1/Tdamp = 0.1;
- the trials are averaged. Trial i uses the random seed i + 1, so the result does not depend on
  how the trials are split over processes (`CHUNKS`).

```bash
CHUNKS=4 ./run_collection.sh mg1 mg2 s1 s2 s3 gausin1 3b 3c 3d   # 500 trials each
TRIALS=2000 CHUNKS=8 ./run_collection.sh 3a s1 mg2 s2 gausin1   # 2000 trials each
TDAMP=20 TAG=ref_gamma005 ./run_collection.sh gaussian           # friction study, gamma = 0.05
```

- **Runtime:** one trial takes about 17 s on one CPU core (about 20 s with force sampling), so
  500 trials take about 2.4 h per core. `CHUNKS=n` runs n processes in parallel.
- **Output:** `results/<date>_<TAG>_<potential>/avg_<trials>/collection.NNN.h5`, one file per
  frame, with
  - `r` (grid) and `V` (external potential);
  - `n`: density;
  - `vz`: the particle **current** J = n⟨v_z⟩ (not the velocity; v = J/n);
  - `fz_int`: internal (pair) force density n⟨f_int,z⟩, and `kzz`: kinetic stress m n⟨v_z²⟩
    (force sampling, `SAMPLE_FORCES=1`).

  The trials of each chunk stay in `results/<date>_<TAG>_<potential>_c<k>_langevin_01/trials/`;
  delete them once the average is written.
- **For neural-ddft-pcm:** link each `avg_<trials>` folder to
  `neural-ddft-pcm/data/lj_data/ref_<dataset>_langevin_01/avg_<trials>`. The final results use
  the dataset names `<potential>_full` (2000 trials) and `<potential>_trueT` (500 trials), e.g.

  ```bash
  mkdir -p ../../../neural-ddft-pcm/data/lj_data/ref_3a_full_langevin_01
  ln -s "$PWD/results/<date>_ref_3a/avg_2000" ../../../neural-ddft-pcm/data/lj_data/ref_3a_full_langevin_01/avg_2000
  ```

#### Temperature: corrected protocol (v2.0) and the report data (v1.0-report)

The data of the IDP report was generated with two errors in the temperature, found later by
force sampling:
1. **Equilibration too cold.** The minimised start has almost no potential energy; after
   drawing velocities at T = 2, equipartition halves T, and the weak thermostat (Tdamp = 10)
   cannot recover within the 2τ equilibration. The collection then heated from T ≈ 0.94 to 1.5.
   Fix: `--Tdamp_equil 0.1` (strong thermostat during the equilibration only).
2. **Run boundaries remove noise.** mdext runs LAMMPS in cycles of `run 10`; each `run` draws
   a fresh Langevin random force, so the step at a run boundary gets half the noise variance.
   The stationary temperature is T (1 − 1/(2n)) for n steps per run, i.e. 1.90 instead of 2.
   Fix: `MD.langevin_target` scales the thermostat target by 2n/(2n − 1) (verified in plain
   LAMMPS: n = 5, 10, 20 give 1.80, 1.90, 1.96 without and 2.00 with the correction).

With both fixes the density-weighted kinetic temperature kzz/n − m v² is 2.00 at the start of
every collection. Strongly driven potentials heat up locally while they flow (e.g. 3b to about
2.15), which is physical. To regenerate the report data, use the tag `v1.0-report` of this
repository (`TRIALS=2000 ./run_collection.sh 3a`, no force sampling).

### 3. Viscosity (Green-Kubo)

The viscosity η of the bulk fluid enters the DDFT momentum equation. It is measured from the
stress autocorrelation in 16 independent replicas: equilibration under a strong Langevin
thermostat, then sampling in NVE. The measured mean NVE temperature enters the Green-Kubo
prefactor V/(kT).

```bash
python lj.py --run_id visc_gk --run_type visc_gk --integrator langevin --Tdamp 10 --Tdamp_equil 0.1 \
    --equilibration_steps 500 --diffusion_steps 10000 --N_replicas 16
python plot_visc_gk.py results/<date>_visc_gk_langevin_01
```

The result is η = 0.912 ± 0.076 (mean ± standard error over 16 replicas, T = 2.005 during the
sampling). Single replicas scatter strongly, so use the mean, not a single run. The report used
η = 0.81 ± 0.07 from equilibrations at the wrong temperature (and 0.6944 for the solver).

## Additional information

- The friction of the Langevin thermostat is γ = m/Tdamp. `lj.py`'s own default Tdamp is
  100, while the reference data uses Tdamp = 10 (γ = 0.1).
- `lj.py --h5_file` silently falls back to the Gaussian potential if the file does not exist.
  `run_collection.sh` checks for the file first.
- The original mdext examples (water, molten salt) are kept unchanged in `examples/`.

## License and attribution

BSD 3-Clause, see [LICENSE](LICENSE) (original mdext, © 2022 BEAST collaboration) and
[NOTICE.md](NOTICE.md) for the modifications.
