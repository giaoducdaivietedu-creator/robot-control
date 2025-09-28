
# HumanoidRL + HC/T+H Smoother

<p align="center">
  <a href="https://www.youtube.com/watch?v=ZgfNzGAkk2Q">
    <img src="https://github.com/user-attachments/assets/5211cdcd-2267-497b-bd66-ac833703a134" alt="humanoid-walk" width="1000"/>
  </a>
</p>

Lightweight MuJoCo locomotion code with:
- **HC/T+H Spectral Action Smoother** (DCT-II, Neumann Laplacian prior) for low-jerk control
- **Detached PPO integration** (log‐prob on raw actions; env gets smoothed actions)
- **Diagnostics**: jerk and Welch high-frequency (HF) ratio
- Optional **Toeplitz+Hankel (T+H) implicit corrector** for impulse de-ringing

The repo is minimal and easy to adapt to new humanoids (JVRC-1, H1, …).

---

## Repo Layout

```

LearningHumanoidWalking/
├── envs/                # Action/obs spaces, PD gains, sim step, decimation, reset, etc.
├── tasks/               # Rewards, terminations, curriculum hooks
├── rl/                  # PPO loop, actor/critic, obs norm, storage
├── smoothers/           # HC/T+H, EMA, Butterworth variants, diagnostics helpers
├── models/              # MuJoCo XMLs/meshes/textures (JVRC, H1, ...)
├── scripts/             # Rollouts, debugging, plotting (Welch PSD, jerk)
└── run_experiment.py    # CLI entry for train/eval

````

---

## Requirements

- Python: **3.12.4**
- pip:
  - `mujoco==3.2.2`
  - `mujoco-python-viewer`
  - `torch==2.5.1`
  - `ray==2.40.0`
  - `numpy`, `scipy`, `transforms3d`, `matplotlib`, `tqdm`
  - `intel-openmp` (optional, speeds up BLAS)
  
Headless EGL (optional):
```bash
export MUJOCO_GL=egl
````

Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install mujoco==3.2.2 mujoco-python-viewer torch==2.5.1 ray==2.40.0 \
            numpy scipy transforms3d matplotlib tqdm intel-openmp
```

---

## Environments

| Task                     | `--env` name |
| ------------------------ | ------------ |
| Basic Standing           | `h1`         |
| Basic Walking            | `jvrc_walk`  |
| Stepping (planned steps) | `jvrc_step`  |

> XMLs live in `models/`. Adapt PD gains and action scaling in `envs/`.

---

## HC/T+H Smoother (what it is)

A streaming spectral filter per DoF:

* Window length `W∈{16,32}`, hop `H=W/2`
* DCT-II analysis with Hann window
* Per-mode gain
  `G(k) = (1 + γ λ_k^p + δ λ_k^{2p})^{-1}`, with `λ_k = 2 - 2 cos(πk/W)` (Neumann Laplacian)
* Optional **Wiener blend**: `G_wien = Sxx / (Sxx + σ²)` with EMA PSD
* Safety: cap top fraction `ρ` to `c`, isotonic decrease in `k`
* **Online**: inverse DCT and emit last sample (zero algorithmic latency)

Variants available in code: `none | ema | butter | hc` (`hc` = HC/T+H)

---

## Quick Start

### Train

```bash
python run_experiment.py train \
  --logdir logs/jvrc_walk_hc \
  --num_procs 8 \
  --env jvrc_walk \
  --smoother hc \
  --W 32 --gamma 0.18 --p 2 --delta 0.02 \
  --wiener 1 --eta 0.6 --sigma2 1e-2 \
  --cap_rho 0.25 --cap_c 0.2 \
  --jerk_weight 1.0 --hf_cut 5.0
```

**Notes**

* PPO stores log-probs of **raw** actions; the env receives **smoothed** actions.
* Try `--smoother none|ema|butter|hc` for ablations.

### Evaluate / Play

```bash
python run_experiment.py eval \
  --logdir logs/jvrc_walk_hc/actor.pt \
  --env jvrc_walk
```

### Stepper Debug (footstep task)

```bash
PYTHONPATH=.:$PYTHONPATH \
python scripts/debug_stepper.py --path logs/jvrc_step_hc
```

---

## CLI Flags (Smoother)

* `--smoother` `none|ema|butter|hc`
* HC/T+H core:
  `--W {16,32}  --gamma FLOAT  --p {1,2}  --delta FLOAT`
* Adaptive blend:
  `--wiener {0,1}  --eta FLOAT  --sigma2 FLOAT  --psd_alpha 0.9`
* High-band safety:
  `--cap_rho FLOAT  --cap_c FLOAT  --isotonic {0,1}`
* Diagnostics:
  `--hf_cut 5.0  --jerk_weight 1.0`

---

## Diagnostics

We log:

* **Jerk**: mean absolute first difference × control rate
* **HF ratio**: Welch PSD power above `--hf_cut` divided by total

Plots/scripts:

```bash
python scripts/plot_psd.py --path logs/jvrc_walk_hc
python scripts/plot_jerk.py --path logs/jvrc_walk_hc
```

---

## Add Your Robot (quick checklist)

1. **MuJoCo XML** in `models/<robot>.xml` (actuators, joint limits).
2. **Env** in `envs/<robot>_env.py`:

   * Action scaling, PD gains, decimation, observation dict.
3. **Task** in `tasks/<task>.py`:

   * Rewards, terminations, curriculum (optional).
4. Update `run_experiment.py` to register `--env <name>`.

---

## Expected Behaviors

* *Stairs up/down*, *curves*, *push recoveries* depending on the task.
* With `--smoother hc` you should see **jerk ↓** and **HF ratio ↓** with similar or improved return.

---

## Citations

If this code or the HC/T+H smoother helps your research, please cite:

**Humanoid locomotion (baseline tasks)**

```bibtex
@inproceedings{singh2024robust,
  title={Robust Humanoid Walking on Compliant and Uneven Terrain with Deep Reinforcement Learning},
  author={Singh, Rohan P and Morisawa, Mitsuharu and Benallegue, Mehdi and Xie, Zhaoming and Kanehiro, Fumio},
  booktitle={2024 IEEE-RAS 23rd International Conference on Humanoid Robots (Humanoids)},
  pages={497--504},
  year={2024},
  organization={IEEE}
}
```

```bibtex
@article{xie2023learning,
  title={Learning bipedal walking for humanoids with current feedback},
  author={Singh, Rohan Pratap and Xie, Zhaoming and Gergondet, Pierre and Kanehiro, Fumio},
  journal={IEEE Access},
  volume={11},
  pages={82013--82023},
  year={2023}
}
```

```bibtex
@inproceedings{singh2022learning,
  title={Learning Bipedal Walking On Planned Footsteps For Humanoid Robots},
  author={Singh, Rohan P and Benallegue, Mehdi and Morisawa, Mitsuharu and Cisneros, Rafael and Kanehiro, Fumio},
  booktitle={2022 IEEE-RAS 21st International Conference on Humanoid Robots (Humanoids)},
  pages={686--693},
  year={2022}
}
```

**Action smoothing (methodology)**

```bibtex
@misc{hc_th_smoother_2025,
  title={HC/T+H Spectral Action Smoothing for Humanoid RL},
  author={Tran Kim Huong and collaborators},
  howpublished={},
  year={2025}
}
```

---

## Credits

* Base structure inspired by [apex]. Clock-based rewards and several task ideas trace to OSU DRL (Cassie).
* We thank the authors of the humanoid walking works above for open resources.



