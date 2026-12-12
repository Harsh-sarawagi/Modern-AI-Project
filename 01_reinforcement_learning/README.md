# CS778: Policy Gradient Methods on MuJoCo

From-scratch **VPG, clipped PPO and TRPO** on **HalfCheetah-v4** and **Walker2d-v4**. All twelve corrected runs completed: three algorithms, two environments, seeds 0 and 1, and **1,000,000 environment transitions per run**. No prebuilt RL algorithm is used.

## Submission

- [Final notebook](cs778_rl_final.ipynb): shared rollout/GAE/evaluation/checkpoint utilities and separate VPG, PPO and TRPO updates.
- [Final-results report](report.pdf).
- [Learning plots](results/plots/): episodic return and episode length versus environment steps, with separate seed curves. Smoothing is visual only.
- [Evaluations and provenance](results/evaluations/): twelve five-episode evaluations, combined comparison, exact configuration/runtime and selected-video hashes.
- [Six final videos](results/videos/): new corrected seed-0, 1M-step checkpoints only.

## Setup and execution

Verified training environment: Python 3.13.5, PyTorch 2.11.0+cu128, CUDA 12.8, NVIDIA RTX 3050 Laptop GPU (4 GB), Gymnasium 1.4.0 and MuJoCo 4.1.0. MuJoCo physics runs on CPU; policy/value computation runs on CUDA. Package pins record this final environment, not the unknown original submission environment.

From the repository root, use an existing compatible environment or install the following into your chosen environment:

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r 01_reinforcement_learning/requirements.txt
python -m pip install jupyterlab
python -m jupyter lab
```

Open `01_reinforcement_learning/cs778_rl_final.ipynb`. Default **`RUN_EXPERIMENTS=False`** displays the committed results and videos without training or model downloads. Training requires a CUDA-enabled kernel: set `RUN_EXPERIMENTS=True` and select a **fresh `OUTPUT_ROOT`**. `REQUIRE_CUDA=True` verifies an actual CUDA operation and stops if GPU execution is unavailable. Run validation and inspect the smoke camera videos; explicitly approve `visual_review_approved` in the validation record only after review. The full-run gate refuses an unreviewed/failed validation. Do not overwrite the completed local archive or treat smoke runs as full results.

To resume an interrupted experiment, keep its output directory/configuration, confirm no worker is active, and rerun the full-experiment cell. Checkpoints contain optimizer, RNG and simulator state. A lock prevents concurrent trainers; remove a stale lock only after checking its PID. Checkpoints, raw training histories, exact executed source and original artifacts remain in ignored local recovery folders; they are not distributed with this lightweight submission. Fresh clones can inspect all saved results immediately but must retrain to recreate checkpoints. Full reproduction requires twelve million training transitions and rendering/MP4 support.

## Methods and settings

Actor and critic use two 64-unit tanh layers. The Gaussian latent action is tanh-squashed and rescaled to action bounds, with a stable log-density Jacobian. True terminal states do not bootstrap; time limits use the actual pre-reset final observation. GAE traces stop at episode boundaries. Evaluation uses deterministic transformed mean actions, five reset seeds starting at 20000, separately from stochastic training returns.

Gamma/lambda: 0.99/0.95; rollout: 2048; policy/value learning rates: 0.0003/0.001; gradient cap: 0.5. VPG uses a single likelihood-ratio policy update. PPO retains frozen behavior log probabilities, shuffled minibatches of 64, clip 0.2 and up to 10 epochs with KL stopping. TRPO uses analytical old-to-new Gaussian KL, damped Fisher-vector products, conjugate gradients and backtracking with rollback; maximum KL 0.01, damping 0.1, 10 CG iterations and 10 backtracking attempts. The corrected implementation honors ten critic epochs, including TRPO; the original submission's TRPO used one despite its configuration. This correction predates packaging. No algorithms, architectures, hyperparameters or budgets were changed during GitHub preparation.

## Completed results

Mean deterministic evaluation returns (five episodes). Every entry is a completed 1M-transition run:

| Algorithm | Environment | Seed 0 | Seed 1 |
| --- | --- | ---: | ---: |
| VPG | HalfCheetah-v4 | 631.058 | 730.920 |
| VPG | Walker2d-v4 | 249.517 | 248.715 |
| PPO | HalfCheetah-v4 | 1420.775 | 2317.056 |
| PPO | Walker2d-v4 | 3511.948 | 3277.394 |
| TRPO | HalfCheetah-v4 | 1431.917 | 2232.189 |
| TRPO | Walker2d-v4 | 440.076 | 1262.429 |

These are actual corrected-run measurements, not reused original results. Two seeds provide limited uncertainty estimates; deterministic evaluation returns need not match stochastic training-curve endpoints. Historical hardware/package and evaluation-seed differences limit causal comparisons with original experiments. The `checkpoint` CSV column records the source checkpoint filename; those recovery files are intentionally excluded from Git.

## Final videos

| Algorithm | HalfCheetah-v4 | Walker2d-v4 |
| --- | --- | --- |
| VPG | [MP4](results/videos/VPG_HalfCheetah.mp4) | [MP4](results/videos/VPG_Walker2d.mp4) |
| PPO | [MP4](results/videos/PPO_HalfCheetah.mp4) | [MP4](results/videos/PPO_Walker2d.mp4) |
| TRPO | [MP4](results/videos/TRPO_HalfCheetah.mp4) | [MP4](results/videos/TRPO_Walker2d.mp4) |

Seed 0 is selected consistently for every pair, not by score. Each file is exactly **10 seconds, 200 unique frames, 20 FPS, 960x540**, with a side-following camera. Episodes ending early restart with successive reset seeds (20000, 20001, ...); visible cuts are intentional. Every full MP4 was decoded, representative frames visually reviewed, and video/checkpoint hashes verified. Walker2d falls remain visible; camera changes do not imply improved policy quality. Original and prior-checkpoint videos are preserved locally and excluded from this submission.

## Validation and integrity

Notebook schema/syntax/imports and the saved-results execution path pass. All 12 final checkpoints load on verified CUDA and match algorithm/environment/seed/step metadata. Six focused tests passed for boundaries/GAE/actions/CG, locking, raw plot-data preservation, exact partial-episode resume, saturated latent likelihoods and TRPO line-search rollback. Original submission artifacts and prior-run hashes remain preserved. Gymnasium/MuJoCo deprecation warnings are retained rather than changing the environment versions. No full training was launched during packaging. Assignment 2 was not changed or staged.

## Helper-function review

The notebook is the single runnable implementation; no standalone runner, cleanup, audit, live-report or prior-policy video pipeline is needed. Shared environment/device conversion, rollout collection, returns/GAE, optimizer steps, evaluation, checkpointing and logging helpers remain because they avoid duplication or isolate a clear mathematical operation. TRPO's Fisher-vector product, conjugate-gradient and backtracking functions remain separate so its trust-region mathematics is visible. A helper called once is retained when its name makes the calculation easier to explain.

`record_video` is the only recorder. It accepts corrected checkpoints directly, creates only video output folders, uses deterministic actions and the reviewed side camera, and records ten seconds with seeded restarts. Decoded-frame verification, contact sheets and checkpoint/video hashes remain. The obsolete prior-checkpoint loader hook, unused per-frame metadata and duplicate raw-frame checks were removed. Section 13 shows a short six-checkpoint recording loop. Existing final MP4s were not regenerated or changed.

Historical standalone scripts and the duplicated original `src/` extraction are preserved in an ignored local recovery ZIP; they are not alternate production implementations. Local focused tests read notebook definitions directly, without a CLI wrapper. No dependencies, algorithms, architectures, training settings or saved experimental results changed in this review.
