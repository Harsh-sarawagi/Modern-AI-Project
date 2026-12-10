# Policy Gradient Methods on MuJoCo

## Problem and methodology

Compare from-scratch Vanilla Policy Gradient (VPG), Proximal Policy Optimization (PPO), and Trust Region Policy Optimization (TRPO) on `HalfCheetah-v4` and `Walker2d-v4`. Each algorithm/task combination has two training seeds (0, 1), with 1,000,000 transitions per run.

The [complete original notebook](notebooks/policy_gradient_comparison.ipynb) is the primary reference. `src/` extracts reusable definitions without changing their mathematical implementation; known original defects are retained and [documented separately](../docs/known_issues.md).

## Implementation and setup

The actor and critic each use two 64-unit tanh hidden layers. The actor has a learned diagonal Gaussian standard deviation; sampled latent actions pass through tanh and are rescaled to action bounds, with the log-density correction included. Evaluation uses the squashed Gaussian mean. GAE supplies normalized policy advantages; discounted bootstrapped reward-to-go supplies critic targets.

| Setting | Original value |
| --- | --- |
| Discount / GAE lambda | 0.99 / 0.95 |
| Rollout length | 2,048 transitions |
| Policy / value learning rate | 0.0003 / 0.001 |
| Gradient norm cap | 0.5 |
| VPG critic updates | 10 full-batch updates per rollout |
| PPO | clip 0.2; up to 10 epochs; minibatch 64 |
| PPO early stop | cumulative mean approximate KL > 0.015 |
| TRPO | max KL 0.01; 10 conjugate-gradient iterations; damping 0.1 |
| TRPO line search | 10 attempts; backtracking coefficient 0.8 |
| TRPO critic updates | 1 full-batch update per rollout |
| Evaluation | 5 deterministic episodes per run |

The [configuration snapshot](configs/original_hyperparameters.json) records all dataclass defaults; `value_epochs` is not used by TRPO. Global/smoke-test seed is 778. Python, NumPy, PyTorch and environment resets are seeded. Saved PPO/TRPO messages identify an NVIDIA GeForce RTX 3050 Laptop GPU. Exact library, CUDA, driver and MuJoCo package versions are unavailable; notebook metadata records Python 3.11.16.

VPG takes one policy-gradient step per rollout. PPO optimizes clipped importance ratios over shuffled minibatches. TRPO computes an analytical Gaussian KL, Fisher-vector products, a conjugate-gradient direction, and a backtracking step satisfying its KL cap and surrogate-improvement check.

## Original results

Five-episode mean evaluation returns, shown to two decimal places:

| Algorithm | HalfCheetah seed 0 | HalfCheetah seed 1 | Walker2d seed 0 | Walker2d seed 1 |
| --- | ---: | ---: | ---: | ---: |
| VPG, saved-checkpoint evaluation | 615.17 | 408.74 | 248.28 | 245.74 |
| PPO, post-training evaluation | 1411.87 | 3855.21 | 1974.43 | 891.26 |
| TRPO, saved-checkpoint evaluation | 2247.40 | 1878.72 | 445.22 | 364.27 |

VPG/TRPO saved-checkpoint evaluations start at reset seed `20000 + training_seed`; PPO post-training evaluations use `10000 + training_seed` for HalfCheetah and `11000 + training_seed` for Walker2d. The notebook also retains an earlier VPG evaluation pass with different values. [The transcribed evaluation CSV](results/evaluations/original_notebook_evaluations.csv) preserves both VPG passes, source cell numbers, evaluation seeds and available episode-level outputs. TRPO table values retain the displayed precision. This CSV was extracted from existing outputs, not recovered from missing original CSV files.

PPO has the highest observed return in each task but substantial between-seed variation. TRPO's HalfCheetah returns exceed VPG's; Walker2d episodes remain short for VPG/TRPO. HalfCheetah episode lengths stay at the 1,000-step time limit, so length alone is not a measure of control quality. Different evaluation seeds, critic-update schedules and known rollout defects limit causal conclusions about algorithm superiority.

### Preserved visualizations

![PPO HalfCheetah return](results/plots/ppo_HalfCheetah-v4_return_vs_steps.png)
![TRPO Walker2d return](results/plots/TRPO_Walker2d-v4_return_vs_steps.png)

All 12 supplied plots are in [results/plots](results/plots/); the 12 notebook-embedded images are separately preserved in `results/plots/notebook_embedded/`. Six original MP4s are in [results/videos](results/videos/). The [original report](../docs/original_rl_report.pdf) is retained unchanged. Training curves show stochastic rollout returns with rolling-window smoothing; evaluation returns use deterministic actions and need not match curve endpoints.

## Reproduce

Install `../requirements/rl.txt` using the root installation instructions. Open the notebook with its `notebooks/` folder as the working directory and select your Python kernel. Run top to bottom to regenerate missing checkpoints and CSV histories before checkpoint evaluation, plotting and videos. GPU is selected automatically when CUDA is available; MuJoCo simulation runs on CPU. Rendering requires a working MuJoCo/OpenGL setup and MP4 encoding support.

The original `cs778_outputs/` relative path is unchanged and ignored by Git. Do not redirect new output into the archived `results/` folders. Checkpoints are saved every rollout; they were not supplied, and loading cells cannot run standalone. Full execution overwrites in-memory notebook outputs; use a local notebook copy if you need to retain the displayed historical outputs while experimenting.

For optional module use, start Python from `01_reinforcement_learning/`:

```python
from src.vpg import train_vpg
# policy, critic, history, checkpoint = train_vpg("HalfCheetah-v4", 0)
```

Importing these modules reproduces shared initialization (seeding and creating `cs778_outputs/` directories), but does not launch experiments. Modify the shared `src.utils.CONFIG` object for local experiments. The JSON snapshot is documentation, not an automatically loaded configuration. Any bug fixes or new experiments should be placed in a separately named version with separate outputs; none are included here.
