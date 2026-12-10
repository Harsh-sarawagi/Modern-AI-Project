# CS778: Reinforcement Learning and Transformer Inference

Two completed course assignments exploring policy optimization for continuous control and efficient autoregressive language-model inference. This portfolio preserves the original experiments, explanations, saved outputs, plots, and videos. The repository name leaves room for future alignment work; **no RLHF or Assignment 3 implementation is included**. The supplied Assignment 2 task-3 PDF is preserved only as an existing submission artifact.

| Project | Concepts | Details |
| --- | --- | --- |
| Policy gradient comparison | VPG, PPO, TRPO, Gaussian policies, GAE, MuJoCo | [RL project](01_reinforcement_learning/README.md) |
| Transformer inference | Batched decoding, KV caching, sampling, masks and positions | [Inference project](02_transformer_inference/README.md) |

Built with Python, PyTorch, Gymnasium/MuJoCo, NumPy, pandas, Matplotlib, ImageIO and Hugging Face Transformers.

## Layout

```text
01_reinforcement_learning/     # complete notebook, extracted code, configuration, original results
02_transformer_inference/      # complete notebook, decoding/timing modules, saved benchmarks
requirements/                 # separate runtime dependencies
docs/                         # architecture, references, provenance, known issues, original PDFs
environment.yml               # convenience environment, not an original lockfile
```

## Run locally

From this repository directory:

```bash
conda env create -f environment.yml
conda activate cs778-rl-llm
python -m ipykernel install --user --name cs778-rl-llm --display-name "CS778 RL and inference"
jupyter lab
```

Alternatively create a Python environment, install `jupyterlab ipykernel` and either `pip install -r requirements/rl.txt` or `pip install -r requirements/inference.txt`. Install both files to run both projects. Select the installed kernel when opening a notebook; the RL notebook retains its original kernel display name.

Open `01_reinforcement_learning/notebooks/policy_gradient_comparison.ipynb` or `02_transformer_inference/notebooks/parallel_generation.ipynb`. Use the notebook's folder as its working directory. Read the project reproduction notes before running all cells: RL includes 12 million training transitions plus smoke tests, and the uncached inference benchmark took about 15.5 minutes in the saved run.

## Integrity and reproducibility

Both notebooks are byte-identical copies, including all outputs and metadata. Extracted definitions retain their original logic; they supplement rather than replace the notebooks. Existing source folders were not deleted or modified. New RL runs write to ignored, working-directory-relative `cs778_outputs/`; archived results remain under each project's `results/`.

The original dependency versions, RL checkpoints, and training-history CSVs were not supplied. The convenience environment uses Python 3.11; notebook metadata records Python 3.11.16 for RL and 3.13.11 for inference. Dependencies are intentionally not presented as a verified historical lockfile. No experiments were rerun during organization.

See [known issues](docs/known_issues.md), [architecture](docs/architecture.md), [file mapping and provenance](docs/provenance.md), and [references](docs/references.md). Saved results are historical observations, not corrected or newly validated measurements.
