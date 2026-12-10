# File mapping and preservation

| Supplied material | Portfolio destination | Treatment |
| --- | --- | --- |
| Assignment 1 notebook | `01_reinforcement_learning/notebooks/policy_gradient_comparison.ipynb` | Byte-identical copy, all outputs retained |
| Assignment 1 `Plots/*.png` | `01_reinforcement_learning/results/plots/` | Byte-identical copies, original names |
| Assignment 1 `videos/*.mp4` | `01_reinforcement_learning/results/videos/` | Byte-identical copies, original names |
| Notebook inline PNGs | `01_reinforcement_learning/results/plots/notebook_embedded/` | Decoded original images, source cell/output in filename |
| Assignment 1 report | `docs/original_rl_report.pdf` | Byte-identical copy |
| Assignment 2 notebook | `02_transformer_inference/notebooks/parallel_generation.ipynb` | Byte-identical copy, all outputs retained |
| Existing Assignment 2 task-3 PDF | `docs/original_inference_task3.pdf` | Byte-identical archival copy; no new task implementation |
| RL definitions | `01_reinforcement_learning/src/` | Cell source retained; package imports added |
| Inference definitions | `02_transformer_inference/src/` | Function source retained; explicit lazy setup wrapper added |
| Displayed evaluation/timing outputs | Project results CSVs | Labeled transcription, no rerun |
| Hyperparameter dataclass defaults | RL `configs/original_hyperparameters.json` | Literal snapshot; not an automatic configuration loader |
| Submission ZIPs and `.venv` | Outside portfolio | Inspected archive inventories; redundant archives and local environment not copied |

## Extraction map (zero-based cells)

- RL `utils.py`: import cell 2 plus cells 5, 7, 9, 13.
- RL `networks.py`: cells 11, 15.
- RL `vpg.py`: cells 17, 19, 21, 23, 35.
- RL `ppo.py`: cells 51, 53, 55, 57, 67.
- RL `trpo.py`: cells 82, 84, 86, 88, 91.
- Inference `generation.py`: cells 4 and 11, plus explicit setup mirroring cell 2.
- Inference `benchmarking.py`: cell 14.

Original experiment invocation, diagnostics, plotting and correctness checks remain in the complete notebooks. No notebook path or import needed changing because its self-contained relative-path behavior was preserved. Nothing in the original source folders was removed. The portfolio files now live directly at the Git repository root; original assignment folders, local archives and virtual environments remain outside the tracked project. Moving the portfolio to the root preserves the existing repository, remote, branch and commit history.

The PDFs are archived, not used to invent additional results or inferred implementation details. All numerical tables in READMEs come from notebook outputs. Refer to `verification.json` for the checks performed during organization and explicit verification limits.
