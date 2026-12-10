# Architecture

## Continuous control

```mermaid
flowchart LR
    E[MuJoCo environment] --> R[On-policy rollout]
    R --> V[Critic values]
    V --> G[Discounted returns and GAE]
    G --> U[VPG / PPO / TRPO policy update]
    G --> C[Value regression]
    U --> E
    U --> A[Checkpoints and deterministic evaluation]
```

`utils.py` owns the shared mutable configuration, device, environment helpers, random seeds and VPG rollout collection. `networks.py` contains the MLP, Gaussian actor and value network. Each algorithm module retains its own return/GAE calculations, training loop, evaluation, loading and update definitions. PPO/TRPO keep their specialized rollout data structures. This intentionally retains some duplication to keep extraction close to the original course implementation.

Notebook experiments remain self-contained and do not import the extracted modules. Run modules from their project folder with package imports such as `from src.ppo import train_ppo`; do not execute files such as `python src/ppo.py` directly. Each project's `src` is local to that project, so use separate processes or kernels when switching projects.

## Language model inference

```mermaid
flowchart LR
    P[Four user prompts] --> T[Chat template and left-padded tokenization]
    T --> F[Full prompt forward pass]
    F --> L[Last-position logits]
    L --> S[Greedy or temperature sampling]
    S --> O[EOS tracking and generated tokens]
    S --> N[Newest token plus KV cache]
    N --> L
```

Without caching, the forward input is the entire growing sequence. With caching, the initial pass computes prompt keys/values; later passes consume one token per row plus cached state, while the attention mask covers all cached and current positions. Logical position IDs advance independently of left padding. Batching is across prompts, not across future autoregressive steps.

The only extraction-specific behavior is explicit deferred model initialization. `load_model()` performs the same CPU float32 setup as the notebook. Decoding and timing function definitions are unchanged.

## Artifact boundaries

Original notebooks, plots, videos and PDFs are immutable reference copies. Transcribed CSVs and the JSON configuration snapshot are labeled derivatives of existing content. Missing checkpoints and histories are not reconstructed. New notebook/module runs write to ignored `cs778_outputs/`, relative to the working directory; this preserves the original path behavior and keeps new outputs out of archived results.
