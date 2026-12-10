# Original implementation and reproducibility issues

These findings describe the preserved source. No algorithm fixes, result edits or new experiments were applied. Cell indices are zero-based.

## Reinforcement learning

1. **VPG/PPO truncation boundaries:** VPG stores `truncated` but its return/GAE functions do not consume it (cells 13, 17, 19); PPO does not store it (51, 53). Both collectors reset after truncation. Recursions can therefore use rewards/values from a reset episode as if it continued the previous one. If the rollout ends at truncation, the stored final observation is also the reset observation. Correct treatment requires the real transition-final observation and separate bootstrap and recursion masks. The original prose asserting correct truncation handling is retained as historical text, not endorsed.
2. **TRPO truncation:** Cell 82 stores `terminated or truncated` in `terminated`, and cell 84 zeroes the bootstrap for both. This stops cross-episode leakage but loses time-limit bootstrapping.
3. **Rollout continuity:** VPG/PPO reset and reseed at each rollout, abandoning unfinished episodes and excluding their partial returns from the logs. TRPO preserves episode state across rollouts. VPG/PPO histories are per-rollout averages; TRPO history is per completed episode. A 10-row smoothing window therefore has different meanings.
4. **Critic updates:** VPG uses 10 full-batch steps, PPO repeated minibatches, TRPO just one full-batch step; TRPO ignores `value_epochs`. Shared configuration does not imply equal optimization budgets.
5. **Policy-density numerics:** sampled actions use a forward tanh density correction while update log probabilities reconstruct clipped inverse-tanh values. Near saturation the reconstructed action/log density can differ numerically. Entropy logs use the latent Gaussian entropy rather than the transformed action-distribution entropy.
6. **PPO diagnostics:** KL stopping uses the accumulated minibatch-average diagnostic across epochs, with hardcoded target 0.01, rather than a freshly evaluated full-batch KL. Entropy is diagnostic only, not an entropy bonus.
7. **Evaluation comparability:** post-training and saved-checkpoint passes use different reset seeds. `final_evaluation_return` is the last episode return, not an aggregate. Only two training seeds and five evaluation episodes are supplied; no robust uncertainty estimate establishes algorithm superiority.
8. **Artifacts and runtime:** checkpoints and training-history CSVs referenced by notebook cells are missing from all supplied archives. Standalone plots and embedded plots are retained separately. Historical execution counts are nonsequential and some are absent despite saved outputs; exact original execution state cannot be reconstructed from counts. No dependency lock, CUDA configuration or source revision is supplied.
9. **Video presentation:** VPG Walker2d output is written in cell 46 and overwritten in 48. TRPO collects seven episodes before taking 210 frames, potentially crossing episode boundaries. TRPO prose says episode-axis plots while code uses environment steps. Videos use a fixed 30 FPS; displayed duration is not necessarily simulated physical time.

## Transformer inference

1. Cache-on uses a warm-up and two timed runs; cache-off has no warm-up and one timed run. Sequential timing uses two runs with warm-up; batch timing is reused. No variance or per-token throughput is available.
2. CPU and float32 are implicit defaults. Supporting GPU would require explicit input, mask, position, finished-flag and helper-tensor device handling. No such change was made.
3. Finished rows keep receiving padding while appended mask entries are ones. Their later outputs are ignored, but they continue consuming computation. This is not dynamic batch compaction.
4. `if temperature` interprets zero as greedy; negative temperature is not rejected. Empty prompt batches and other invalid inputs have no explicit validation. These are potential follow-up improvements, not changes to this submission.
5. Correctness compares decoded strings; cached/uncached equality is demonstrated only for 20 new tokens. The differing-character diagnostic uses `zip`, so alone it would miss a pure trailing-length difference, though the separate full-string equality check is present.
6. The fixed 128-token cap truncates some answers. Generated factual errors do not by themselves demonstrate an implementation failure.
7. The exact model/tokenizer revision, package versions, CPU and thread configuration are missing. Saved warnings contain historical machine paths; outputs are preserved unchanged. The optional `ipywidgets` warning does not establish a decoding failure.

Any future correction should have a separate notebook/module version and result directory, with a changelog and newly measured results. Historical results must stay labeled as original.
