"""Extracted unchanged from original notebook cells 5, 7, 9, 13 (zero-based).
See docs/known_issues.md before interpreting results.
"""
import copy
import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.distributions import Normal
from tqdm.auto import tqdm


ENVIRONMENTS = ("HalfCheetah-v4", "Walker2d-v4")
ALGORITHMS = ("VPG", "PPO", "TRPO")
OUTPUT_DIR = Path("cs778_outputs")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
VIDEO_DIR = OUTPUT_DIR / "videos"
for output_path in (CHECKPOINT_DIR, RESULTS_DIR, VIDEO_DIR):
    output_path.mkdir(parents=True, exist_ok=True)


def make_environment(environment_name, render_mode=None):
    return gym.make(environment_name, render_mode=render_mode)


def environment_dimensions(environment_name):
    environment = make_environment(environment_name)
    observation_dim = int(np.prod(environment.observation_space.shape))
    action_dim = int(np.prod(environment.action_space.shape))
    action_low = environment.action_space.low.copy()
    action_high = environment.action_space.high.copy()
    environment.close()
    return observation_dim, action_dim, action_low, action_high

GLOBAL_SEED = 778
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_random_seed(GLOBAL_SEED)

@dataclass
class Hyperparameters:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    hidden_size: int = 64
    rollout_steps: int = 2048
    total_steps: int = 1_000_000
    learning_rate: float = 3e-4
    value_learning_rate: float = 1e-3
    value_epochs: int = 10
    minibatch_size: int = 64
    ppo_epochs: int = 10
    ppo_clip_ratio: float = 0.2
    trpo_max_kl: float = 0.01
    trpo_cg_iterations: int = 10
    trpo_cg_damping: float = 0.1
    trpo_backtrack_coeff: float = 0.8
    trpo_backtrack_steps: int = 10
    max_grad_norm: float = 0.5
    evaluation_episodes: int = 5


CONFIG = Hyperparameters()

@dataclass
class Rollout:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    next_observation: np.ndarray
    episode_returns: list
    episode_lengths: list


def collect_rollout(environment, policy, steps, seed):
    observations, actions, rewards = [], [], []
    terminated_flags, truncated_flags = [], []
    episode_returns, episode_lengths = [], []
    observation, _ = environment.reset(seed=seed)
    episode_return, episode_length = 0.0, 0

    for _ in range(steps):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            action_tensor, _ = policy.sample_action(observation_tensor)
        action = action_tensor.squeeze(0).cpu().numpy()
        next_observation, reward, terminated, truncated, _ = environment.step(action)
        observations.append(observation.copy())
        actions.append(action.copy())
        rewards.append(float(reward))
        terminated_flags.append(bool(terminated))
        truncated_flags.append(bool(truncated))
        episode_return += float(reward)
        episode_length += 1
        observation = next_observation
        if terminated or truncated:
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            observation, _ = environment.reset()
            episode_return, episode_length = 0.0, 0

    return Rollout(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=bool),
        truncated=np.asarray(truncated_flags, dtype=bool),
        next_observation=np.asarray(observation, dtype=np.float32),
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
    )
