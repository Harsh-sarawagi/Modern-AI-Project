"""Extracted unchanged from original notebook cells 51, 53, 55, 57, 67 (zero-based).
See docs/known_issues.md before interpreting results.
"""
import copy
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from .utils import (CONFIG, DEVICE, CHECKPOINT_DIR, RESULTS_DIR,
                    make_environment, environment_dimensions, set_random_seed, collect_rollout)
from .networks import GaussianPolicy, ValueNetwork


@dataclass
class PPORollout:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    values: np.ndarray
    old_log_probabilities: np.ndarray
    terminated: np.ndarray
    next_observation: np.ndarray
    episode_returns: list
    episode_lengths: list


def collect_ppo_rollout(environment, policy, value_network, steps, seed):
    observations, actions, rewards = [], [], []
    values, old_log_probabilities, terminated_flags = [], [], []
    episode_returns, episode_lengths = [], []
    observation, _ = environment.reset(seed=seed)
    episode_return, episode_length = 0.0, 0
    for _ in range(steps):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            action_tensor, log_probability_tensor = policy.sample_action(observation_tensor)
            value_tensor = value_network(observation_tensor)
        action = action_tensor.squeeze(0).cpu().numpy()
        next_observation, reward, terminated, truncated, _ = environment.step(action)
        observations.append(observation.copy())
        actions.append(action.copy())
        rewards.append(float(reward))
        values.append(float(value_tensor.item()))
        old_log_probabilities.append(float(log_probability_tensor.item()))
        terminated_flags.append(bool(terminated))
        episode_return += float(reward)
        episode_length += 1
        observation = next_observation
        if terminated or truncated:
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            observation, _ = environment.reset()
            episode_return, episode_length = 0.0, 0
    return PPORollout(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        values=np.asarray(values, dtype=np.float32),
        old_log_probabilities=np.asarray(old_log_probabilities, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=bool),
        next_observation=np.asarray(observation, dtype=np.float32),
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
    )

def calculate_ppo_returns(rewards, terminated, last_value, gamma):
    returns = np.zeros_like(rewards, dtype=np.float32)
    running_return = float(last_value)
    for index in reversed(range(len(rewards))):
        running_return = rewards[index] + gamma * running_return * (1.0 - float(terminated[index]))
        returns[index] = running_return
    return returns


def calculate_ppo_gae(rewards, values, terminated, last_value, gamma, gae_lambda):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_advantage = 0.0
    for index in reversed(range(len(rewards))):
        next_value = last_value if index == len(rewards) - 1 else values[index + 1]
        nonterminal = 1.0 - float(terminated[index])
        temporal_difference = rewards[index] + gamma * next_value * nonterminal - values[index]
        next_advantage = temporal_difference + gamma * gae_lambda * nonterminal * next_advantage
        advantages[index] = next_advantage
    return advantages

def update_ppo_policy_and_value(policy, value_network, policy_optimizer, value_optimizer,
                                observations, actions, old_log_probabilities, returns, advantages):
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    sample_count = len(observations)
    indices = np.arange(sample_count)
    diagnostics = {"policy_loss": [], "value_loss": [], "approximate_kl": [], "clip_fraction": [], "entropy": []}

    for _ in range(CONFIG.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, sample_count, CONFIG.minibatch_size):
            minibatch = torch.as_tensor(indices[start:start + CONFIG.minibatch_size], dtype=torch.long, device=DEVICE)
            new_log_probabilities = policy.log_probability(observations[minibatch], actions[minibatch])
            probability_ratio = torch.exp(new_log_probabilities - old_log_probabilities[minibatch])
            clipped_ratio = probability_ratio.clamp(1.0 - CONFIG.ppo_clip_ratio, 1.0 + CONFIG.ppo_clip_ratio)
            policy_loss = -torch.minimum(probability_ratio * advantages[minibatch], clipped_ratio * advantages[minibatch]).mean()

            policy_optimizer.zero_grad()
            policy_loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), CONFIG.max_grad_norm)
            policy_optimizer.step()

            value_loss = 0.5 * (value_network(observations[minibatch]) - returns[minibatch]).pow(2).mean()
            value_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(value_network.parameters(), CONFIG.max_grad_norm)
            value_optimizer.step()

            diagnostics["policy_loss"].append(float(policy_loss.item()))
            diagnostics["value_loss"].append(float(value_loss.item()))
            diagnostics["approximate_kl"].append(float((old_log_probabilities[minibatch] - new_log_probabilities).mean().item()))
            diagnostics["clip_fraction"].append(float(((probability_ratio - 1.0).abs() > CONFIG.ppo_clip_ratio).float().mean().item()))
            diagnostics["entropy"].append(float(policy.entropy(observations[minibatch]).mean().item()))
        if diagnostics["approximate_kl"] and np.mean(diagnostics["approximate_kl"]) > 1.5 * 0.01:
            break

    return {name: float(np.mean(values)) for name, values in diagnostics.items()}

def ppo_checkpoint_path(environment_name, seed):
    return CHECKPOINT_DIR / f"ppo_{environment_name}_seed{seed}_1m.pt"


def evaluate_ppo_policy(environment_name, policy, episodes, seed, capture_video=False):
    environment = make_environment(environment_name, "rgb_array" if capture_video else None)
    returns, lengths, frames = [], [], []
    for episode_index in range(episodes):
        observation, _ = environment.reset(seed=seed + episode_index)
        episode_return, episode_length = 0.0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            with torch.no_grad():
                action = policy.mean_action(observation_tensor).squeeze(0).cpu().numpy()
            observation, reward, terminated, truncated, _ = environment.step(action)
            episode_return += float(reward)
            episode_length += 1
            if capture_video:
                frames.append(environment.render())
        returns.append(episode_return)
        lengths.append(episode_length)
    environment.close()
    return {"mean_return": float(np.mean(returns)), "final_return": float(returns[-1]), "episode_length": float(np.mean(lengths)), "returns": returns, "lengths": lengths, "frames": frames}


def train_ppo(environment_name, seed, total_steps=1_000_000):
    set_random_seed(seed)
    if DEVICE.type == "cuda":
        print(f"PPO using GPU: {torch.cuda.get_device_name(DEVICE)}")
    else:
        print("PPO using CPU: CUDA is unavailable")
    observation_dim, _, action_low, action_high = environment_dimensions(environment_name)
    policy = GaussianPolicy(observation_dim, action_low, action_high, CONFIG.hidden_size).to(DEVICE)
    value_network = ValueNetwork(observation_dim, CONFIG.hidden_size).to(DEVICE)
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=CONFIG.learning_rate)
    value_optimizer = torch.optim.Adam(value_network.parameters(), lr=CONFIG.value_learning_rate)
    environment = make_environment(environment_name)
    history, steps_completed, update_index = [], 0, 0
    checkpoint_path = ppo_checkpoint_path(environment_name, seed)

    while steps_completed < total_steps:
        rollout_steps = min(CONFIG.rollout_steps, total_steps - steps_completed)
        rollout = collect_ppo_rollout(environment, policy, value_network, rollout_steps, seed + update_index)
        observations = torch.as_tensor(rollout.observations, dtype=torch.float32, device=DEVICE)
        actions = torch.as_tensor(rollout.actions, dtype=torch.float32, device=DEVICE)
        old_log_probabilities = torch.as_tensor(rollout.old_log_probabilities, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            values = value_network(observations).cpu().numpy()
            last_value = value_network(torch.as_tensor(rollout.next_observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)).item()
        returns = calculate_ppo_returns(rollout.rewards, rollout.terminated, last_value, CONFIG.gamma)
        advantages = calculate_ppo_gae(rollout.rewards, values, rollout.terminated, last_value, CONFIG.gamma, CONFIG.gae_lambda)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=DEVICE)
        advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=DEVICE)
        diagnostics = update_ppo_policy_and_value(policy, value_network, policy_optimizer, value_optimizer,
                                                   observations, actions, old_log_probabilities, returns_tensor, advantages_tensor)
        steps_completed += rollout_steps
        history.append({
            "environment_steps": steps_completed,
            "episodic_return": float(np.mean(rollout.episode_returns)) if rollout.episode_returns else np.nan,
            "episode_length": float(np.mean(rollout.episode_lengths)) if rollout.episode_lengths else np.nan,
            **diagnostics,
        })
        torch.save({"environment": environment_name, "seed": seed, "steps": steps_completed,
                    "policy": policy.state_dict(), "value_network": value_network.state_dict(),
                    "policy_optimizer": policy_optimizer.state_dict(), "value_optimizer": value_optimizer.state_dict(),
                    "history": history}, checkpoint_path)
        update_index += 1
    environment.close()
    history_path = RESULTS_DIR / f"ppo_{environment_name}_seed{seed}_training.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    return policy, value_network, pd.DataFrame(history), checkpoint_path

def load_ppo_policy(environment_name, seed):
    observation_dim, _, action_low, action_high = environment_dimensions(environment_name)
    policy = GaussianPolicy(observation_dim, action_low, action_high, CONFIG.hidden_size).to(DEVICE)
    checkpoint = torch.load(ppo_checkpoint_path(environment_name, seed), map_location=DEVICE, weights_only=False)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy, checkpoint


def save_ppo_evaluation(environment_name, seed):
    policy, checkpoint = load_ppo_policy(environment_name, seed)
    evaluation = evaluate_ppo_policy(environment_name, policy, CONFIG.evaluation_episodes, 20_000 + seed)
    result = {"algorithm": "PPO", "environment": environment_name, "seed": seed,
              "training_steps": checkpoint["steps"], "final_evaluation_return": evaluation["final_return"],
              "mean_evaluation_return": evaluation["mean_return"], "episode_length": evaluation["episode_length"]}
    result_path = RESULTS_DIR / f"ppo_{environment_name}_seed{seed}_evaluation.csv"
    pd.DataFrame([result]).to_csv(result_path, index=False)
    return result
