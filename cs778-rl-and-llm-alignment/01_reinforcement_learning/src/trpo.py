"""Extracted unchanged from original notebook cells 82, 84, 86, 88, 91 (zero-based).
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
class TRPORollout:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    next_observation: np.ndarray
    old_log_probabilities: np.ndarray
    episode_returns: list
    episode_lengths: list
    episode_steps: list


def collect_trpo_rollout(environment, policy, steps, observation, episode_return, episode_length):
    observations, actions, rewards = [], [], []
    terminated_flags = []
    old_log_probabilities = []
    episode_returns, episode_lengths, episode_steps = [], [], []

    for step_index in range(steps):
        observation_tensor = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            action_tensor, log_probability_tensor = policy.sample_action(observation_tensor)
        action = action_tensor.squeeze(0).cpu().numpy()
        next_observation, reward, terminated, truncated, _ = environment.step(action)
        observations.append(observation.copy())
        actions.append(action.copy())
        rewards.append(float(reward))
        old_log_probabilities.append(float(log_probability_tensor.item()))
        done = bool(terminated or truncated)
        terminated_flags.append(done)
        episode_return += float(reward)
        episode_length += 1
        observation = next_observation

        if done:
            episode_returns.append(episode_return)
            episode_lengths.append(episode_length)
            episode_steps.append(step_index + 1)
            observation, _ = environment.reset()
            episode_return, episode_length = 0.0, 0

    return TRPORollout(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        terminated=np.asarray(terminated_flags, dtype=bool),
        next_observation=np.asarray(observation, dtype=np.float32),
        old_log_probabilities=np.asarray(old_log_probabilities, dtype=np.float32),
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
        episode_steps=episode_steps,
    ), observation, episode_return, episode_length

def calculate_trpo_returns(rewards, terminated, last_value, gamma):
    returns = np.zeros_like(rewards, dtype=np.float32)
    running_return = float(last_value)
    for index in reversed(range(len(rewards))):
        running_return = rewards[index] + gamma * running_return * (1.0 - float(terminated[index]))
        returns[index] = running_return
    return returns


def calculate_trpo_gae(rewards, values, terminated, last_value, gamma, gae_lambda):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    next_advantage = 0.0
    for index in reversed(range(len(rewards))):
        next_value = last_value if index == len(rewards) - 1 else values[index + 1]
        nonterminal = 1.0 - float(terminated[index])
        temporal_difference = rewards[index] + gamma * next_value * nonterminal - values[index]
        next_advantage = temporal_difference + gamma * gae_lambda * nonterminal * next_advantage
        advantages[index] = next_advantage
    return advantages


def flatten_tensors(tensors):
    return torch.cat([tensor.reshape(-1) for tensor in tensors])


def flatten_parameters(module):
    return flatten_tensors([parameter.detach() for parameter in module.parameters()])


def set_flat_parameters(module, flat_parameters):
    offset = 0
    with torch.no_grad():
        for parameter in module.parameters():
            parameter_size = parameter.numel()
            parameter.copy_(flat_parameters[offset:offset + parameter_size].view_as(parameter))
            offset += parameter_size


def compute_mean_kl(old_policy, policy, observations):
    old_distribution = old_policy.distribution(observations)
    new_distribution = policy.distribution(observations)
    return torch.distributions.kl_divergence(old_distribution, new_distribution).sum(-1).mean()


def fisher_vector_product(old_policy, policy, observations, vector):
    mean_kl = compute_mean_kl(old_policy, policy, observations)
    kl_gradient = torch.autograd.grad(mean_kl, tuple(policy.parameters()), create_graph=True)
    kl_gradient_vector = flatten_tensors(kl_gradient)
    kl_gradient_vector_product = (kl_gradient_vector * vector).sum()
    second_gradient = torch.autograd.grad(kl_gradient_vector_product, tuple(policy.parameters()))
    return flatten_tensors(second_gradient).detach() + CONFIG.trpo_cg_damping * vector


def conjugate_gradient(matrix_vector_product, vector, iterations):
    solution = torch.zeros_like(vector)
    residual = vector.clone()
    direction = residual.clone()
    residual_norm = torch.dot(residual, residual)
    for _ in range(iterations):
        matrix_direction = matrix_vector_product(direction)
        denominator = torch.dot(direction, matrix_direction).clamp_min(1e-8)
        step_size = residual_norm / denominator
        solution = solution + step_size * direction
        residual = residual - step_size * matrix_direction
        new_residual_norm = torch.dot(residual, residual)
        if float(new_residual_norm.sqrt()) < 1e-10:
            break
        direction = residual + (new_residual_norm / residual_norm) * direction
        residual_norm = new_residual_norm
    return solution


def line_search(policy, old_policy, observations, actions, old_log_probabilities, advantages,
                old_surrogate, full_step):
    original_parameters = flatten_parameters(policy)
    step_norm = float(full_step.norm().item())
    for backtrack_index in range(CONFIG.trpo_backtrack_steps):
        step_fraction = CONFIG.trpo_backtrack_coeff ** backtrack_index
        candidate_parameters = original_parameters + step_fraction * full_step
        set_flat_parameters(policy, candidate_parameters)
        new_log_probabilities = policy.log_probability(observations, actions)
        ratio = torch.exp(new_log_probabilities - old_log_probabilities.detach())
        new_surrogate = (ratio * advantages.detach()).mean()
        mean_kl = compute_mean_kl(old_policy, policy, observations)
        if float(new_surrogate) > float(old_surrogate) and float(mean_kl) <= CONFIG.trpo_max_kl:
            return {
                "accepted": True,
                "mean_kl": float(mean_kl.item()),
                "new_surrogate": float(new_surrogate.item()),
                "parameter_change": float((candidate_parameters - original_parameters).norm().item()),
                "step_norm": step_norm,
            }
    set_flat_parameters(policy, original_parameters)
    return {
        "accepted": False,
        "mean_kl": 0.0,
        "new_surrogate": float(old_surrogate.item()),
        "parameter_change": 0.0,
        "step_norm": step_norm,
    }


def update_trpo_policy(policy, old_log_probabilities, observations, actions, advantages):
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    old_policy = copy.deepcopy(policy).eval()
    for parameter in old_policy.parameters():
        parameter.requires_grad_(False)

    old_log_probabilities = old_log_probabilities.detach()
    new_log_probabilities = policy.log_probability(observations, actions)
    old_surrogate = (torch.exp(new_log_probabilities - old_log_probabilities) * advantages.detach()).mean()
    policy_gradients = torch.autograd.grad(old_surrogate, tuple(policy.parameters()))
    flat_policy_gradient = flatten_tensors(policy_gradients).detach()
    policy_gradient_norm = float(flat_policy_gradient.norm().item())

    fisher_product = lambda vector: fisher_vector_product(old_policy, policy, observations, vector)
    search_direction = conjugate_gradient(fisher_product, flat_policy_gradient, CONFIG.trpo_cg_iterations)
    fisher_direction = fisher_product(search_direction)
    quadratic_form = 0.5 * torch.dot(search_direction, fisher_direction)
    if float(quadratic_form) > 0.0 and torch.isfinite(quadratic_form):
        full_step = search_direction * torch.sqrt(CONFIG.trpo_max_kl / (quadratic_form + 1e-8))
    else:
        full_step = torch.zeros_like(search_direction)

    diagnostics = line_search(
        policy, old_policy, observations, actions, old_log_probabilities,
        advantages, old_surrogate.detach(), full_step,
    )
    diagnostics.update({
        "old_surrogate": float(old_surrogate.item()),
        "policy_gradient_norm": policy_gradient_norm,
        "quadratic_form": float(quadratic_form.item()),
    })
    return diagnostics


def trpo_checkpoint_path(environment_name, seed):
    return CHECKPOINT_DIR / f"TRPO_{environment_name}_seed{seed}.pt"


def evaluate_trpo_policy(environment_name, policy, episodes, seed, capture_video=False):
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


def train_trpo(environment_name, seed, total_steps=1_000_000, return_diagnostics=False):
    set_random_seed(seed)
    if DEVICE.type == "cuda":
        print(f"TRPO using GPU: {torch.cuda.get_device_name(DEVICE)}")
    else:
        print("TRPO using CPU: CUDA is unavailable")
    observation_dim, _, action_low, action_high = environment_dimensions(environment_name)
    policy = GaussianPolicy(observation_dim, action_low, action_high, CONFIG.hidden_size).to(DEVICE)
    value_network = ValueNetwork(observation_dim, CONFIG.hidden_size).to(DEVICE)
    value_optimizer = torch.optim.Adam(value_network.parameters(), lr=CONFIG.value_learning_rate)
    environment = make_environment(environment_name)
    observation, _ = environment.reset(seed=seed)
    episode_return, episode_length = 0.0, 0
    history = []
    update_diagnostics = []
    steps_completed = 0
    episode_number = 0
    checkpoint_path = trpo_checkpoint_path(environment_name, seed)
    history_columns = ["episode", "environment_steps", "episodic_return", "episode_length"]

    while steps_completed < total_steps:
        rollout_steps = min(CONFIG.rollout_steps, total_steps - steps_completed)
        rollout, observation, episode_return, episode_length = collect_trpo_rollout(
            environment, policy, rollout_steps, observation, episode_return, episode_length,
        )
        observations = torch.as_tensor(rollout.observations, dtype=torch.float32, device=DEVICE)
        actions = torch.as_tensor(rollout.actions, dtype=torch.float32, device=DEVICE)
        old_log_probabilities = torch.as_tensor(rollout.old_log_probabilities, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            values = value_network(observations).cpu().numpy()
            last_value = value_network(torch.as_tensor(rollout.next_observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)).item()
        returns = calculate_trpo_returns(rollout.rewards, rollout.terminated, last_value, CONFIG.gamma)
        advantages = calculate_trpo_gae(rollout.rewards, values, rollout.terminated, last_value, CONFIG.gamma, CONFIG.gae_lambda)
        returns_tensor = torch.as_tensor(returns, dtype=torch.float32, device=DEVICE)
        advantages_tensor = torch.as_tensor(advantages, dtype=torch.float32, device=DEVICE)

        policy_diagnostics = update_trpo_policy(
            policy, old_log_probabilities, observations, actions, advantages_tensor,
        )
        value_loss = 0.5 * (value_network(observations) - returns_tensor).pow(2).mean()
        value_optimizer.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(value_network.parameters(), CONFIG.max_grad_norm)
        value_optimizer.step()

        steps_before_rollout = steps_completed
        steps_completed += rollout_steps
        update_diagnostics.append({**policy_diagnostics, "value_loss": float(value_loss.item()), "environment_steps": steps_completed})
        for completed_return, completed_length, completed_step in zip(
            rollout.episode_returns, rollout.episode_lengths, rollout.episode_steps
        ):
            episode_number += 1
            history.append({
                "episode": episode_number,
                "environment_steps": steps_before_rollout + completed_step,
                "episodic_return": float(completed_return),
                "episode_length": int(completed_length),
            })

        torch.save({
            "environment": environment_name,
            "seed": seed,
            "steps": steps_completed,
            "policy": policy.state_dict(),
            "value_network": value_network.state_dict(),
            "value_optimizer": value_optimizer.state_dict(),
            "history": history,
            "update_diagnostics": update_diagnostics,
        }, checkpoint_path)

    environment.close()
    history_frame = pd.DataFrame(history, columns=history_columns)
    history_path = RESULTS_DIR / f"TRPO_{environment_name}_seed{seed}_training.csv"
    history_frame.to_csv(history_path, index=False)
    if return_diagnostics:
        return policy, value_network, history_frame, checkpoint_path, update_diagnostics
    return policy, value_network, history_frame, checkpoint_path

def load_trpo_policy(environment_name, seed):
    observation_dim, _, action_low, action_high = environment_dimensions(environment_name)
    policy = GaussianPolicy(observation_dim, action_low, action_high, CONFIG.hidden_size).to(DEVICE)
    checkpoint = torch.load(trpo_checkpoint_path(environment_name, seed), map_location=DEVICE, weights_only=False)
    policy.load_state_dict(checkpoint["policy"])
    policy.eval()
    return policy, checkpoint


def save_trpo_evaluation(environment_name, seed):
    policy, checkpoint = load_trpo_policy(environment_name, seed)
    evaluation = evaluate_trpo_policy(environment_name, policy, CONFIG.evaluation_episodes, 20_000 + seed)
    result = {"algorithm": "TRPO", "environment": environment_name, "seed": seed,
              "training_steps": checkpoint["steps"], "final_evaluation_return": evaluation["final_return"],
              "mean_evaluation_return": evaluation["mean_return"], "episode_length": evaluation["episode_length"]}
    result_path = RESULTS_DIR / f"TRPO_{environment_name}_seed{seed}_evaluation.csv"
    pd.DataFrame([result]).to_csv(result_path, index=False)
    return result
