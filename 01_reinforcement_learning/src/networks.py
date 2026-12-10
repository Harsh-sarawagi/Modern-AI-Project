"""Extracted unchanged from original notebook cells 11, 15 (zero-based).
See docs/known_issues.md before interpreting results.
"""
import torch
import torch.nn as nn
from torch.distributions import Normal

class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_dim),
        )

    def forward(self, inputs):
        return self.network(inputs)


class GaussianPolicy(nn.Module):
    def __init__(self, observation_dim, action_low, action_high, hidden_size):
        super().__init__()
        self.mean_network = MLP(observation_dim, len(action_low), hidden_size)
        self.log_std = nn.Parameter(torch.zeros(len(action_low)))
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32))

    def distribution(self, observations):
        mean = self.mean_network(observations)
        standard_deviation = self.log_std.clamp(-5.0, 2.0).exp()
        return Normal(mean, standard_deviation)

    def _rescale_action(self, squashed_action):
        return self.action_low + 0.5 * (squashed_action + 1.0) * (self.action_high - self.action_low)

    def sample_action(self, observations):
        distribution = self.distribution(observations)
        pre_tanh_action = distribution.rsample()
        squashed_action = torch.tanh(pre_tanh_action)
        action = self._rescale_action(squashed_action)
        log_probability = distribution.log_prob(pre_tanh_action).sum(-1)
        log_probability -= torch.log(1.0 - squashed_action.pow(2) + 1e-6).sum(-1)
        log_probability -= torch.log(0.5 * (self.action_high - self.action_low)).sum()
        return action, log_probability

    def log_probability(self, observations, actions):
        scale = 0.5 * (self.action_high - self.action_low)
        squashed_action = ((actions - self.action_low) / scale - 1.0).clamp(-0.999999, 0.999999)
        pre_tanh_action = torch.atanh(squashed_action)
        distribution = self.distribution(observations)
        log_probability = distribution.log_prob(pre_tanh_action).sum(-1)
        log_probability -= torch.log(1.0 - squashed_action.pow(2) + 1e-6).sum(-1)
        return log_probability - torch.log(scale).sum()

    def entropy(self, observations):
        return self.distribution(observations).entropy().sum(-1)

    def mean_action(self, observations):
        return self._rescale_action(torch.tanh(self.mean_network(observations)))

class ValueNetwork(nn.Module):
    def __init__(self, observation_dim, hidden_size):
        super().__init__()
        self.network = MLP(observation_dim, 1, hidden_size)

    def forward(self, observations):
        return self.network(observations).squeeze(-1)
