"""
E1 - Double + Dueling DQN for Agent A (Stable-Baselines3 2.x only ships vanilla DQN).

Double DQN (van Hasselt et al., 2016)
    vanilla target : y = r + g * max_a' Q_target(s', a')                 (max over a noisy estimate -> over-estimation)
    double target  : y = r + g * Q_target(s', argmax_a' Q_online(s', a'))  (online net CHOOSES, target net EVALUATES)

Dueling network (Wang et al., 2016)
    Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a')
    V learns "how good is this place" once for all 6 actions; A only learns the differences between actions.

DQfD large-margin loss (Hester et al., 2018) - used by E2 (real images)
    J_E(Q) = max_a [ Q(s,a) + l(a_E, a) ] - Q(s, a_E),   l = margin if a != a_E else 0
    Added on a mini-batch of DEMONSTRATION states at every gradient step (weight lambda_margin). Without it,
    Q-learning on demonstrations alone over-estimates the actions the demonstrator never took.

Usage:  model = DoubleDuelingDQN("MlpPolicy", env, double=True, ...)    (same arguments as SB3 DQN)
        model.set_demonstrations(obs, actions, lambda_margin=1.0, margin=0.8)   # optional (DQfD)
        model = DoubleDuelingDQN.load(path)
"""
from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from torch import nn

from stable_baselines3 import DQN
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork


class DuelingQNetwork(QNetwork):
    """Shared trunk -> value head V(s) and advantage head A(s, a)."""

    def __init__(self, observation_space, action_space, features_extractor, features_dim,
                 net_arch=None, activation_fn=nn.ReLU, normalize_images=True):
        super().__init__(observation_space, action_space, features_extractor, features_dim,
                         net_arch, activation_fn, normalize_images)
        net_arch = self.net_arch
        n_act = int(self.action_space.n)
        trunk = create_mlp(self.features_dim, -1, net_arch[:-1], activation_fn) if len(net_arch) > 1 else []
        trunk_out = net_arch[-2] if len(net_arch) > 1 else self.features_dim
        self.trunk = nn.Sequential(*trunk)
        self.value = nn.Sequential(nn.Linear(trunk_out, net_arch[-1]), activation_fn(), nn.Linear(net_arch[-1], 1))
        self.advantage = nn.Sequential(nn.Linear(trunk_out, net_arch[-1]), activation_fn(),
                                       nn.Linear(net_arch[-1], n_act))
        self.q_net = nn.Identity()          # the vanilla head is replaced by the dueling heads

    def forward(self, obs):
        z = self.trunk(self.extract_features(obs, self.features_extractor))
        v, a = self.value(z), self.advantage(z)
        return v + a - a.mean(dim=1, keepdim=True)


class DuelingDQNPolicy(DQNPolicy):
    def make_q_net(self) -> QNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


class DoubleDuelingDQN(DQN):
    """SB3 DQN + Double-DQN target. 'MlpPolicy' = dueling head, 'PlainMlpPolicy' = vanilla head."""

    policy_aliases = {"MlpPolicy": DuelingDQNPolicy, "PlainMlpPolicy": DQNPolicy}

    def __init__(self, policy, env, *args, double: bool = True, **kwargs):
        self.double = double
        self.demo_obs = self.demo_act = None
        self.lambda_margin, self.margin, self.demo_batch = 0.0, 0.8, 64
        super().__init__(policy, env, *args, **kwargs)

    def set_demonstrations(self, obs, actions, lambda_margin=1.0, margin=0.8, demo_batch=64):
        """DQfD: keep demonstration (state, action) pairs for the large-margin supervised loss."""
        self.demo_obs = th.as_tensor(np.asarray(obs, np.float32), device=self.device)
        self.demo_act = th.as_tensor(np.asarray(actions, np.int64).reshape(-1, 1), device=self.device)
        self.lambda_margin, self.margin, self.demo_batch = lambda_margin, margin, demo_batch

    def _margin_loss(self):
        idx = th.randint(0, len(self.demo_obs), (self.demo_batch,), device=self.device)
        q = self.q_net(self.demo_obs[idx])
        a_e = self.demo_act[idx]
        l = th.full_like(q, self.margin).scatter_(1, a_e, 0.0)
        return ((q + l).max(dim=1, keepdim=True)[0] - th.gather(q, 1, a_e)).mean()

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses, q_means, margins = [], [], []
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = data.discounts if getattr(data, "discounts", None) is not None else self.gamma
            with th.no_grad():
                q_next_target = self.q_net_target(data.next_observations)
                if self.double:
                    best = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)   # online net chooses
                    next_q = th.gather(q_next_target, 1, best)                              # target net evaluates
                else:
                    next_q = q_next_target.max(dim=1, keepdim=True)[0]
                target = data.rewards + (1 - data.dones) * discounts * next_q
            current = th.gather(self.q_net(data.observations), 1, data.actions.long())
            loss = F.smooth_l1_loss(current, target)
            if self.demo_obs is not None and self.lambda_margin > 0:
                m_loss = self._margin_loss()
                loss = loss + self.lambda_margin * m_loss
                margins.append(m_loss.item())
            losses.append(loss.item())
            q_means.append(current.mean().item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
        self.logger.record("train/q_mean", np.mean(q_means))   # over-estimation diagnostic
        if margins:
            self.logger.record("train/margin_loss", np.mean(margins))

    def _excluded_save_params(self) -> list[str]:
        return super()._excluded_save_params() + ["demo_obs", "demo_act"]


def q_values(model, obs) -> np.ndarray:
    """Q(s, .) for one observation (used by the live demo and the over-estimation analysis)."""
    with th.no_grad():
        t = model.policy.obs_to_tensor(obs)[0]
        return model.q_net(t)[0].cpu().numpy()


def overestimation(model, env, n_episodes=5, seed0=3000, gamma=None) -> dict[str, Any]:
    """Compare predicted Q(s0, a0) with the actual discounted return from s0 under the greedy policy.
    Positive bias = over-estimation (the problem Double DQN targets)."""
    gamma = gamma or model.gamma
    pred, real = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed0 + i)
        qs = q_values(model, obs)
        rewards, done = [], False
        while not done:
            a = int(model.predict(obs, deterministic=True)[0])
            obs, r, term, trunc, _ = env.step(a)
            rewards.append(r)
            done = term or trunc
        g = sum(r * gamma ** k for k, r in enumerate(rewards))
        pred.append(float(qs.max()))
        real.append(g)
    pred, real = np.array(pred), np.array(real)
    return {"q_pred_mean": float(pred.mean()), "return_mean": float(real.mean()),
            "bias_mean": float((pred - real).mean())}
