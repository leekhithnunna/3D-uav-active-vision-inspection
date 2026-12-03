"""
Algorithm zoo (journal). One place that says which RL algorithms are compared at which decision level,
with which hyper-parameters, and how each is built / loaded / executed.

  discrete  (Agent A navigation, Agent C options, flat agent)
      dqn     DQN (Mnih 2015)                       ddqn   Double + Dueling DQN (end-sem E1)
      qrdqn   QR-DQN, distributional (Dabney 2018)  ppo    PPO (Schulman 2017)
      a2c     A2C (Mnih 2016)                       rppo   Recurrent PPO with LSTM memory (POMDP)
      trpo    TRPO (Schulman 2015)
      + dqfd  (A only)  Double DQN + demonstrations + large-margin loss (end-sem E2), demonstrator = NBV planner
      + bcppo (C, flat) behaviour cloning of the rule supervisor, then PPO (end-sem E3)
  continuous (Agent B view refinement)
      ppo, sac (Haarnoja 2018), td3 (Fujimoto 2018), ddpg (Lillicrap 2016), tqc (Kuznetsov 2020), trpo
"""
import numpy as np

from . import _paths  # noqa: F401

ALGOS = {
    "A": ["dqn", "ddqn", "qrdqn", "ppo", "a2c", "rppo", "trpo", "dqfd"],
    "B": ["ppo", "sac", "td3", "ddpg", "tqc", "trpo"],
    "C": ["a2c", "ppo", "dqn", "qrdqn", "bcppo"],
    "flat": ["ppo", "dqn", "bcppo"],
}
# smaller sets for the 1-day free-Colab preset (every family still represented)
CORE = {
    "A": ["dqn", "ddqn", "qrdqn", "ppo", "dqfd"],          # rppo (LSTM) is in "all": ~3x slower per run
    "B": ["ppo", "sac", "td3", "ddpg"],                    # tqc is in "all": ~3x slower per run
    "C": ["a2c", "ppo", "dqn", "bcppo"],
    "flat": ["ppo", "bcppo"],
}
OFF_POLICY = {"dqn", "ddqn", "qrdqn", "dqfd", "sac", "td3", "ddpg", "tqc"}

# training budgets (env steps; for C = supervisor decisions)
PRESETS = {
    "quick": {"A": 3_000, "B_on": 4_000, "B_off": 2_000, "C": 600, "flat": 3_000, "seeds": [0]},
    "day":   {"A": 150_000, "B_on": 500_000, "B_off": 60_000, "C": 30_000, "flat": 150_000, "seeds": [0, 1, 2]},
    "paper": {"A": 300_000, "B_on": 1_000_000, "B_off": 150_000, "C": 100_000, "flat": 300_000, "seeds": [0, 1, 2, 3, 4]},
}


def budget(preset, agent, algo):
    P = PRESETS[preset]
    if agent == "B":
        return P["B_off"] if algo in OFF_POLICY else P["B_on"]
    return P[agent]


def n_envs_for(algo, agent):
    if algo in OFF_POLICY:
        return 1
    return 8 if agent == "B" else 4


def make_model(algo, agent, env, seed, tb=None, gamma=None):
    """Build an untrained model. `env` is a (Vec)Env already created with n_envs_for(algo, agent) copies."""
    import stable_baselines3 as sb3
    import sb3_contrib as sbc
    from stable_baselines3.common.noise import NormalActionNoise
    from endsem.ddqn import DoubleDuelingDQN

    big = agent in ("A", "flat")
    net = [256, 256] if big else ([128, 128] if agent == "B" else [64, 64])
    g = gamma or (0.995 if agent in ("A", "flat") else 0.99)
    common = dict(seed=seed, device="cpu", verbose=0, tensorboard_log=tb)
    dqn_kw = dict(learning_rate=5e-4 if big else 7e-4, buffer_size=100_000, learning_starts=5_000 if big else 1_000,
                  batch_size=128, gamma=g, train_freq=4, gradient_steps=1, target_update_interval=1_000,
                  exploration_fraction=0.1, exploration_final_eps=0.05)
    on_kw = dict(learning_rate=3e-4, n_steps=512 if big else 256, batch_size=256, n_epochs=10, gamma=g,
                 gae_lambda=0.95, ent_coef=0.01 if agent != "B" else 0.0)
    off_cont = dict(learning_rate=3e-4, buffer_size=200_000, learning_starts=2_000, batch_size=256, gamma=g,
                    train_freq=1, gradient_steps=1)
    if algo == "dqn":
        return sb3.DQN("MlpPolicy", env, policy_kwargs=dict(net_arch=net), **dqn_kw, **common)
    if algo in ("ddqn", "dqfd"):
        return DoubleDuelingDQN("MlpPolicy" if algo == "ddqn" else "PlainMlpPolicy", env, double=True,
                                policy_kwargs=dict(net_arch=net), **dqn_kw, **common)
    if algo == "qrdqn":
        return sbc.QRDQN("MlpPolicy", env, policy_kwargs=dict(net_arch=net, n_quantiles=25), **dqn_kw, **common)
    if algo in ("ppo", "bcppo"):
        return sb3.PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=net), **on_kw, **common)
    if algo == "a2c":
        return sb3.A2C("MlpPolicy", env, learning_rate=7e-4, n_steps=8, gamma=g, ent_coef=0.01 if agent != "B" else 0.0,
                       policy_kwargs=dict(net_arch=net), **common)
    if algo == "rppo":
        return sbc.RecurrentPPO("MlpLstmPolicy", env, learning_rate=3e-4, n_steps=256, batch_size=256, n_epochs=10,
                                gamma=g, ent_coef=0.01 if agent != "B" else 0.0,
                                policy_kwargs=dict(net_arch=net, lstm_hidden_size=128), **common)
    if algo == "trpo":
        return sbc.TRPO("MlpPolicy", env, learning_rate=1e-3, n_steps=512 if big else 256, batch_size=128, gamma=g,
                        policy_kwargs=dict(net_arch=net), **common)
    n_act = env.action_space.shape[0] if hasattr(env.action_space, "shape") and env.action_space.shape else 1
    noise = NormalActionNoise(np.zeros(n_act), 0.1 * np.ones(n_act))
    if algo == "sac":
        return sb3.SAC("MlpPolicy", env, ent_coef="auto", policy_kwargs=dict(net_arch=net), **off_cont, **common)
    if algo == "tqc":
        return sbc.TQC("MlpPolicy", env, policy_kwargs=dict(net_arch=net, n_critics=2, n_quantiles=25),
                       top_quantiles_to_drop_per_net=2, **off_cont, **common)
    if algo == "td3":
        return sb3.TD3("MlpPolicy", env, action_noise=noise, policy_kwargs=dict(net_arch=net), **off_cont, **common)
    if algo == "ddpg":
        return sb3.DDPG("MlpPolicy", env, action_noise=noise, policy_kwargs=dict(net_arch=net), **off_cont, **common)
    raise ValueError(f"unknown algorithm {algo}")


CLASSES = {}


def load(path, algo):
    import stable_baselines3 as sb3
    import sb3_contrib as sbc
    from endsem.ddqn import DoubleDuelingDQN
    cls = {"dqn": sb3.DQN, "ddqn": DoubleDuelingDQN, "dqfd": DoubleDuelingDQN, "qrdqn": sbc.QRDQN, "ppo": sb3.PPO,
           "bcppo": sb3.PPO, "a2c": sb3.A2C, "rppo": sbc.RecurrentPPO, "trpo": sbc.TRPO, "sac": sb3.SAC,
           "tqc": sbc.TQC, "td3": sb3.TD3, "ddpg": sb3.DDPG}[algo]
    co = {"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2,
          "exploration_schedule": lambda _: 0.0}
    return cls.load(str(path), device="cpu", custom_objects=co)


class Policy:
    """obs -> action for any SB3 / sb3-contrib model (keeps the LSTM state of recurrent policies).
    stochastic=True samples (used for the option-level supervisor, see end-sem E3)."""

    def __init__(self, model, stochastic=False):
        self.m, self.stochastic = model, stochastic
        self.dim = model.observation_space.shape[0]
        self.recurrent = model.__class__.__name__ == "RecurrentPPO"
        self.reset()

    def reset(self):
        self.state, self.start = None, np.ones((1,), bool)

    def __call__(self, obs):
        obs = np.asarray(obs, np.float32)[: self.dim]
        if self.recurrent:
            a, self.state = self.m.predict(obs, state=self.state, episode_start=self.start,
                                           deterministic=not self.stochastic)
            self.start = np.zeros((1,), bool)
            return a
        return self.m.predict(obs, deterministic=not self.stochastic)[0]
