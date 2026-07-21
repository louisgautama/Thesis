import datasets
import gymnasium as gym
import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

from imitation.algorithms import sqil
from imitation.data import huggingface_utils

import miniworld
from imitation.data import rollout
from imitation.data.wrappers import RolloutInfoWrapper
from imitation.policies.serialize import load_policy
from imitation.util.util import make_vec_env

SEED = 42

env = make_vec_env(
    "MiniWorld-Maze-v0",
    rng=np.random.default_rng(SEED),
    n_envs=1,
    post_wrappers=[lambda env, _: RolloutInfoWrapper(env)],  # to compute rollouts
)
expert = load_policy("ppo",
    venv=env,
    path="models\ppo\cnn_old_func_20241110-111946\iter_3100000_steps.zip"
)

rollouts = rollout.rollout(
    expert,
    env,
    rollout.make_sample_until(min_timesteps=None, min_episodes=2),
    rng=np.random.default_rng(SEED),
)

sqil_trainer = sqil.SQIL(
    venv=env,
    demonstrations=rollouts,
    policy="CnnPolicy",
)
# Hint: set to 1_000_000 to match the expert performance.
sqil_trainer.train(total_timesteps=1_000)
reward, _ = evaluate_policy(sqil_trainer.policy, sqil_trainer.venv, 10)
print("Reward:", reward)