import numpy as np

from datetime import datetime
from time import time
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
import miniworld

stamp = datetime.fromtimestamp(time()).strftime("%Y%m%d-%H%M%S")
checkpoint_callback = CheckpointCallback(
            save_freq=1e5,
            save_path=f"./models/LSTM/lstm_dummy_{stamp}/",
            name_prefix="iter",
        )

vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)
model = RecurrentPPO("MultiInputLstmPolicy", vec_env, ent_coef=0.01, device='cuda', verbose=1, tensorboard_log="./logs/LSTM/lstm_dummy/")
model.learn(total_timesteps=1e7, tb_log_name=f"{stamp}", callback=checkpoint_callback)

vec_env = model.get_env()
mean_reward, std_reward = evaluate_policy(model, vec_env, n_eval_episodes=100, warn=False)
print(mean_reward)

model.save("ppo_lstm_multi_random")
# del model # remove to demonstrate saving and loading

model = RecurrentPPO.load("ppo_lstm_multi_random")

obs = vec_env.reset()
# cell and hidden state of the LSTM
lstm_states = None
num_envs = 1
# Episode start signals are used to reset the lstm states
episode_starts = np.ones((num_envs,), dtype=bool)
while True:
    action, lstm_states = model.predict(obs, state=lstm_states, episode_start=episode_starts, deterministic=True)
    obs, rewards, dones, info = vec_env.step(action)
    episode_starts = dones
    vec_env.render("human")