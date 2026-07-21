## CODE FOR TRAINING 
import gymnasium as gym
import miniworld
from datetime import datetime
from time import time
from stable_baselines3 import PPO, DQN, HerReplayBuffer
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
from sb3_contrib import RecurrentPPO
from sb3_contrib import QRDQN
from sb3_contrib import TRPO

# def exploration_schedule(progress_remaining: float) -> float:
#     """
#     progress_remaining: 1.0 (beginning of training) → 0.0 (end of training)
#     Returns a dynamic exploration rate.
#     """
#     if progress_remaining > 0.7:  # First 30% of training
#         return 0.2  # Low initial exploration
#     elif progress_remaining > 0.3:  # Middle phase
#         return 0.8  # Increase exploration
#     else:
#         return 0.05  # Final phase: low exploration


stamp = datetime.fromtimestamp(time()).strftime("%Y%m%d-%H%M%S")
checkpoint_callback = CheckpointCallback(
            save_freq=1e5,
            save_path=f"./models/DQN/trainedWithControlledData2_{stamp}/",
            name_prefix="iter",
        )


# Parallel environments
# Available strategies (cf paper): future, final, episode
# goal_selection_strategy = "future" # equivalent to GoalSelectionStrategy.FUTURE
env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)
# # policy_kwargs = dict(n_quantiles=80)
# model = DQN("MultiInputPolicy", env, buffer_size=100000, device='cuda', verbose=1, tensorboard_log="./logs/DQN/trainedWithControlledData2/")
# # model.exploration_schedule = exploration_schedule
# model.learn(total_timesteps=10000000, tb_log_name=f"{stamp}", callback=checkpoint_callback)
# model.save("DQN_trainedWithControlledData2")

# model = DQN.load("DQN_trainedWithControlledData2", env, verbose=1, tensorboard_log="./logs/DQN/trained /")
# # model.exploration_schedule = exploration_schedule
# # model.set_env(env)
# model.learn(total_timesteps=10000000, tb_log_name=f"{stamp}", callback=checkpoint_callback)
# model.save("DQN_9")

model = DQN.load("DQN_p4125_90A_invisiblebug_noTransfer", env=env)
obs = env.reset()
tot_score = 0
success = 0
dones=False
# Define the number of episodes
num_episodes = 100

# Iterate over the number of episodes
for episode in range(num_episodes):
    # seed=2
    # env.seed(seed=seed)
    obs = env.reset()
    score = 0
    dones = [False]  # dones is now a list since we have multiple environments

    while not any(dones):
        # seed=2
        # env.seed(seed=seed)
        action, _states = model.predict(obs)
        obs, rewards, dones, info = env.step(action)
        env.render("human")
        if 'episode' in info[0] and info[0]['TimeLimit.truncated'] is False:
            success+=1

        score += rewards[0]  # Accumulate the score for the first environment
    tot_score+=score

    print(f"Episode {episode + 1} Score: {score}")
print(tot_score/100)
print(success)
env.close()

## CODE TO CREATE DATASET BY HAND
# import gymnasium as gym
# import miniworld
# import numpy as np
# from datetime import datetime
# from time import time
# from stable_baselines3 import DQN
# from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.callbacks import CheckpointCallback

# # Timestamp for model checkpoint path
# stamp = datetime.fromtimestamp(time()).strftime("%Y%m%d-%H%M%S")
# checkpoint_callback = CheckpointCallback(
#     save_freq=1e5,
#     save_path=f"./models/DQN/pen3_{stamp}/",
#     name_prefix="iter",
# )

# # Parallel environments
# vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)

# # Load the trained model
# model = DQN.load("DQN_pen2.zip")

# # Initialize variables for recording data
# all_obs = []
# all_actions = []
# all_rewards = []
# all_dones = []
# all_infos = []

# # Define the number of episodes
# num_episodes = 2
# tot_score = 0
# success = 0

# # Iterate over the number of episodes
# for episode in range(num_episodes):
#     obs = vec_env.reset()
#     score = 0
#     dones = [False]  # Track done status for each environment

#     # Run until an environment is done
#     while not any(dones):
#         action, _states = model.predict(obs)
#         new_obs, rewards, dones, infos = vec_env.step(action)

#         # Render environment for visual feedback
#         # vec_env.render("human")

#         # Store episode data
#         all_obs.append(obs["image_top"])
#         all_actions.append(action)
#         all_rewards.append(rewards)
#         all_dones.append(dones)
#         all_infos.append(infos)
#         obs = new_obs
#         if rewards >= 24.5:
#             success += 1
#         score += rewards[0]  # Accumulate score for the first environment

#     tot_score += score

#     print(f"Episode {episode + 1} Score: {score}")

# # Save data to compressed npz file
# np.savez_compressed(
#     "testLazy.npz",
#     obs=np.array(all_obs, dtype=object),
#     acts=np.array(all_actions, dtype=object),
#     rews=np.array(all_rewards, dtype=object),
#     dones=np.array(all_dones, dtype=object),
#     infos=np.array(all_infos, dtype=object),
# )

# print("Average Score:", tot_score / num_episodes)
# print("Number of Successful Episodes:", success)
# vec_env.close()

## CODE TO CREATE DATASET IN CSV FILE
## CODE FOR TRAINING 
# import gymnasium as gym
# import miniworld
# import json
# import csv
# from datetime import datetime
# from time import time
# from stable_baselines3 import PPO, A2C
# from stable_baselines3 import DQN
# from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.callbacks import CheckpointCallback
# from sb3_contrib import RecurrentPPO

# # Parallel environments
# vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)
# model = PPO.load("models\\ppo\\cnn_old_func_20241110-111946\\iter_3100000_steps.zip")
# obs = vec_env.reset()
# tot_score = 0
# success = 0
# dones = False
# num_episodes = 1

# # Prepare data collection for CSV
# data = {
#     "obs": [],
#     "acts": [],
#     "rews": [],
#     "dones": [],
#     "infos": []
# }

# # Iterate over the number of episodes
# for episode in range(num_episodes):
#     obs = vec_env.reset()
#     score = 0
#     dones = [False]
    
#     # Episode-specific data
#     episode_obs = []
#     episode_acts = []
#     episode_rews = []
#     episode_dones = []
#     episode_infos = []

#     while not any(dones):
#         action, _states = model.predict(obs)
#         next_obs, rewards, dones, info = vec_env.step(action)

#         # Collect data for this step
#         episode_obs.append(obs.tolist())  # Convert observations to list format
#         episode_acts.append(action.tolist())
#         episode_rews.append(rewards.tolist())
#         episode_infos.append(str(info[0]))

#         obs = next_obs
#         score += rewards[0]  # Accumulate the score for the first environment
    
#     # Store episode data
#     data["obs"].append(episode_obs)
#     data["acts"].append(episode_acts)
#     data["rews"].append(episode_rews)
#     data["dones"].append(True)
#     data["infos"].append(episode_infos)

#     print(f"Episode {episode + 1} Score: {score}")

# # Save data to CSV
# csv_file = 'expert_data.csv'
# with open(csv_file, mode='w', newline='') as file:
#     writer = csv.DictWriter(file, fieldnames=["obs", "acts", "rews", "dones", "infos"])
#     writer.writeheader()
    
#     for i in range(num_episodes):
#         row = {
#             "obs": json.dumps(data["obs"][i]),       # Convert lists to JSON strings
#             "acts": json.dumps(data["acts"][i]),
#             "rews": json.dumps(data["rews"][i]),
#             "dones": json.dumps(data["dones"][i]),
#             "infos": json.dumps(data["infos"][i])
#         }
#         writer.writerow(row)

# print(f"Data saved to {csv_file}")
# vec_env.close()
