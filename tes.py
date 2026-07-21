import gymnasium as gym
import miniworld
from datetime import datetime
from time import time
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback


# Parallel environments
vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)

model = DQN.load("final_DQN_5x5noveld_p4125_15A.zip")
obs = vec_env.reset()
tot_score = 0
success = 0
all_timesteps = 0
all_timesteps_complete = 0
tot_area = 0
dones=False
# Define the number of episodes
num_episodes = 100

# Iterate over the number of episodes
for episode in range(num_episodes):
    # seed=2
    vec_env.seed(seed=None)
    obs = vec_env.reset()
    score = 0
    dones = [False]  # dones is now a list since we have multiple environments
    timesteps = 0
    timesteps_complete = 0

    while not any(dones):
        # seed=2
        # vec_env.seed(seed=seed)
        timesteps += 1
        action, _states = model.predict(obs)
        obs, rewards, dones, info = vec_env.step(action)
        vec_env.render("human")
        if dones and info[0]['TimeLimit.truncated'] == False:
            success+=1
            timesteps_complete = timesteps
        # area = -(obs['float_input'][0][-4]) + 25
        # print(obs['image'])
        # plt.imshow(obs['image'][0])
        # plt.axis('off')  # Hide axes
        # plt.show()
        score += rewards[0]  # Accumulate the score for the first environment

    # tot_area += area
    tot_score+=score
    all_timesteps += timesteps
    all_timesteps_complete += timesteps_complete


    # print(f"Episode {episode + 1} Score: {score}")
print("Success Rate: " + str(success))
print("Average timesteps (Complete): " + str(all_timesteps_complete))
print("Average timesteps: " + str(all_timesteps/100))
# print("Average Area: " + str(tot_area/100))
print("Average Reward: " + str(tot_score/100))

vec_env.close()