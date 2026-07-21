## CODE FOR TRAINING 
import gymnasium as gym
import miniworld
from datetime import datetime
import keyboard
from stable_baselines3 import PPO, A2C
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import CheckpointCallback
import time


# Parallel environments
vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)   
obs = vec_env.reset()
tot_score = 0
success = 0
dones=False
# Define the number of episodes
num_episodes = 100

# Iterate over the number of episodes
for episode in range(num_episodes):
    # seed=2
    # vec_env.seed(seed=seed)
    obs = vec_env.reset()
    score = 0
    dones = [False]  # dones is now a list since we have multiple environments

    while not any(dones):
        not_pressed = True
        while not_pressed:
            # Continuously render to prevent freezing
            vec_env.render("human")

            if keyboard.is_pressed('left'):
                print("left")
                acts = [0]
                not_pressed = False
            elif keyboard.is_pressed('right'):
                print("right")
                acts = [1]
                not_pressed = False
            elif keyboard.is_pressed('up'):
                print("up")
                acts = [2]
                not_pressed = False

            # Small delay to avoid overloading the CPU
            time.sleep(0.03)
        obs, rews, dones, infos = vec_env.step(acts)
        score+=rews[0]
        print(score)
    tot_score+=score

    print(f"Episode {episode + 1} Score: {score}")
print(tot_score/100)
print(success)
vec_env.close()     
