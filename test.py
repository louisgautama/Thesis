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


import matplotlib.pyplot as plt


# Parallel environments
vec_env = make_vec_env("MiniWorld-Maze-v0", n_envs=1)   
obs = vec_env.reset()
tot_score = 0
success = 0
dones=False
# Define the number of episodes
num_episodes = 100
def move(acts):
    obs, rews, dones, infos = vec_env.step(acts)
    return obs, rews, dones, infos
def movement(acts):
    turn = 0
    while turn <=5:
        vec_env.render("human")
        obs, rews, dones, infos = vec_env.step(acts)
        time.sleep(0.01)
        turn +=1
    return obs, rews, dones, infos

def movement_front():
    turn = 0
    while turn <=8:
        vec_env.render("human")
        obs, rews, dones, infos = vec_env.step([2])
        time.sleep(0.03)
        turn +=1
    return obs, rews, dones, infos

def movement_front22():
    turn = 0
    while turn <=20:
        vec_env.render("human")
        obs, rews, dones, infos = vec_env.step([2])
        time.sleep(0.01)
        turn +=1
    return obs, rews, dones, infos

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
            vec_env.render("human")

            if keyboard.is_pressed('left'):
                acts = [0]
                not_pressed = False
            elif keyboard.is_pressed('right'):
                acts = [1]
                not_pressed = False
            elif keyboard.is_pressed('up'):
                acts = [2]
                not_pressed = False
            elif keyboard.is_pressed('down'):
                acts = [3]
                not_pressed = False

            time.sleep(0.03)

        # 🔥 THIS IS WHAT YOU'RE MISSING
        obs, rews, dones, infos = vec_env.step(acts)

        vec_env.render("human")
        print(obs['agent_position'])
        print(obs['proximity'])
    #     front = obs[0][-3]
    #     right = obs[0][-2]
    #     left = obs[0][-1]
    #     if front < 0.3:
    #         acts = [2]
    #         move(acts)
    #     elif left > 3:
    #         if front > 1.65:
    #             movement_front()
    #         movement([0])
    #         movement_front22()
    #     elif front > 1.65 and left <= 1.65:
    #         acts = [2]
    #     elif front > 1.65 and right <= 1.65:
    #         acts = [2]
    #     elif front < 1.65 and left <= 1.65:
    #         movement([1])
    #     elif front < 1.65 and right <= 1.65:
    #         movement([0])
    #     elif left >= 1.65 and right >= 1.65:
    #         movement_front()
    #         movement([0])
        # obs, rews, dones, infos = vec_env.step(acts)
        # plt.imshow(obs['image_top'][0])
        # plt.axis('off')  # Hide axes
        # plt.show()
        print(obs['agent_position'])
        print(obs['proximity'])
    tot_score+=score

    print(f"Episode {episode + 1} Score: {score}")
print(tot_score/100)
print(success)
vec_env.close()     

