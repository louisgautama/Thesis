import gymnasium as gym
from tqdm import tqdm
import numpy as np
import miniworld
import keyboard
import time

print(f"{gym.__version__}")

import torch as th
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

from stable_baselines3 import PPO, A2C, SAC, TD3, DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env

# Example for continuous actions
# env_id = "LunarLanderContinuous-v2"

# Example for discrete actions
env_id = "MiniWorld-Maze-v0"

env = make_vec_env(env_id, n_envs=1)

"""## Train Expert Model

We create an expert RL agent and let it learn to solve a task by interacting with the evironment.

"""

dqn_expert = DQN("MultiInputPolicy", env_id, verbose=1, buffer_size=100000)
dqn_expert = DQN.load("DQN_MazeS5_30m_walkRew.zip")
# A2C_expert.learn(total_timesteps=3e4)
# A2C_expert.save("A2C_expert")

"""check the performance of the trained agent"""

# mean_reward, std_reward = evaluate_policy(A2C_expert, env, n_eval_episodes=10)

# print(f"Mean reward = {mean_reward} +/- {std_reward}")

"""## Create Student

We also create a student RL agent, which will later be trained with the expert dataset

"""

PPO_student = PPO("MultiInputPolicy", env_id, verbose=1)

# only valid for continuous actions
# sac_student = SAC('MlA2Clicy', env_id, verbose=1, policy_kwargs=dict(net_arch=[64, 64]))

"""
We now let our expert interact with the environment (except we already have expert data) and store resultant expert observations and actions to build an expert dataset.
"""

"""
Create trajectories by manually playing the game
"""

# num_interactions = int(4e4)

# if isinstance(env.action_space, gym.spaces.Box):
#     expert_observations = np.empty((num_interactions,) + env.observation_space.shape)
#     expert_actions = np.empty((num_interactions,) + (env.action_space.shape[0],))

# if isinstance(env.observation_space, gym.spaces.Dict):
#     # Initialize dict-based expert observations
#     expert_observations = {
#         key: np.empty((num_interactions,) + space.shape)
#         for key, space in env.observation_space.spaces.items()
#     }
#     expert_actions = np.empty((num_interactions,) + env.action_space.shape)
# else:
#     expert_observations = np.empty((num_interactions,) + env.observation_space.shape)

#     expert_actions = np.empty((num_interactions,) + env.action_space.shape)

# obs = env.reset()

# for i in tqdm(range(num_interactions)):
#     env.render()
#     not_pressed = True

#     while not_pressed:
#         # Continuously render to prevent freezing
#         # env.render()

#         if keyboard.is_pressed('left'):
#             print("left")
#             action = 0
#             not_pressed = False
#         elif keyboard.is_pressed('right'):
#             print("right")
#             action = 1
#             not_pressed = False
#         elif keyboard.is_pressed('up'):
#             print("up")
#             action = 2
#             not_pressed = False

#         # Small delay to avoid overloading the CPU
#         time.sleep(0.05)
    
#     obs, reward, terminated, truncated, info = env.step(action)

#     if isinstance(env.observation_space, gym.spaces.Dict):
#         for key in expert_observations:
#             expert_observations[key][i] = obs[key]
#     else:
#         expert_observations[i] = obs
#     expert_actions[i] = action

#     done = terminated or truncated
#     if done:
#         obs,_ = env.reset()

# env.close()

# # expert_observations = np.transpose(expert_observations, (0,3,1,2))

# if isinstance(env.observation_space, gym.spaces.Dict):
#     np.savez_compressed("expert_data_dict", **expert_observations, expert_actions=expert_actions)
# else:
#     expert_observations = np.transpose(expert_observations, (0, 3, 1, 2))
#     np.savez_compressed("dumb_data", expert_actions=expert_actions, expert_observations=expert_observations)
# print("SAVED")
# np.savez_compressed(
#     "dumb_data",
#     expert_actions=expert_actions,
#     expert_observations=expert_observations,
# )

"""
# For creating expert data by loading a trained agent to automatically generate trajectories
# """

# num_interactions = int(1.2e5)

# if isinstance(env.action_space, gym.spaces.Box):
#     expert_observations = np.empty((num_interactions,) + env.observation_space.shape)
#     expert_actions = np.empty((num_interactions,) + (env.action_space.shape[0],))

# if isinstance(env.observation_space, gym.spaces.Dict):
#     # Initialize dict-based expert observations
#     expert_observations = {
#         key: np.empty((num_interactions,) + space.shape)
#         for key, space in env.observation_space.spaces.items()
#     }
#     expert_actions = np.empty((num_interactions,) + env.action_space.shape)
# else:
#     expert_observations = np.empty((num_interactions,) + env.observation_space.shape)

#     expert_actions = np.empty((num_interactions,) + env.action_space.shape)

# obs = env.reset()

# for i in tqdm(range(num_interactions)):
#     action, _ = dqn_expert.predict(obs, deterministic=True)
#     if isinstance(env.observation_space, gym.spaces.Dict):
#         for key in expert_observations:
#             expert_observations[key][i] = obs[key]
#     else:
#         expert_observations[i] = obs
#     expert_actions[i] = action
#     obs, reward, done, info = env.step(action)
#     # done = terminated or truncated
#     if done:
#         obs = env.reset()

# if isinstance(env.observation_space, gym.spaces.Dict):
#     np.savez_compressed("expert_data_dict_gen", **expert_observations, expert_actions=expert_actions)
#     print("SAVED")
# else:
#     expert_observations = np.transpose(expert_observations, (0, 3, 1, 2))
#     np.savez_compressed("dumb_data", expert_actions=expert_actions, expert_observations=expert_observations)

"""

- To seamlessly use PyTorch in the training process, we subclass an `ExpertDataset` from PyTorch's base `Dataset`.
- Note that we initialize the dataset with the previously generated expert observations and actions.
- We further implement Python's `__getitem__` and `__len__` magic functions to allow PyTorch's dataset-handling to access arbitrary rows in the dataset and inform it about the length of the dataset.
- For more information about PyTorch's datasets, you can read: https://pytorch.org/docs/stable/data.html.
"""

from torch.utils.data.dataset import Dataset, random_split
datas = np.load("expert_data_dict_gen.npz")
expert_observations = {key: datas[key] for key in datas.files if key != 'expert_actions'}
expert_actions = datas["expert_actions"]
expert_observations['image'] = np.transpose(expert_observations['image'], (0,3,2,1))
expert_observations['image_top'] = np.transpose(expert_observations['image_top'], (0,3,2,1))
# print(expert_observations)
# print(len(expert_observations['image']))
# print(len(expert_observations))
# obs_dict = {key: expert_observations[key][0] for key in expert_observations}
# print(obs_dict)
# print(len(obs_dict))

class ExpertDataSet(Dataset):
    def __init__(self, expert_observations, expert_actions):
        self.observations = expert_observations
        self.actions = expert_actions

    def __getitem__(self, index):
        obs_dict = {key: self.observations[key][index] for key in self.observations}
        return obs_dict, self.actions[index]

    def __len__(self):
        return len(self.actions)

"""

We now instantiate the `ExpertDataSet` and split it into training and test datasets.
"""
expert_dataset = ExpertDataSet(expert_observations, expert_actions)

train_size = int(0.8 * len(expert_dataset))

test_size = len(expert_dataset) - train_size

train_expert_dataset, test_expert_dataset = random_split(
    expert_dataset, [train_size, test_size]
)

print("test_expert_dataset: ", len(test_expert_dataset))
print("train_expert_dataset: ", len(train_expert_dataset))

"""

NOTE: The supervised learning section of this code is adapted from: https://github.com/pytorch/examples/blob/master/mnist/main.py
1. We extract the policy network of our RL student agent.
2. We load the (labeled) expert dataset containing expert observations as inputs and expert actions as targets.
3. We perform supervised learning, that is, we adjust the policy network's parameters such that given expert observations as inputs to the network, its outputs match the targets (expert actions).
By training the policy network in this way the corresponding RL student agent is taught to behave like the expert agent that was used to created the expert dataset (Behavior Cloning).
"""

def pretrain_agent(
    student,
    batch_size=128,
    epochs=1000,
    scheduler_gamma=0.7,
    learning_rate=1.0,
    log_interval=100,
    no_cuda=True,
    seed=1,
    test_batch_size=64,
):
    use_cuda = not no_cuda and th.cuda.is_available()
    th.manual_seed(seed)
    device = th.device("cuda" if use_cuda else "cpu")
    kwargs = {"num_workers": 1, "pin_memory": True} if use_cuda else {}

    if isinstance(env.action_space, gym.spaces.Box):
        criterion = nn.MSELoss()
    else:
        criterion = nn.CrossEntropyLoss()

    # Extract initial policy
    model = student.policy.to(device)

    def train(model, device, train_loader, optimizer):
        model.train()

        for batch_idx, (data, target) in enumerate(train_loader):
            data = {key: data[key].to(device) for key in data}
            print(data)
            target = target.to(device)
            # print(target)
            optimizer.zero_grad()

            if isinstance(env.action_space, gym.spaces.Box):
                # PPO/A2C policy outputs actions, values, log_prob
                # SAC/TD3 policy outputs actions only
                if isinstance(student, (PPO, A2C)):
                    action, _, _ = model(data)
                else:
                    # SAC/TD3:
                    action = model(data)
                action_prediction = action.double()
            else:
                # Retrieve the logits for PPO/A2C when using discrete actions
                dist = model.get_distribution(data)
                action_prediction = dist.distribution.logits
                target = target.long()

            loss = criterion(action_prediction, target)
            loss.backward()
            optimizer.step()
            if batch_idx % log_interval == 0:
                print(
                    "Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}".format(
                        epoch,
                        batch_idx * len(data),
                        len(train_loader.dataset),
                        100.0 * batch_idx / len(train_loader),
                        loss.item(),
                    )
                )

    def test(model, device, test_loader):
        model.eval()
        test_loss = 0
        with th.no_grad():
            for data, target in test_loader:
                data = {key: data[key].to(device) for key in data}
                target = target.to(device)

                if isinstance(env.action_space, gym.spaces.Box):
                    # PPO/A2C policy outputs actions, values, log_prob
                    # SAC/TD3 policy outputs actions only
                    if isinstance(student, (PPO, A2C)):
                        action, _, _ = model(data)
                    else:
                        # SAC/TD3:
                        action = model(data)
                    action_prediction = action.double()
                else:
                    # Retrieve the logits for PPO/A2C when using discrete actions
                    dist = model.get_distribution(data)
                    action_prediction = dist.distribution.logits
                    target = target.long()

                test_loss = criterion(action_prediction, target)
        test_loss /= len(test_loader.dataset)
        print(f"Test set: Average loss: {test_loss:.4f}")

    # Here, we use PyTorch `DataLoader` to our load previously created `ExpertDataset` for training
    # and testing
    train_loader = th.utils.data.DataLoader(
        dataset=train_expert_dataset, batch_size=batch_size, shuffle=True, **kwargs
    )
    test_loader = th.utils.data.DataLoader(
        dataset=test_expert_dataset,
        batch_size=test_batch_size,
        shuffle=True,
        **kwargs,
    )

    # Define an Optimizer and a learning rate schedule.
    optimizer = optim.Adadelta(model.parameters(), lr=learning_rate)
    scheduler = StepLR(optimizer, step_size=1, gamma=scheduler_gamma)

    # Now we are finally ready to train the policy model.
    for epoch in range(1, epochs + 1):
        train(model, device, train_loader, optimizer)
        test(model, device, test_loader)
        scheduler.step()

    # Implant the trained policy network back into the RL student agent
    PPO_student.policy = model

"""Evaluate the agent before pretraining, it should be random"""

mean_reward, std_reward = evaluate_policy(PPO_student, env, n_eval_episodes=10)

print(f"Mean reward = {mean_reward} +/- {std_reward}")
print("Pretraining.......")
"""

Having defined the training procedure we can now run the pretraining!
"""

pretrain_agent(
    PPO_student,
    epochs=10,
    scheduler_gamma=0.7,
    learning_rate=1.0,
    log_interval=100,
    no_cuda=True,
    seed=1,
    batch_size=128,
    test_batch_size=128,
)
PPO_student.save("PPO_student_multi_gen")

"""

Finally, let us test how well our RL agent student learned to mimic the behavior of the expert
"""

mean_reward, std_reward = evaluate_policy(PPO_student, env, n_eval_episodes=10)

print(f"Mean reward = {mean_reward} +/- {std_reward}")

