import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
from torch import optim
from copy import deepcopy
from agent.RRSAC import RRSACAgent
from environment.environment_con import FluidMap, TrajRecorder
from NeuroNet_LSTM import PolicyNetContinuous, QValueNetContinuous

torch.manual_seed(3407)
torch.set_num_threads(16)
torch.autograd.set_detect_anomaly(True)

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
config = dict()
    
def try_gpu(i = 0):
    if torch.cuda.device_count() >= i+1:
        return torch.device(f'cuda:{i}')
    return torch.device('cpu')

def try_all_gpus():
    devices = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
    return devices if devices else [torch.device('cpu')]

devices = try_all_gpus()
    
MapName = "Karmen_Vortex"
config['num_episode'] = 10000
config['n_burn_in'] = 10
config['n_sequence'] = 10
config['gamma'] = 0.99
config['tau'] = 0.002
config['buffer_size'] = 50000
config['minimal_size'] = 500
config['batch_size'] = 64
config['device'] = 'cuda:0'
config['RandomSeed'] = 3407
config['stored_state'] = True

config['TargetNetUpdateStep'] = 10
config['LogFlag'] = True
config['LogFrequency'] = 50

config["FluidName"] = MapName

config["FinalReward"] = 3000
config['EpisodeMaxLength'] = 550

config['actor_lr'] = 1e-4
config['critic_lr'] = 1e-3
config['alpha_lr'] = 1e-4
config['LoadExistingModel'] = False
config['LoadModelFile'] = MapName + "dynamicMazeModel.pt"
config["SaveModelFile"] = 'deltat01_Tm10_Re5000.pt'

env = FluidMap(config)
state_dim = env.StateDim
action_dim = env.ActionDim
hidden_dim = 128

actor = PolicyNetContinuous(state_dim, hidden_dim, action_dim)
actor = nn.DataParallel(actor, device_ids = devices)

critic_1 = QValueNetContinuous(state_dim, hidden_dim, action_dim)
critic_1 = nn.DataParallel(critic_1, device_ids = devices)

critic_2 = QValueNetContinuous(state_dim, hidden_dim, action_dim)
critic_2 = nn.DataParallel(critic_2, device_ids = devices)

target_critic_1 = QValueNetContinuous(state_dim, hidden_dim, action_dim)
target_critic_1 = nn.DataParallel(target_critic_1, device_ids = devices)

target_critic_2 = QValueNetContinuous(state_dim, hidden_dim, action_dim)
target_critic_2 = nn.DataParallel(target_critic_2, device_ids = devices)

optimizer_actor = optim.Adam(actor.parameters(), lr=config['actor_lr'])
optimizer_critic_1 = optim.Adam(critic_1.parameters(), lr=config['critic_lr'])
optimizer_critic_2 = optim.Adam(critic_2.parameters(), lr=config['critic_lr'])

agent = RRSACAgent(
    config,
    actor,
    critic_1,
    critic_2,
    target_critic_1,
    target_critic_2,
    env,
    optimizer_actor,
    optimizer_critic_1,
    optimizer_critic_2,
    hidden_dim
)

TrainFlag = False
TestFlag = True

if TrainFlag:
    if config["LoadExistingModel"]:
        checkpoint = torch.load(config["LoadModelFile"])
        agent.actor.load_state_dict(checkpoint["actor_state_dict"])
        agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        agent.critic_1.load_state_dict(checkpoint["critic_1_state_dict"])
        agent.critic_1_optimizer.load_state_dict(checkpoint["critic_2_optimizer_state_dict"])
        agent.critic_2.load_state_dict(checkpoint["critic_1_state_dict"])
        agent.critic_2_optimizer.load_state_dict(checkpoint["critic_2_optimizer_state_dict"])

    return_list = agent.train_off_policy_agent(env)
    return_save = np.array(return_list)
    np.savetxt(config["FluidName"]+'seq_length10.txt', return_save, fmt='%.5f', delimiter='\t')

    episode_list = list(range(0, config['num_episode']))
    data = pd.Series(return_list)
    window_size = 20
    moving_avg = data.rolling(window = window_size).mean()
    fig = plt.figure()
    plt.xlabel('Episodes')
    plt.ylabel('Returns')
    plt.title('Swimmer Exploration in Karmen Vortex')
    plt.plot(moving_avg)
    plt.savefig("Episodes_Returns.png", dpi = 600)
    plt.close()

    torch.save(
        {
            "actor_state_dict": agent.actor.state_dict(),
            "actor_optimizer_state_dict": agent.actor_optimizer.state_dict(),
            "critic_1_state_dict": agent.critic_1.state_dict(),
            "critic_1_optimizer_state_dict": agent.critic_1_optimizer.state_dict(),
            "critic_2_state_dict": agent.critic_2.state_dict(),
            "critic_2_optimizer_state_dict": agent.critic_2_optimizer.state_dict(),
        },
        config["SaveModelFile"],
    )

if TestFlag:
    config["LoadExistingModel"] = True

    checkpoint = torch.load(config["SaveModelFile"])
    agent.actor.load_state_dict(checkpoint["actor_state_dict"])
    agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])

    recorder = TrajRecorder()
    stateinfo, RewardAverage, StepCount = agent.test_agent(16, 550, recorder)
    recorder.write_to_file('LSTM_SAC_Re5000'+ "deltat01_Tm10.txt")

    