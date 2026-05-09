import os
import torch
import json
import random
import numpy as np

class BaseRRSACAgent(object):
    def __init__(
            self, 
            config,
            actor,
            critic_1,
            critic_2,
            target_critic_1,
            target_critic_2,
            env,
            actor_optimizer,
            critic_1_optimizer,
            critic_2_optimizer
    ):
        self.config = config
        self.read_config()
        self.actor = actor
        self.critic_1 = critic_1
        self.critic_2 = critic_2
        self.target_critic_1 = target_critic_1
        self.target_critic_2 = target_critic_2
        self.env = env
        self.actor_optimizer = actor_optimizer
        self.critic_1_optimizer = critic_1_optimizer
        self.critic_2_optimizer = critic_2_optimizer
        self.initialization()

    def initialization(self):
        self.actor = self.actor.to(self.device)
        self.critic_1 = self.critic_1.to(self.device)
        self.critic_2 = self.critic_2.to(self.device)
        if self.target_critic_1 is not None:
            self.target_critic_1 = self.critic_1.to(self.device)
        if self.target_critic_2 is not None:
            self.target_critic_2 = self.critic_2.to(self.device)

        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float32)
        self.log_alpha.requires_grad = True
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.config['alpha_lr'])
        self.target_entropy = -0.5
                                           
        self.DirName = "log/"
        if "DataLogFolder" in self.config:
            self.DirName = self.config["DataLogFolder"]
        if not os.path.exists(self.DirName):
            os.makedirs(self.DirName)

        self.identifier = ""
        self.Epidx = 0
        self.StepCount = 0
        self.GlobalStepCount = 0
        self.RunningAvgEpisodeReward = 0.0

        self.actor_losses = []
        self.critic_1_losses = []
        self.critic_2_losses = []
        self.rewards = []
        self.states = []
    
    def read_config(self):
        self.num_episode = self.config["num_episode"]
        self.n_burn_in = self.config['n_burn_in']
        self.n_sequence = self.config['n_sequence']
        self.buffer_size = self.config['buffer_size']
        self.minimal_size = self.config['minimal_size']
        self.batch_size = self.config['batch_size']
        self.EpisodeMaxLength = 500
        if 'EpisodeMaxLength' in self.config:
            self.EpisodeMaxLength = self.config['EpisodeMaxLength']
        if "TargetNetUpdateStep" in self.config:
            self.TargetNetUpdateStep = self.config['TargetNetUpdateStep']
        self.stored_state = True
        if 'stored_state' in self.config:
            self.stored_state = self.config['stored_state']
        
        self.gamma = self.config["gamma"]
        self.tau = self.config['tau']

        self.LossRecordStep = 500
        if "LossRecordStep" in self.config:
            self.LossRecordStep = self.config["LossRecordStep"]
        self.device = "cpu"
        if "device" in self.config and torch.cuda.is_available():
            self.device = self.config["device"]
        self.RandomSeed = 3407 
        if "RandomSeed" in self.config:
            self.RandomSeed = self.config["RandomSeed"]

        random.seed(self.RandomSeed)

    def save_all(self):
        raise NotImplementedError

    def save_checkpoint(self):
        raise NotImplementedError

    def load_checkpoint(self, prefix):
        raise NotImplementedError

    def save_config(self, fileName):
        with open(fileName, "w") as f:
            json.dump(self.config, f)

    def SaveActorLosses(self, fileName):
        np.savetxt(fileName, np.array(self.actor_losses), fmt="%.5f", delimiter="\t")

    def SaveCritic_1_Losses(self, fileName):
        np.savetxt(fileName, np.array(self.critic_1_losses), fmt="%.5f", delimiter="\t")

    def SaveCritic_2_Losses(self, fileName):
        np.savetxt(fileName, np.array(self.critic_2_losses), fmt="%.5f", delimiter="\t")

    def SaveRewards(self, fileName):
        np.savetxt(fileName, np.array(self.rewards), fmt="%.5f", delimiter="\t")

    def SaveStates(self, fileName):
        np.savetxt(fileName, np.array(self.states), fmt="%.5f", delimiter = '\t')

    def LoadActorLosses(self, fileName):
        self.actor_losses = np.genfromtxt(fileName).tolist()

    def LoadCritic_1_Losses(self, fileName):
        self.critic_1_losses = np.genfromtxt(fileName).tolist()

    def LoadCritic_2_Losses(self, fileName):
        self.critic_2_losses = np.genfromtxt(fileName).tolist()

    def loadRewards(self, fileName):
        self.rewards = np.genfromtxt(fileName).tolist()
