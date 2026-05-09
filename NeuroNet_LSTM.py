import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

def get_initialized_hidden(hidden_size):
    h_0, c_0 = None, None
    h_0 = torch.zeros((
        1,
        1,
        hidden_size),
        dtype=torch.float32)
        
    c_0 = torch.zeros((
        1,
        1,
        hidden_size),
        dtype=torch.float32)
        
    return (h_0, c_0)

def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)
    elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        gain = nn.init.calculate_gain('relu')
        nn.init.orthogonal_(m.weight.data, gain)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)

class PolicyNetContinuous(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNetContinuous, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, 32)
        self.norm = nn.LayerNorm(32)
        self.lstm = nn.LSTM(32, hidden_dim, num_layers=1, batch_first=True)
        self.fc2 = nn.Linear(hidden_dim, 32)
        self.fc_mu = torch.nn.Linear(32, action_dim)
        self.fc_std = torch.nn.Linear(32, action_dim)

        self.apply(weight_init) 

    def forward(self, state, hidden):
        state1 = self.fc1(state)
        state1 = F.leaky_relu(self.norm(state1))

        self.lstm.flatten_parameters() 
        h, hidden = self.lstm(state1, hidden)
        out = F.leaky_relu(self.fc2(h))

        mu = self.fc_mu(out)
        std = F.softplus(self.fc_std(out))
        dist = Normal(mu, std) 
        normal_sample = dist.rsample() 
        log_prob = dist.log_prob(normal_sample)
        action = torch.tanh(normal_sample)
        log_prob = log_prob - torch.log(1 - torch.tanh(normal_sample).pow(2) + 1e-6)
        action = np.pi * action 

        return action, log_prob, hidden
    
class QValueNetContinuous(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNetContinuous, self).__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, 32)
        self.norm = nn.LayerNorm(32)
        self.lstm = nn.LSTM(32, hidden_dim, num_layers=1, batch_first=True)
        self.fc2 = nn.Linear(hidden_dim, 32)
        self.fc_out = nn.Linear(32, 1)
            
        self.apply(weight_init)

    def forward(self, state, action, hidden):
        state_act = torch.cat([state, action], dim=-1)
        state1 = self.fc1(state_act)
        state1 = F.leaky_relu(self.norm(state1))
      
        self.lstm.flatten_parameters()
        h, hidden = self.lstm(state1, hidden)
        out = self.fc_out(F.leaky_relu(self.fc2(h)))

        return out, hidden


