import torch
import NeuroNet_LSTM
import torch.nn.functional as F
from agent.BaseRRSAC import BaseRRSACAgent
from agent.ReplayMemory import ReplayBuffer

class RRSACAgent(BaseRRSACAgent):
    def __init__(self, config, actor, critic_1, critic_2, target_critic_1, target_critic_2, env, actor_optimizer, critic_1_optimizer, critic_2_optimizer, hidden_dim):
        super(RRSACAgent, self).__init__(
            config, actor, critic_1, critic_2, target_critic_1, target_critic_2, env, actor_optimizer, critic_1_optimizer, critic_2_optimizer
        )
        self.hidden_dim = hidden_dim
        self.init_memory()
    
    def init_memory(self):
        model_names = ['actor', 'critic_1', 'critic_2']
        self.replay_buffer = ReplayBuffer(self.env.StateDim, self.env.ActionDim, self.buffer_size, self.stored_state, self.hidden_dim, self.n_sequence, self.n_burn_in, model_names, self.device)

    def burn_in(self, data):
        b_state, b_action, b_next_state, b_action2 = data['b_state'], data['b_action'], data['b_next_state'], data['b_action2']
        actor_b_h, actor_b_c = data['actor_b_h'], data['actor_b_c']
        actor_b_h2, actor_b_c2 = data['actor_b_h2'], data['actor_b_c2']
        critic_1_b_h, critic_1_b_c = data['critic_1_b_h'], data['critic_1_b_c']
        critic_1_b_h2, critic_1_b_c2 = data['critic_1_b_h2'], data['critic_1_b_c2']
        critic_2_b_h, critic_2_b_c = data['critic_2_b_h'], data['critic_2_b_c']
        critic_2_b_h2, critic_2_b_c2 = data['critic_2_b_h2'], data['critic_2_b_c2']

        with torch.no_grad():
            _, __, actor_hidden = self.actor(b_state, (actor_b_h, actor_b_c))
            _, __, actor_next_hidden = self.actor(b_next_state, (actor_b_h2, actor_b_c2))
            actor_h, actor_c = actor_hidden
            actor_h2, actor_c2 = actor_next_hidden

            _, critic_1_hidden = self.critic_1(b_state, b_action, (critic_1_b_h, critic_1_b_c))
            _, critic_1_target_hidden = self.critic_1(b_next_state, b_action2, (critic_1_b_h2, critic_1_b_c2))
            critic_1_h, critic_1_c = critic_1_hidden
            critic_1_h2, critic_1_c2 = critic_1_target_hidden

            _, critic_2_hidden = self.critic_2(b_state, b_action, (critic_2_b_h, critic_2_b_c))
            _, critic_2_target_hidden = self.critic_2(b_next_state, b_action2, (critic_2_b_h2, critic_2_b_c2))
            critic_2_h, critic_2_c = critic_2_hidden
            critic_2_h2, critic_2_c2 = critic_2_target_hidden

        data['actor_h'], data['actor_c'] = actor_h.detach(), actor_c.detach()
        data['actor_h2'], data['actor_c2'] = actor_h2.detach(), actor_c2.detach()
        data['critic_1_h'], data['critic_1_c'] = critic_1_h.detach(), critic_1_c.detach()
        data['critic_1_h2'], data['critic_1_c2'] = critic_1_h2.detach(), critic_1_c2.detach()
                data['critic_2_h'], data['critic_2_c'] = critic_2_h.detach(), critic_2_c.detach()
        data['critic_2_h2'], data['critic_2_c2'] = critic_2_h2.detach(), critic_2_c2.detach()

        return data

    def burn_in_zero(self, data):
        b_state, b_action, b_next_state, b_action2 = data['b_state'], data['b_action'], data['b_next_state'], data['b_action2']
        actor_b_h, actor_b_c = torch.zeros_like(data['actor_b_h']), torch.zeros_like(data['actor_b_c'])
        actor_b_h2, actor_b_c2 = torch.zeros_like(data['actor_b_h2']), torch.zeros_like(data['actor_b_c2'])
        critic_1_b_h, critic_1_b_c = torch.zeros_like(data['critic_1_b_h']), torch.zeros_like(data['critic_1_b_c'])
        critic_1_b_h2, critic_1_b_c2 = torch.zeros_like(data['critic_1_b_h2']), torch.zeros_like(data['critic_1_b_c2'])
        critic_2_b_h, critic_2_b_c = torch.zeros_like(data['critic_2_b_h']), torch.zeros_like(data['critic_2_b_c'])
        critic_2_b_h2, critic_2_b_c2 = torch.zeros_like(data['critic_2_b_h2']), torch.zeros_like(data['critic_2_b_c2'])

        with torch.no_grad():
            _, __, actor_hidden = self.actor(b_state, (actor_b_h, actor_b_c))
            _, __, actor_next_hidden = self.actor(b_next_state, (actor_b_h2, actor_b_c2))
            actor_h, actor_c = actor_hidden
            actor_h2, actor_c2 = actor_next_hidden

            _, critic_1_hidden = self.critic_1(b_state, b_action, (critic_1_b_h, critic_1_b_c))
            _, critic_1_target_hidden = self.critic_1(b_next_state, b_action2, (critic_1_b_h2, critic_1_b_c2))
            critic_1_h, critic_1_c = critic_1_hidden
            critic_1_h2, critic_1_c2 = critic_1_target_hidden

            _, critic_2_hidden = self.critic_2(b_state, b_action, (critic_2_b_h, critic_2_b_c))
            _, critic_2_target_hidden = self.critic_2(b_next_state, b_action2, (critic_2_b_h2, critic_2_b_c2))
            critic_2_h, critic_2_c = critic_2_hidden
            critic_2_h2, critic_2_c2 = critic_2_target_hidden

        data['actor_h'], data['actor_c'] = actor_h.detach(), actor_c.detach()
        data['actor_h2'], data['actor_c2'] = actor_h2.detach(), actor_c2.detach()
        data['critic_1_h'], data['critic_1_c'] = critic_1_h.detach(), critic_1_c.detach()
        data['critic_1_h2'], data['critic_1_c2'] = critic_1_h2.detach(), critic_1_c2.detach()
        data['critic_2_h'], data['critic_2_c'] = critic_2_h.detach(), critic_2_c.detach()
        data['critic_2_h2'], data['critic_2_c2'] = critic_2_h2.detach(), critic_2_c2.detach()

        return data

    def take_action(self, state, actor_hidden):
        state = torch.as_tensor(state, dtype = torch.float32).to(self.device).unsqueeze(0).unsqueeze(0)
        action, logprob, next_actor_hidden = self.actor(state, actor_hidden)
        action = action.squeeze(0).squeeze(0)
        if next_actor_hidden is not None:
            next_actor_hidden = (next_actor_hidden[0].detach(), next_actor_hidden[1].detach())
        return action.item(), logprob.item(), next_actor_hidden
    
    def get_critic_hidden(self, state, action, critic_net, critic_hidden):
        state = torch.as_tensor(state, dtype=torch.float32).to(self.device).unsqueeze(0).unsqueeze(0)
        action = torch.as_tensor(action, dtype=torch.float32).to(self.device).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        _, next_critic_hidden = critic_net(state, action, critic_hidden)
        if next_critic_hidden is not None:
            next_critic_hidden = (next_critic_hidden[0].detach(), next_critic_hidden[1].detach())
        return next_critic_hidden
    
    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) + param.data * self.tau)

    def compute_loss_critic(self, data):
        state, action, reward, next_state, done = data['state'], data['action'], data['reward'], data['next_state'], data['done']
        actor_h, actor_c, actor_h2, actor_c2 = data['actor_h'], data['actor_c'], data['actor_h2'], data['actor_c2']
        critic_1_h, critic_1_c, critic_1_h2, critic_1_c2 = data['critic_1_h'], data['critic_1_c'], data['critic_1_h2'], data['critic_1_c2']
        critic_2_h, critic_2_c, critic_2_h2, critic_2_c2 = data['critic_2_h'], data['critic_2_c'], data['critic_2_h2'], data['critic_2_c2']

        q1, _ = self.critic_1(state, action, (critic_1_h, critic_1_c))
        q2, _ = self.critic_2(state, action, (critic_2_h, critic_2_c))

        next_action, log_prob, _ = self.actor(next_state, (actor_h2, actor_c2))
        entropy = -log_prob
        q1_next, _ = self.target_critic_1(next_state, next_action, (critic_1_h2, critic_1_c2))
        q2_next, _ = self.target_critic_2(next_state, next_action, (critic_2_h2, critic_2_c2))
        next_q_value = torch.min(q1_next, q2_next) + self.log_alpha.exp() * entropy
        td_target = reward + self.gamma * (1 - done) * next_q_value.squeeze(-1)

        critic_1_loss = torch.mean(F.mse_loss(q1.squeeze(-1)[:,-10:], td_target.detach()[:,-10:]))
        critic_2_loss = torch.mean(F.mse_loss(q2.squeeze(-1)[:,-10:], td_target.detach()[:,-10:]))

        return critic_1_loss, critic_2_loss
    
    def compute_loss_actor(self, data):
        state = data['state']
        actor_h, actor_c = data['actor_h'], data['actor_c']
        critic_1_h, critic_1_c = data['critic_1_h'], data['critic_1_c']
        critic_2_h, critic_2_c = data['critic_2_h'], data['critic_2_c']

        new_action, log_prob, _ = self.actor(state, (actor_h, actor_c)) 
        entropy = -log_prob
        q1_value, _ = self.critic_1(state, new_action, (critic_1_h, critic_1_c))
        q2_value, _ = self.critic_2(state, new_action, (critic_2_h, critic_2_c))
        
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy.squeeze(-1)[:,-10:] - torch.min(q1_value.squeeze(-1)[:,-10:], q2_value.squeeze(-1)[:,-10:]))
        alpha_loss = torch.mean((entropy.squeeze(-1)[:,-10:] - self.target_entropy).detach() * self.log_alpha.exp())
        
        return actor_loss, alpha_loss
    
    def update(self, data):
        if self.n_burn_in > 0:
            data = self.burn_in(data)

        critic_1_loss, critic_2_loss = self.compute_loss_critic(data)

        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()

        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        actor_loss, alpha_loss = self.compute_loss_actor(data)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        if (self.GlobalStepCount % self.TargetNetUpdateStep) == 0:
            self.soft_update(self.critic_1, self.target_critic_1)
            self.soft_update(self.critic_2, self.target_critic_2)

        return actor_loss.item(), critic_1_loss.item(), critic_2_loss.item()

    def train_off_policy_agent(self, env):
        return_list = []
        
        for i_episode in range(self.num_episode):
            actor_hidden = NeuroNet_LSTM.get_initialized_hidden(self.hidden_dim)
            critic_1_hidden = NeuroNet_LSTM.get_initialized_hidden(self.hidden_dim)
            critic_2_hidden = NeuroNet_LSTM.get_initialized_hidden(self.hidden_dim)
            epside_return = 0.0
            env.map_change()
            env.init_map()
            state, info = env.reset(i_episode)
            print('Episode:{}'.format(i_episode))
            print('At Step 0:')
            print(info)
            done = False
            StepCount = 0
            epside_return_list = []
            while not done:
                env.map_update(StepCount)
                action, logprob, next_actor_hidden = self.take_action(state, actor_hidden)
                next_critic_1_hidden = self.get_critic_hidden(state, action, self.critic_1, critic_1_hidden)
                next_critic_2_hidden = self.get_critic_hidden(state, action, self.critic_2, critic_2_hidden)
                next_state, reward, done, info = env.step(action,i_episode)
                hidden = {'actor':actor_hidden, 'critic_1':critic_1_hidden, 'critic_2':critic_2_hidden}
                next_hidden = {'actor':next_actor_hidden, 'critic_1':next_critic_1_hidden, 'critic_2':next_critic_2_hidden}
                self.replay_buffer.store(state, action, reward, next_state, done, hidden, next_hidden)

                state = next_state
                actor_hidden = next_actor_hidden
                critic_1_hidden = next_critic_1_hidden
                critic_2_hidden = next_critic_2_hidden

                epside_return_list.append(reward)

                self.states.append([info["CurrentState"][0], info["CurrentState"][1], logprob])
                if self.GlobalStepCount > self.minimal_size:
                    batch = self.replay_buffer.sample_batch(self.batch_size)
                    self.update(batch)
                self.GlobalStepCount += 1
                StepCount += 1

            for _ in epside_return_list[::-1]:
                epside_return = self.gamma * epside_return + _
            self.RunningAvgEpisodeReward = (self.RunningAvgEpisodeReward * i_episode + epside_return) / (i_episode + 1)
            self.Epidx += 1
            print('End Step is:{}'.format(StepCount))
            print('Reward Sum=' + str(epside_return))
            print('Running Average Episode Reward Sum:{}'.format(self.RunningAvgEpisodeReward))
            print(info)
            print('\n')
            return_list.append(epside_return)

            self.rewards.append([i_episode, StepCount, self.GlobalStepCount, epside_return, self.RunningAvgEpisodeReward])

            if self.config["LogFlag"] and i_episode % self.config["LogFrequency"] == 0:
                self.save_checkpoint()

        self.save_all()
        return return_list
    
    def test_agent(self, episode, step, recorder):
        for episode_num in range(episode):
            self.env.init_map()
            state, _ = self.env.reset_test(episode_num)
            done = False
            rewardsum = 0.0
            actor_hidden = NeuroNet_LSTM.get_initialized_hidden(self.hidden_dim)
            stateinfo = []
            stateinfo.append(_['CurrentState'])
            for stepcount in range(step):
                with torch.no_grad():
                    self.env.map_update(stepcount)
                    action, logprob, next_actor_hidden = self.take_action(state, actor_hidden) 
                    next_state, reward, done, info = self.env.step(action,episode_num)
                    stateinfo.append(info['CurrentState'])
                    rewardsum += reward
                    recorder.push(episode_num, stepcount, action, reward, info)
                    if done:
                        next_state = None
                    state = next_state
                    actor_hidden = next_actor_hidden
                    if done:
                        break
        return stateinfo, rewardsum, stepcount
    
    def save_all(self, identifier = None):
        if identifier is None:
            identifier = self.identifier
        prefix = self.DirName + identifier + "Finalepoch" + str(self.num_episode) 

        torch.save(
            {
                "Episode": self.num_episode,
                "GlobalStep": self.GlobalStepCount,
                "actor_state_dict": self.actor.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_1_state_dict": self.critic_1.state_dict(),
                "critic_1_optimizer_state_dict": self.critic_1_optimizer.state_dict(),
                "critic_2_state_dict": self.critic_1.state_dict(),
                "critic_2_optimizer_state_dict": self.critic_1_optimizer.state_dict(),
            },
            prefix + "_checkpoint.pt"
        )
        self.SaveRewards(prefix + "_reward.txt")
        self.SaveStates(prefix + "_state.txt")

    def save_checkpoint(self, identifier=None):
        if identifier is None:
            identifier = self.identifier
        prefix = self.DirName + identifier + "Episode" + str(self.Epidx)
        self.SaveRewards(prefix + "_reward.txt")
        self.SaveStates(prefix + "_state.txt")
        torch.save(
           {
                "Episode": self.Epidx,
                "GlobalStep": self.GlobalStepCount,
                "actor_state_dict": self.actor.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_1_state_dict": self.critic_1.state_dict(),
                "critic_1_optimizer_state_dict": self.critic_1_optimizer.state_dict(),
                "critic_2_state_dict": self.critic_1.state_dict(),
                "critic_2_optimizer_state_dict": self.critic_1_optimizer.state_dict(),
            },
            prefix + "_checkpoint.pt",
        )

    def load_checkpoint(self, identifier=None):
        if identifier is None:
            identifier = self.identifier
        prefix = self.DirName + identifier + "Episode" + str(self.Epidx)
        self.loadRewards(prefix + "_reward.txt")
        checkpoint = torch.load(prefix + "_checkpoint.pt")
        self.Epidx = checkpoint["episode"]
        self.GlobalStepCount = checkpoint["GlobalStep"]
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_1.load_state_dict(checkpoint["critic_1_state_dict"])
        self.critic_1_optimizer.load_state_dict(checkpoint["critic_1_optimizer_state_dict"])
        self.critic_2.load_state_dict(checkpoint["critic_1_state_dict"])
        self.critic_2_optimizer.load_state_dict(checkpoint["critic_1_optimizer_state_dict"])








        



            



        
            

    
        