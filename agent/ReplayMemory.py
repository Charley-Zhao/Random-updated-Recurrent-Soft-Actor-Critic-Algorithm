import numpy as np
import torch

def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape) 

class ReplayBuffer:

    def __init__(self, state_dim, action_dim, size, stored_state, hidden_dim, n_sequence, n_burn_in, net_names, device):
        self.state_buf = np.zeros(combined_shape(size, state_dim), dtype=np.float32)
        self.action_buf = np.zeros(combined_shape(size, action_dim), dtype=np.float32)
        self.reward_buf = np.zeros(size, dtype=np.float32)
        self.next_state_buf = np.zeros(combined_shape(size, state_dim), dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)
        self.hidden_buf = {
            net:dict(
                h = np.zeros(combined_shape(size, hidden_dim), dtype=np.float32),
                c = np.zeros(combined_shape(size, hidden_dim), dtype=np.float32),
                h2 = np.zeros(combined_shape(size, hidden_dim), dtype=np.float32),
                c2 = np.zeros(combined_shape(size, hidden_dim), dtype=np.float32),
            ) for net in net_names
        }
        self.ptr, self.size, self.campacity = 0, 0, size
        self.stored_state = stored_state
        self.n_sequence = n_sequence
        self.n_burn_in = n_burn_in
        self.net_names = net_names
        self.device = device

    def store(self, state, action, reward, next_state, done, hiddens, next_hiddens):
        self.state_buf[self.ptr] = state
        self.action_buf[self.ptr] = action
        self.reward_buf[self.ptr] = reward
        self.next_state_buf[self.ptr] = next_state
        self.done_buf[self.ptr] = done
        for net in self.net_names:
            h, c = hiddens[net]
            h2, c2 = next_hiddens[net]
            if self.stored_state:
                self.hidden_buf[net]['h'][self.ptr] = h.cpu().numpy()
                self.hidden_buf[net]['c'][self.ptr] = c.cpu().numpy()
                self.hidden_buf[net]['h2'][self.ptr] = h2.cpu().numpy()
                self.hidden_buf[net]['c2'][self.ptr] = c2.cpu().numpy()
            else:
                self.hidden_buf[net]['h'][self.ptr] = torch.zeros_like(h).cpu().numpy()
                self.hidden_buf[net]['c'][self.ptr] = torch.zeros_like(c).cpu().numpy()
                self.hidden_buf[net]['h2'][self.ptr] = torch.zeros_like(h2).cpu().numpy()
                self.hidden_buf[net]['c2'][self.ptr] = torch.zeros_like(c2).cpu().numpy()

        self.ptr = (self.ptr + 1) % self.campacity
        self.size = min(self.size + 1, self.campacity)

    def sample_batch(self, batch_size=32):
        burn_in_idxs = []
        idxs = []
        for _ in range(batch_size):
            done_included = True
            while done_included:
                idx = np.random.randint(0, self.size - self.n_burn_in - self.n_sequence - 1)
                done_included = self.done_buf[idx:idx + self.n_burn_in + self.n_sequence - 1].sum() > 0.0
            burn_in_idxs.append(np.arange(idx, idx + self.n_burn_in)[None, :])
            idxs.append(np.arange(
                idx + self.n_burn_in, idx + self.n_burn_in + self.n_sequence)[None, :])
            
        burn_in_idxs = np.concatenate(burn_in_idxs, 0)
        idxs = np.concatenate(idxs, 0)

        batch = dict(
            state = self.state_buf[idxs],
            action = self.action_buf[idxs],
            reward = self.reward_buf[idxs],
            next_state = self.next_state_buf[idxs],
            done = self.done_buf[idxs],
        )
        if self.n_burn_in > 0:
            batch.update(
                b_state = self.state_buf[burn_in_idxs],
                b_next_state = self.next_state_buf[burn_in_idxs],
                b_action = self.action_buf[burn_in_idxs],
                b_action2 = self.action_buf[burn_in_idxs + 1],
                )
            for net in self.net_names:
                batch.update({
                    net + '_b_h': self.hidden_buf[net]['h'][burn_in_idxs[:, 0]][None, :],
                    net + '_b_c': self.hidden_buf[net]['c'][burn_in_idxs[:, 0]][None, :],
                    net + '_b_h2': self.hidden_buf[net]['h2'][burn_in_idxs[:, 0]][None, :],
                    net + '_b_c2': self.hidden_buf[net]['c2'][burn_in_idxs[:, 0]][None, :]
                })                    
        else:
            for net in self.net_names:
                batch.update({
                    net + '_h': self.hidden_buf[net]['h'][idxs[:, 0]][None, :],
                    net + '_c': self.hidden_buf[net]['c'][idxs[:, 0]][None, :],
                    net + '_h2': self.hidden_buf[net]['h2'][idxs[:, 0]][None, :],
                    net + '_c2': self.hidden_buf[net]['c2'][idxs[:, 0]][None, :]
                })
        batch = {k: torch.as_tensor(
            v, dtype=torch.float32).to(self.device) 
            if v is not None else v for k,v in batch.items()}
        
        return batch