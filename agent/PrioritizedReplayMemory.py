import numpy as np
from agent.ReplayMemory import Transition

np.random.seed(1)


class SumTree(object):

    def __init__(self, capacity):
        self.data_pointer = 0
        self.data_count = 0
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)
        self.data = np.zeros(capacity, dtype=object)

    def add(self, p, data):
        tree_idx = self.data_pointer + self.capacity - 1
        self.data[self.data_pointer] = data  
        self.update(tree_idx, p) 

        self.data_pointer += 1
        if self.data_pointer >= self.capacity:  
            self.data_pointer = 0
        self.data_count += 1.0

    def update(self, tree_idx, p):
        change = p - self.tree[tree_idx]
        self.tree[tree_idx] = p
        while tree_idx != 0: 
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def get_leaf(self, v):
        parent_idx = 0
        while True: 
            cl_idx = 2 * parent_idx + 1 
            cr_idx = cl_idx + 1
            if cl_idx >= len(self.tree):  
                leaf_idx = parent_idx
                break
            else:  
                if v <= self.tree[cl_idx]:
                    parent_idx = cl_idx
                else:
                    v -= self.tree[cl_idx]
                    parent_idx = cr_idx

        data_idx = leaf_idx - self.capacity + 1
        return leaf_idx, self.tree[leaf_idx], self.data[data_idx]

    @property
    def total_p(self):
        return self.tree[0] 

class PrioritizedReplayMemory(object):  

    def __init__(
        self, capacity, config, epsilon=0.01, alpha=0.6, beta=0.4, beta_increment_per_sampling=0.001, abs_err_upper=1.0
        ):
        self.tree = SumTree(capacity)
        self.epsilon = 0.01 
        self.alpha = 0.6 
        self.beta = 0.4 
        self.beta_increment_per_sampling = 0.001
        self.abs_err_upper = 1.0  

        if "priorityMemory_epsilon" in config:
            self.epsilon = config["priorityMemory_epsilon"]
        if "priorityMemory_alpha" in config:
            self.alpha = config["priorityMemory_alpha"]
        if "priorityMemory_beta" in config:
            self.beta = config["priorityMemory_beta"]
        if "priorityMemory_betaIncrement" in config:
            self.beta_increment_per_sampling = config["priorityMemory_betaIncrement"]
        if "priorityMemory_absErrUpper" in config:
            self.abs_err_upper = config["priorityMemory_absErrUpper"]

    def store(self, transition):
        max_p = np.max(self.tree.tree[-self.tree.capacity :])  
        if max_p == 0:
            max_p = self.abs_err_upper
        self.tree.add(max_p, transition)

    def sample(self, n):
        b_idx = np.empty((n,), dtype=np.int32)
        b_memory = []
        ISWeights = np.empty((n, 1))
        pri_seg = self.tree.total_p / n 
        self.beta = np.min([1.0, self.beta + self.beta_increment_per_sampling])
        min_prob = np.min(self.tree.tree[-self.tree.capacity :]) / self.tree.total_p  
        for i in range(n):
            a, b = pri_seg * i, pri_seg * (i + 1)
            v = np.random.uniform(a, b)
            idx, p, data = self.tree.get_leaf(v)
            prob = p / self.tree.total_p
            ISWeights[i, 0] = np.power(prob / min_prob, -self.beta)
            b_idx[i] = idx
            b_memory.append(data)
        return b_memory, b_idx, ISWeights

    def batch_update(self, tree_idx, abs_errors):
        abs_errors += self.epsilon  
        clipped_errors = np.minimum(abs_errors, self.abs_err_upper)
        ps = np.power(clipped_errors, self.alpha)
        for ti, p in zip(tree_idx, ps):
            self.tree.update(ti, p)

    def __len__(self):
        return int(self.tree.data_count)
