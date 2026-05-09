import numpy as np
import math
import matplotlib.pyplot as plt
import random
from copy import deepcopy

np.random.seed(3407)

class TrajRecorder:

    def __init__(self):
        self.recorder = []

    def write_to_file(self, FileName):
        output = np.array(self.recorder)
        np.savetxt(FileName, output, fmt="%.5f", delimiter="\t")

    def push(self, epidx, StepCount, action, reward, info):
        data=[] 
        data.append(epidx)
        data.append(StepCount)
        data += info["CurrentState"].tolist()
        data += info["TargetState"].tolist()
        data.append(action)
        data.append(reward)
        self.recorder.append(data)

class Swimmer:

    def __init__(self, config, concen, d_concenx, d_conceny, FluidUMat, FluidVMat, map_choice, seed = 3407):       
        self.config = config
        self.StateDim = 6 
        self.ActionDim = 1        
        self.StepCount = 0
        self.delta_t = 0.01 
        self.CurrentState = np.array([0.0, 0.0, 0.0])
        self.FluidUMat = FluidUMat 
        self.FluidVMat = FluidVMat 
        self.concen = concen
        self.d_concenx = d_concenx
        self.d_conceny = d_conceny
        self.info = {}
        self.test_num = 0
        self.RandomSeed = seed
        np.random.seed(self.RandomSeed)
        random.seed(self.RandomSeed)
        self.map_choice = map_choice
    
    def GetSensorInfo(self):
        i = math.floor(self.CurrentState[0] * 100 + 0.5) 
        j = math.floor(self.CurrentState[1] * 100 + 0.5)
        state = []
        state.append(self.concen[i, j])
        state.append(self.d_concenx[i, j])
        state.append(self.d_conceny[i, j])
        state.append(self.CurrentState[2])
        state.append(self.FluidUMat[i, j])
        state.append(self.FluidVMat[i, j])
        return state
    
    def step(self, action, episode):
        reward = 0.0
        velocity = np.array([3, 0, action], dtype=np.float32)
        phi = self.CurrentState[2]
        i = math.floor(self.CurrentState[0] * 100 + 0.5) 
        j = math.floor(self.CurrentState[1] * 100 + 0.5) 
        move_x = (velocity[0] * math.cos(phi) - velocity[1] * math.sin(phi) + self.FluidUMat[i, j]) * self.delta_t
        move_y = (velocity[0] * math.sin(phi) + velocity[1] * math.cos(phi) + self.FluidVMat[i, j]) * self.delta_t
        jm = np.array([move_x, move_y, velocity[2]], dtype=np.float32)
        FakeExplore = self.CurrentState + jm
        self.CurrentState += jm
        self.CurrentState[2] = (self.CurrentState[2] + 2 * np.pi) % (2 * np.pi)

        if (FakeExplore[0] < 0.04) or (FakeExplore[1] < 0.04) or (FakeExplore[0] > (self.FluidUMat.shape[0] / 100 - 0.04)) or (FakeExplore[1] > (self.FluidUMat.shape[1] / 100 - 0.04)) or ((np.linalg.norm(FakeExplore[0:2] - [0.15, 0.5], ord=2)) <= 0.09):
            reward -= 200.0
            done = True

            distance = self.TargetState - self.CurrentState[0:2]
            NormDist = np.linalg.norm(distance, ord=2)
            reward += 800*np.exp(-2.5*episode/10000)/3*(self.DistLastStep - 0.99*NormDist)
            self.DistLastStep = NormDist

        else:
            distance = self.TargetState - self.CurrentState[0:2]
            NormDist = np.linalg.norm(distance, ord=2)
            reward += 800*np.exp(-2.5*episode/10000)/3*(self.DistLastStep - 0.99*NormDist)
            self.DistLastStep = NormDist
            done = False

            dconcen = np.array([self.d_concenx[i, j], self.d_conceny[i, j]], dtype=np.float32)
            d_conceny_np = np.array(self.d_conceny[i, j], dtype=np.float32)
            d_concenx_np = np.array(self.d_concenx[i, j], dtype=np.float32)
            self.degree = np.arctan2(d_conceny_np, d_concenx_np)
            move = np.array([move_x, move_y], dtype=np.float32)
            reward += 4 * np.dot(dconcen, move) / ((np.linalg.norm(dconcen, ord=2) * np.linalg.norm(move, ord=2)) + 1e-6)

            if self.is_terminal(distance):
                reward += self.config["FinalReward"]
                done = True
            else:
                reward -= 1
                done = False

            if self.StepCount == self.config["EpisodeMaxLength"]:
                done = True
                reward -= 2000.0

        self.StepCount += 1
        state = self.GetSensorInfo()
        phi = self.CurrentState[2]
        dx= distance[0] * math.cos(phi) + distance[1] * math.sin(phi)
        dy = -distance[0] * math.sin(phi) + distance[1] * math.cos(phi)
        self.info["CurrentState"] = self.CurrentState.copy()
        self.info["TargetState"] = self.TargetState.copy()
        self.info["CurrentDistance"] = math.sqrt(dx ** 2 + dy ** 2)
        State = np.array(state)

        return State, reward, done, self.info.copy()

    def is_terminal(self, distance):
        return np.linalg.norm(distance, ord=2) < 0.02
    
    def reset_helper(self, episode):
        if self.map_choice == 1 :
            self.TargetState = np.array([0.4, 0.62], dtype=np.float32)
        if self.map_choice == 2 :
            self.TargetState = np.array([0.4, 0.38], dtype=np.float32)
        if self.map_choice == 3 :
            self.TargetState = np.array([0.6, 0.62], dtype=np.float32)
        if self.map_choice == 4 :
            self.TargetState = np.array([0.6, 0.38], dtype=np.float32)
            
        random_num = np.random.random()
        up_down = int(random_num>0.5)
        col = up_down*random.randint(25, 40 + 10 * np.floor(episode / 50) / np.floor(10000 / 50), 75) + (1 - up_down)*random.randint(60 - 10 * np.floor(episode / 50) / np.floor(10000 / 0))
        row = random.randint(125, 140 + 35 * np.floor(episode / 50) / np.floor(10000 / 50)) 
        self.CurrentState = np.array([row / 100, col / 100, random.random() * 2 * math.pi], dtype=np.float32)

    def reset_helper_test(self, episode):
        if self.map_choice == 1 :
            self.TargetState = np.array([0.4, 0.62], dtype=np.float32)
        if self.map_choice == 2 :
            self.TargetState = np.array([0.4, 0.38], dtype=np.float32)
        if self.map_choice == 3 :
            self.TargetState = np.array([0.6, 0.62], dtype=np.float32)
        if self.map_choice == 4 :
            self.TargetState = np.array([0.6, 0.38], dtype=np.float32)
        
        col2 = random.randint(25, 75) 
        row2 = random.randint(125, 175) 
        self.CurrentState = np.array([row2 / 100, col2 / 100, random.random() * 2 * math.pi], dtype=np.float32)
    
    def reset(self, episode):
        self.StepCount = 0
        self.info = {}
        self.reset_helper(episode)
        state = self.GetSensorInfo()
        i = math.floor(self.CurrentState[0] * 100 + 0.5) 
        j = math.floor(self.CurrentState[1] * 100 + 0.5) 
        d_conceny_np = np.array(self.d_conceny[i, j], dtype=np.float32)
        d_concenx_np = np.array(self.d_concenx[i, j], dtype=np.float32)
        self.degree = np.arctan2(d_conceny_np, d_concenx_np)
        distance = self.TargetState - self.CurrentState[0:2]
        self.MinDistSoFar = np.linalg.norm(distance, ord=2)
        self.DistLastStep = self.MinDistSoFar
        phi = self.CurrentState[2]
        dx = distance[0] * math.cos(phi) + distance[1] * math.sin(phi)
        dy = -distance[0] * math.sin(phi) + distance[1] * math.cos(phi)
        self.info["CurrentState"] = self.CurrentState.copy()
        self.info["TargetState"] = self.TargetState.copy()
        self.info["CurrentDistance"] = math.sqrt(dx ** 2 + dy ** 2)
        State = np.array(state)
        return State, self.info.copy()
    
    def reset_test(self, episode):
        self.StepCount = 0
        self.info = {}
        self.reset_helper_test(episode)
        state = self.GetSensorInfo()
        i = math.floor(self.CurrentState[0] * 100 + 0.5) 
        j = math.floor(self.CurrentState[1] * 100 + 0.5) 
        d_conceny_np = np.array(self.d_conceny[i, j], dtype=np.float32)
        d_concenx_np = np.array(self.d_concenx[i, j], dtype=np.float32)
        self.degree = np.arctan2(d_conceny_np, d_concenx_np)
        distance = self.TargetState - self.CurrentState[0:2]
        self.MinDistSoFar = np.linalg.norm(distance, ord=2)
        self.DistLastStep = self.MinDistSoFar
        phi = self.CurrentState[2]
        dx = distance[0] * math.cos(phi) + distance[1] * math.sin(phi)
        dy = -distance[0] * math.sin(phi) + distance[1] * math.cos(phi)
        self.info["CurrentState"] = self.CurrentState.copy()
        self.info["TargetState"] = self.TargetState.copy()
        self.info["CurrentDistance"] = math.sqrt(dx ** 2 + dy ** 2)
        State = np.array(state)
        return State, self.info.copy()
    
    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result
                
class FluidMap:
    def __init__(self, config, seed=3047):
        self.config = config
        self.map_choice = 1
        self.start_time = 0
        self.ReadMap()
        self.agent = Swimmer(config, self.concen, self.dx_concen, self.dy_concen, self.FluidUMat, self.FluidVMat, self.map_choice, seed)
        self.ActionDim = self.agent.ActionDim
        self.StateDim = self.agent.StateDim

    def map_change(self):
        self.agent.map_choice = random.randint(1,2)
        self.start_time = random.randint(0,50)
    
    def init_map(self):
        return
 
    def ReadMap(self):
        return
 
    def map_update(self, step_count):
        return
 
    def step(self, action):
        return self.agent.step(action)

    def reset(self):
        return self.agent.reset()
    
    def reset_test(self):
        return self.agent.reset_test()

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            setattr(result, k, deepcopy(v, memo))
        return result
        

    

    


