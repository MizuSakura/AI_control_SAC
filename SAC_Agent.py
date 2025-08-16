from NeuralNetwork import QNetwork,Actor
from Replay_buffer import ReplayBuffer
import torch
import torch.optim as optim
import torch.nn.functional as F
class SAC:
    def __init__(self, state_dim, action_dim, max_action):
        self.gamma = 0.99
        self.tau = 0.005
        self.alpha = 0.2
        self.batch_size = 256

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize Networks
        self.q_network1 = QNetwork(state_dim, action_dim).to(self.device)
        self.q_network2 = QNetwork(state_dim, action_dim).to(self.device)
        self.target_q_network1 = QNetwork(state_dim, action_dim).to(self.device)
        self.target_q_network2 = QNetwork(state_dim, action_dim).to(self.device)
        self.actor = Actor(state_dim, action_dim, max_action).to(self.device)

        # Copy initial weights to target networks
        self.target_q_network1.load_state_dict(self.q_network1.state_dict())
        self.target_q_network2.load_state_dict(self.q_network2.state_dict())

        # Optimizers
        self.q_optimizer1 = torch.optim.Adam(self.q_network1.parameters(), lr=3e-4)
        self.q_optimizer2 = torch.optim.Adam(self.q_network2.parameters(), lr=3e-4)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)

        self.memory = ReplayBuffer(1_000_000)

    def select_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action, _ = self.actor.sample(state)
        return action.cpu().data.numpy().flatten()

    def optimzie_model(self):
        if len(self.memory) < self.batch_size:
            return

        state, action, reward, next_state, done = self.memory.sample(self.batch_size)
        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        done = torch.FloatTensor(done).unsqueeze(1).to(self.device)
        
        # Update Critic Networks
        with torch.no_grad():
            next_action, log_prob = self.actor.sample(next_state)
            target_q1 = self.target_q_network1(next_state, next_action)
            target_q2 = self.target_q_network2(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * log_prob
            target_q_value = reward + (1 - done) * self.gamma * target_q
            
        current_q1 = self.q_network1(state, action)
        current_q2 = self.q_network2(state, action)
        
        q_loss1 = F.mse_loss(current_q1, target_q_value)
        q_loss2 = F.mse_loss(current_q2, target_q_value)
        
        self.q_optimizer1.zero_grad()
        q_loss1.backward()
        self.q_optimizer1.step()
        
        self.q_optimizer2.zero_grad()
        q_loss2.backward()
        self.q_optimizer2.step()
        
        # Update Actor Network
        new_action, log_prob = self.actor.sample(state)
        q1_new = self.q_network1(state, new_action)
        q2_new = self.q_network2(state, new_action)
        min_q = torch.min(q1_new, q2_new)
        
        actor_loss = ((self.alpha * log_prob) - min_q).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Soft update Target Networks
        for param, target_param in zip(self.q_network1.parameters(), self.target_q_network1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            
        for param, target_param in zip(self.q_network2.parameters(), self.target_q_network2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)