import torch
import torch.nn as nn


class CausalGraphLearner(nn.Module):
    """
    Learns how much each agent causally contributed to the team reward.
    
    Input: Global state + all agents' actions (one-hot)
    Output: Causal weight for each agent [0, 1]
    """
    def __init__(self, state_dim, n_agents, n_actions, hidden_dim=64):
        super().__init__()
        self.n_agents = n_agents
        
        # Input: state + flattened actions
        input_dim = state_dim + (n_agents * n_actions)
        
        # Network to predict causal weights per agent
        self.weight_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_agents),  # One weight per agent
            nn.Sigmoid()  # Output in [0, 1]
        )
        
        # Aux network to predict reward from causal weights
        self.reward_predictor = nn.Sequential(
            nn.Linear(n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state, actions_onehot):
        """
        Args:
            state: [batch, state_dim]
            actions_onehot: [batch, n_agents, n_actions]
        
        Returns:
            causal_weights: [batch, n_agents] in [0, 1]
        """
        batch_size = state.size(0)
        
        # Flatten actions: [B, n, n_actions] -> [B, n*n_actions]
        actions_flat = actions_onehot.view(batch_size, -1)
        
        # Combine
        inputs = torch.cat([state, actions_flat], dim=-1)
        
        # Predict causal weights
        weights = self.weight_net(inputs)  # [B, n_agents]
        
        return weights
    
    def predict_reward(self, causal_weights):
        """Predict team reward from causal contributions"""
        return self.reward_predictor(causal_weights).squeeze(-1)
