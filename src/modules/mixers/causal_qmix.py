import torch
import torch.nn as nn
from modules.causal.causal_graph_learner import CausalGraphLearner


class CausalQMixer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.n_agents = args.n_agents
        self.state_dim = int(args.state_shape)
        self.embed_dim = args.mixing_embed_dim

        # QMIX hypernetworks
        self.hyper_w1 = nn.Linear(self.state_dim, self.embed_dim * self.n_agents)
        self.hyper_b1 = nn.Linear(self.state_dim, self.embed_dim)

        self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        self.hyper_b_final = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1)
        )

        # Causal learner
        self.causal_learner = CausalGraphLearner(
            state_dim=self.state_dim,
            n_agents=self.n_agents,
            n_actions=args.n_actions
        )

    def forward(self, agent_qs, states, actions=None):
        """
        agent_qs:
        - [batch, time, n_agents]
        - [batch*time, n_agents]
        """

        if agent_qs.dim() == 3:
            bs, t, _ = agent_qs.shape

            agent_qs = agent_qs.reshape(bs * t, self.n_agents)
            states = states.reshape(bs * t, self.state_dim)

            if actions is not None:
                actions = actions.reshape(bs * t, self.n_agents, -1)

            restore_shape = True
        else:
            restore_shape = False

        # === CAUSAL WEIGHTS ===
        if actions is not None:
            causal_weights = self.causal_learner(states, actions)
        else:
            causal_weights = torch.ones(
                agent_qs.size(0), self.n_agents, device=agent_qs.device
            ) / self.n_agents

        weighted_qs = agent_qs * causal_weights

        # === QMIX MIXING ===
        w1 = torch.abs(self.hyper_w1(states))
        w1 = w1.view(-1, self.n_agents, self.embed_dim)

        b1 = self.hyper_b1(states).view(-1, 1, self.embed_dim)

        hidden = torch.relu(torch.bmm(weighted_qs.unsqueeze(1), w1) + b1)

        w_final = torch.abs(self.hyper_w_final(states))
        w_final = w_final.view(-1, self.embed_dim, 1)

        b_final = self.hyper_b_final(states).view(-1, 1)

        q_tot = torch.bmm(hidden, w_final).squeeze(-1) + b_final

        # ✅ Restore only if needed
        if restore_shape:
            q_tot = q_tot.view(bs, t)
            causal_weights = causal_weights.view(bs, t, self.n_agents)

        return q_tot, causal_weights

    def get_causal_loss(self, states, actions, rewards):
        """
        Supports:
        - [batch, time, ...]
        - [batch*time, ...]
        """

        if states.dim() == 3:
            bs, t, _ = states.shape

            states = states.reshape(bs * t, self.state_dim)
            actions = actions.reshape(bs * t, self.n_agents, -1)
            rewards = rewards.reshape(bs * t)

        causal_weights = self.causal_learner(states, actions)
        pred_reward = self.causal_learner.predict_reward(causal_weights)

        reward_loss = nn.functional.mse_loss(pred_reward, rewards)
        sparsity_loss = causal_weights.sum(dim=-1).mean()

        total_loss = reward_loss + 0.01 * sparsity_loss

        return total_loss, causal_weights