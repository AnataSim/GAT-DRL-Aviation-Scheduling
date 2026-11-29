"""
model_gat_ppo.py – Multi-Head GAT Encoder + PPO Actor-Critic
==============================================================
Architecture:
  1. GATv2Conv encoder (2 layers, 4 attention heads) → node embeddings
  2. Actor (policy) head  → action logits per node
  3. Critic (value) head  → scalar value estimate
  4. PPO training with clipped surrogate objective, GAE, entropy bonus
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool

# ═══════════════════════════════════════════════════════════════════════════
# GAT Encoder
# ═══════════════════════════════════════════════════════════════════════════
class GATEncoder(nn.Module):
    """Multi-head GATv2 encoder producing per-node embeddings."""

    def __init__(self, in_channels, hidden_channels=64, out_channels=64,
                 heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = dropout

        # first layer
        self.convs.append(GATv2Conv(in_channels, hidden_channels, heads=heads,
                                     dropout=dropout, concat=True))
        self.norms.append(nn.LayerNorm(hidden_channels * heads))

        # middle layers
        for _ in range(num_layers - 2):
            self.convs.append(GATv2Conv(hidden_channels * heads, hidden_channels,
                                         heads=heads, dropout=dropout, concat=True))
            self.norms.append(nn.LayerNorm(hidden_channels * heads))

        # last layer (concat=False to get out_channels)
        self.convs.append(GATv2Conv(hidden_channels * heads, out_channels,
                                     heads=1, dropout=dropout, concat=False))
        self.norms.append(nn.LayerNorm(out_channels))

        self.embed_dim = out_channels

    def forward(self, x, edge_index, return_attention=False):
        """
        Returns
        -------
        h : [N, out_channels] node embeddings
        attn_weights : list of attention weight tensors (if return_attention=True)
        """
        attn_list = []
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if return_attention:
                x, (ei, aw) = conv(x, edge_index, return_attention_weights=True)
                attn_list.append(aw)
            else:
                x = conv(x, edge_index)
            x = norm(x)
            if i < len(self.convs) - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        if return_attention:
            return x, attn_list
        return x


# ═══════════════════════════════════════════════════════════════════════════
# Actor-Critic with GAT backbone
# ═══════════════════════════════════════════════════════════════════════════
class GATActorCritic(nn.Module):
    """
    PPO Actor-Critic using GAT encoder.
    - Actor: per-node action probabilities (6 actions)
    - Critic: graph-level value function
    """

    def __init__(self, in_channels, num_actions=6, hidden=64, heads=4):
        super().__init__()
        self.encoder = GATEncoder(in_channels, hidden_channels=hidden,
                                   out_channels=hidden, heads=heads)

        # Actor head (per-node)
        self.actor = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

        # Critic head (graph-level)
        self.critic = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        self.num_actions = num_actions

    def forward(self, x, edge_index, batch=None, action_mask=None, return_attention=False):
        """
        Parameters
        ----------
        x : [N, F] node features
        edge_index : [2, M] edges
        batch : [N] batch vector (for multi-graph batching)
        action_mask : [N, num_actions] boolean tensor
        return_attention : bool

        Returns
        -------
        action_logits : [N, num_actions]
        value : scalar (graph-level)
        attn_weights : optional
        """
        if return_attention:
            h, attn_weights = self.encoder(x, edge_index, return_attention=True)
        else:
            h = self.encoder(x, edge_index)
            attn_weights = None

        # actor: per-node action logits
        logits = self.actor(h)   # [N, num_actions]

        # Action masking
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)

        # critic: global value from mean-pooled embeddings
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        graph_emb = global_mean_pool(h, batch)  # [1, hidden]
        value = self.critic(graph_emb).squeeze(-1)  # scalar

        if return_attention:
            return logits, value, attn_weights
        return logits, value

    def get_action(self, x, edge_index, action_mask=None, deterministic=False):
        """Sample or pick greedy actions for all nodes."""
        logits, value = self.forward(x, edge_index, action_mask=action_mask)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        if deterministic:
            actions = probs.argmax(dim=-1)
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return actions, log_probs, value, entropy

    def evaluate_actions(self, x, edge_index, actions, action_mask=None):
        """Evaluate given actions (for PPO update)."""
        logits, value = self.forward(x, edge_index, action_mask=action_mask)
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, value, entropy


# ═══════════════════════════════════════════════════════════════════════════
# PPO Trainer
# ═══════════════════════════════════════════════════════════════════════════
class PPOTrainer:
    """Proximal Policy Optimization with clipped surrogate + GAE."""

    def __init__(self, model, lr=3e-4, gamma=0.99, gae_lambda=0.95,
                 clip_eps=0.2, entropy_coef=0.01, value_coef=0.5,
                 max_grad_norm=0.5):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm

    def compute_gae(self, rewards, values, dones):
        """Generalised Advantage Estimation."""
        advantages = []
        gae = 0.0
        values = values + [0.0]  # bootstrap value
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [a + v for a, v in zip(advantages, values[:-1])]
        return advantages, returns

    def update(self, rollout, n_epochs=4, batch_size=None):
        """
        PPO update from collected rollout.

        rollout : dict with keys:
          states    – list of (x, edge_index) tuples
          actions   – list of action tensors
          log_probs – list of log_prob tensors
          rewards   – list of floats
          values    – list of floats
          dones     – list of bools
        """
        advantages, returns = self.compute_gae(
            rollout["rewards"], rollout["values"], rollout["dones"]
        )

        # flatten across time steps
        total_loss_sum = 0.0
        n_updates = 0

        for epoch in range(n_epochs):
            for t in range(len(rollout["states"])):
                x, edge_index = rollout["states"][t]
                old_actions = rollout["actions"][t]
                old_log_probs = rollout["log_probs"][t]
                mask = rollout["masks"][t] if "masks" in rollout else None

                adv = torch.tensor(advantages[t], dtype=torch.float32, device=x.device)
                ret = torch.tensor(returns[t], dtype=torch.float32, device=x.device)

                # Normalise advantage
                adv = (adv - adv.mean()) / (adv.std() + 1e-8) if isinstance(adv, torch.Tensor) and adv.dim() > 0 else adv

                # evaluate current policy
                new_log_probs, value, entropy = self.model.evaluate_actions(
                    x, edge_index, old_actions, action_mask=mask
                )

                # PPO clipped surrogate
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2).mean()

                # value loss
                value_loss = F.mse_loss(value.view(-1), ret.view(-1))

                # entropy bonus
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss_sum += loss.item()
                n_updates += 1

        return total_loss_sum / max(n_updates, 1)
