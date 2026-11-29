"""
train.py – PPO Training Script with GAT Encoder
=================================================
Trains the GATActorCritic model on the flight rescheduling MDP.
Logs reward convergence, saves best checkpoint.
"""

import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

# add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.graph_builder import load_and_build
from src.env_flight import FlightSchedulingEnv, NUM_ACTIONS
from src.model_gat_ppo import GATActorCritic, PPOTrainer

# ── config ───────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_EPISODES = 150
MAX_STEPS_PER_EP = 3
PPO_EPOCHS = 4
LR = 5e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
ENTROPY_COEF = 0.05
CHECKPOINT_DIR = os.path.join(ROOT, "outputs", "checkpoints")
PLOT_DIR = os.path.join(ROOT, "outputs", "plots")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def train():
    print(f"[Train] Device: {DEVICE}")
    print(f"[Train] Loading conflict graph …")
    graph = load_and_build()
    in_channels = graph.x.shape[1]
    print(f"[Train] Graph: {graph.num_nodes} nodes, {graph.edge_index.shape[1]} edges, "
          f"{in_channels} features")

    # ── model & trainer ──────────────────────────────────────────────────
    model = GATActorCritic(in_channels=in_channels, num_actions=NUM_ACTIONS,
                            hidden=64, heads=4).to(DEVICE)
    trainer = PPOTrainer(model, lr=LR, gamma=GAMMA, gae_lambda=GAE_LAMBDA,
                          clip_eps=CLIP_EPS, entropy_coef=ENTROPY_COEF)

    edge_index = graph.edge_index.to(DEVICE)

    # ── training loop ────────────────────────────────────────────────────
    env = FlightSchedulingEnv(graph, max_steps=MAX_STEPS_PER_EP)
    reward_history = []
    best_reward = -1e9
    training_log = []
    start_ep = 0

    best_ckpt = os.path.join(CHECKPOINT_DIR, "gat_ppo_best.pt")
    if os.path.exists(best_ckpt):
        try:
            model.load_state_dict(torch.load(best_ckpt, map_location=DEVICE, weights_only=True))
            print(f"[Train] Resumed weights from existing checkpoint: {best_ckpt}")
        except Exception as e:
            print(f"[Train] Could not load checkpoint: {e}")

    log_file = os.path.join(ROOT, "outputs", "training_log.json")
    if os.path.exists(log_file):
        try:
            with open(log_file) as f:
                training_log = json.load(f)
            reward_history = [entry["reward"] for entry in training_log]
            start_ep = len(training_log)
            if reward_history:
                best_reward = max(reward_history)
            print(f"[Train] Resuming from episode {start_ep}, previous best reward: {best_reward:+.2f}")
        except Exception as e:
            print(f"[Train] Could not load previous log: {e}")

    total_target_episodes = start_ep + NUM_EPISODES
    print(f"[Train] Training from episode {start_ep} to {total_target_episodes} ({NUM_EPISODES} additional episodes) …\n")
    t_start = time.perf_counter()

    for ep in range(start_ep, total_target_episodes):
        x_state = env.reset().to(DEVICE)
        mask = env.get_action_mask().to(DEVICE)
        rollout = {"states": [], "actions": [], "log_probs": [],
                   "rewards": [], "values": [], "dones": [], "masks": []}

        ep_reward = 0.0
        for step in range(MAX_STEPS_PER_EP):
            model.eval()
            with torch.no_grad():
                actions, log_probs, value, entropy = model.get_action(
                    x_state, edge_index, action_mask=mask
                )

            actions_np = actions.cpu().numpy()
            x_next, reward, done, info = env.step(actions_np)

            rollout["states"].append((x_state.clone(), edge_index))
            rollout["actions"].append(actions)
            rollout["log_probs"].append(log_probs)
            rollout["rewards"].append(reward)
            rollout["values"].append(value.item())
            rollout["dones"].append(float(done))
            rollout["masks"].append(mask.clone())

            ep_reward += reward
            x_state = x_next.to(DEVICE)
            mask = env.get_action_mask().to(DEVICE)

            if done:
                break

        # PPO update
        model.train()
        loss = trainer.update(rollout, n_epochs=PPO_EPOCHS)

        reward_history.append(float(ep_reward))
        training_log.append({
            "episode": int(ep),
            "reward": float(ep_reward),
            "loss": float(loss),
            "violations": int(info.get("violations", 0)),
            "total_delay": float(info.get("total_delay", 0)),
        })

        # save best
        if ep_reward > best_reward:
            best_reward = ep_reward
            torch.save(model.state_dict(),
                       os.path.join(CHECKPOINT_DIR, "gat_ppo_best.pt"))

        if ep % 20 == 0 or ep == total_target_episodes - 1:
            avg_r = np.mean(reward_history[-20:])
            print(f"  Episode {ep:4d}/{total_target_episodes}  reward={ep_reward:+.2f}  "
                  f"avg20={avg_r:+.2f}  loss={loss:.4f}  "
                  f"violations={info.get('violations',0)}  "
                  f"delay={info.get('total_delay',0):.0f}")

    elapsed = time.perf_counter() - t_start
    print(f"\n[Train] Training complete in {elapsed:.1f}s")
    print(f"[Train] Best reward: {best_reward:+.2f}")

    # ── save final checkpoint & log ──────────────────────────────────────
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "gat_ppo_final.pt"))

    with open(os.path.join(ROOT, "outputs", "training_log.json"), "w") as f:
        json.dump(training_log, f, indent=2)

    # ── plot reward convergence ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(reward_history, alpha=0.3, color="steelblue", label="Episode Reward")
    # moving average
    window = 20
    if len(reward_history) >= window:
        ma = np.convolve(reward_history, np.ones(window)/window, mode="valid")
        ax.plot(range(window-1, len(reward_history)), ma,
                color="darkblue", linewidth=2, label=f"Moving Avg ({window})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("GAT-PPO Reward Convergence")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "reward_convergence.png"), dpi=150)
    plt.close(fig)
    print(f"[Train] Reward curve saved to outputs/plots/reward_convergence.png")

    return model, reward_history


if __name__ == "__main__":
    train()
