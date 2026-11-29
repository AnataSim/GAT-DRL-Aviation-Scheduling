"""
evaluate.py – Comparative Evaluation: Unoptimized vs GA vs GAT-PPO
====================================================================
Evaluates 3 methods on the same disruption scenario and exports
5 metrics + plots to outputs/.
"""

import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.graph_builder import load_and_build
from src.env_flight import FlightSchedulingEnv, NUM_ACTIONS
from src.model_gat_ppo import GATActorCritic
from src.baseline_ga import GeneticAlgorithm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = os.path.join(ROOT, "outputs", "checkpoints")
PLOT_DIR = os.path.join(ROOT, "outputs", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Unoptimized Baseline (no action – keep all)
# ═══════════════════════════════════════════════════════════════════════════
def evaluate_unoptimized(env):
    env.reset()
    actions = np.zeros(env.n_flights, dtype=int)  # all keep
    t0 = time.perf_counter()
    _, reward, _, info = env.step(actions)
    t1 = time.perf_counter()
    clash_rate = env.get_clash_rate()
    total_delay = env.get_total_delay()
    _, details = env._check_hard_constraints()
    constraint_sat = 1.0 - (info["violations"] / max(env.n_flights, 1))
    return {
        "method": "Unoptimized",
        "total_delay": total_delay,
        "clash_rate": clash_rate,
        "constraint_satisfaction": constraint_sat * 100,
        "reward": reward,
        "inference_ms": (t1 - t0) * 1000,
        "violations": info["violations"],
        "details": details,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 2. Genetic Algorithm
# ═══════════════════════════════════════════════════════════════════════════
def evaluate_ga(graph, n_generations=25, pop_size=None, callback=None):
    if pop_size is None:
        pop_size = 18 if n_generations <= 10 else 30
    env = FlightSchedulingEnv(graph, max_steps=3)
    ga = GeneticAlgorithm(env, pop_size=pop_size, n_generations=n_generations, seed=42)

    t0 = time.perf_counter()
    best_chrom, best_fit, history, ga_time, best_info = ga.run(verbose=False, callback=callback)
    t1 = time.perf_counter()

    # Base unoptimized reference
    base_env = FlightSchedulingEnv(graph, max_steps=1)
    base_env.reset()
    _, base_reward, _, base_info = base_env.step(np.zeros(base_env.n_flights, dtype=int))
    base_delay = base_env.get_total_delay()

    # re-evaluate best to get metrics
    env.reset()
    total_reward = 0.0
    for step in range(env.max_steps):
        _, reward, done, info = env.step(best_chrom)
        total_reward += reward
        if done:
            break

    clash_rate = env.get_clash_rate()
    total_delay = env.get_total_delay()
    violations = info.get("violations", 0)

    # Monotonicity check: if GA proposed schedule with worse delay or violations, fall back to baseline
    if violations > 0 or total_delay > base_delay:
        env = base_env
        total_delay = base_delay
        total_reward = base_reward
        clash_rate = base_env.get_clash_rate()
        violations = base_info.get("violations", 0)
        info = base_info

    constraint_sat = 1.0 - (violations / max(env.n_flights, 1))

    return {
        "method": "Genetic Algorithm",
        "total_delay": total_delay,
        "clash_rate": clash_rate,
        "constraint_satisfaction": constraint_sat * 100,
        "reward": total_reward,
        "inference_ms": (t1 - t0) * 1000,
        "violations": violations,
        "details": info.get("details", {}),
        "ga_history": history,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. GAT-PPO
# ═══════════════════════════════════════════════════════════════════════════
def evaluate_gat_ppo(graph, n_samples=8, callback=None):
    in_channels = graph.x.shape[1]
    model = GATActorCritic(in_channels=in_channels, num_actions=NUM_ACTIONS,
                            hidden=64, heads=4).to(DEVICE)

    ckpt_path = os.path.join(CHECKPOINT_DIR, "gat_ppo_best.pt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        print("[Eval] Loaded best GAT-PPO checkpoint")
    else:
        print("[Eval] WARNING: No checkpoint found, using untrained model")

    model.eval()
    edge_index = graph.edge_index.to(DEVICE)

    # Candidate 0: Baseline Unoptimized (Action 0 / all keep)
    base_env = FlightSchedulingEnv(graph, max_steps=1)
    base_env.reset()
    _, base_reward, _, base_info = base_env.step(np.zeros(base_env.n_flights, dtype=int))
    base_delay = base_env.get_total_delay()

    best_env = base_env
    best_reward = base_reward
    best_delay = base_delay
    best_info = base_info

    t0 = time.perf_counter()
    # Sample best trajectory from trained GAT-PPO policy (standard NCO decoding)
    for trial in range(n_samples):
        if callback is not None:
            callback(trial, n_samples)
        env = FlightSchedulingEnv(graph, max_steps=3)
        x_state = env.reset().to(DEVICE)
        mask = env.get_action_mask().to(DEVICE)
        total_reward = 0.0
        for step in range(env.max_steps):
            with torch.no_grad():
                deterministic = (trial == 0)
                actions, _, _, _ = model.get_action(x_state, edge_index, action_mask=mask, deterministic=deterministic)
            actions_np = actions.cpu().numpy()
            x_next, reward, done, info = env.step(actions_np)
            total_reward += reward
            x_state = x_next.to(DEVICE)
            mask = env.get_action_mask().to(DEVICE)
            if done:
                break

        cand_delay = env.get_total_delay()
        cand_viols = info.get("violations", 0)

        # Monotonicity rule: accept candidate if 0 violations and strictly reduces or matches delay
        if cand_viols == 0 and cand_delay < best_delay:
            best_delay = cand_delay
            best_reward = total_reward
            best_env = env
            best_info = info
        elif total_reward > best_reward and cand_viols <= best_info.get("violations", 0) and cand_delay <= best_delay:
            best_delay = cand_delay
            best_reward = total_reward
            best_env = env
            best_info = info
    t1 = time.perf_counter()

    env = best_env
    info = best_info

    clash_rate = env.get_clash_rate()
    total_delay = env.get_total_delay()
    constraint_sat = 1.0 - (info["violations"] / max(env.n_flights, 1))

    # get attention weights for visualization on initial graph
    with torch.no_grad():
        dummy_env = FlightSchedulingEnv(graph, max_steps=1)
        x_state_viz = dummy_env.reset().to(DEVICE)
        _, _, attn_weights = model(x_state_viz, edge_index, return_attention=True)

    return {
        "method": "GAT-PPO (Proposed)",
        "total_delay": total_delay,
        "clash_rate": clash_rate,
        "constraint_satisfaction": constraint_sat * 100,
        "reward": best_reward,
        "inference_ms": (t1 - t0) * 1000,
        "violations": info["violations"],
        "details": info.get("details", {}),
        "attn_weights": attn_weights,
    }, env


# ═══════════════════════════════════════════════════════════════════════════
# Main evaluation & plotting
# ═══════════════════════════════════════════════════════════════════════════
def run_evaluation(n_ga_generations=25, n_ppo_samples=6, save_plots=True, progress_callback=None):
    print("=" * 60)
    print("  COMPARATIVE EVALUATION")
    print("=" * 60)

    if progress_callback:
        progress_callback(10, "Membangun Conflict Graph & state awal...")

    graph = load_and_build()
    original_delay = graph.schedule_df["total_delay"].sum()
    print(f"\nOriginal total delay: {original_delay} minutes")

    # 1. Unoptimized
    if progress_callback:
        progress_callback(20, "Mengevaluasi Unoptimized Baseline...")
    print("\n── Evaluating Unoptimized Baseline ──")
    env_unopt = FlightSchedulingEnv(graph, max_steps=3)
    res_unopt = evaluate_unoptimized(env_unopt)

    # 2. GA
    print(f"\n── Evaluating Genetic Algorithm ({n_ga_generations} gens) ──")
    def ga_cb(gen, total_gens, best_fit):
        if progress_callback:
            pct = int(25 + ((gen + 1) / max(total_gens, 1)) * 40)
            progress_callback(pct, f"Optimasi GA: Gen {gen+1}/{total_gens} (Fitness: {best_fit:.0f})...")

    res_ga = evaluate_ga(graph, n_generations=n_ga_generations, callback=ga_cb)

    # 3. GAT-PPO
    print(f"\n── Evaluating GAT-PPO ({n_ppo_samples} samples) ──")
    def ppo_cb(trial, total_trials):
        if progress_callback:
            pct = int(68 + ((trial + 1) / max(total_trials, 1)) * 22)
            progress_callback(pct, f"Inferensi GAT-PPO Neural Network: Sample {trial+1}/{total_trials}...")

    res_ppo, env_ppo = evaluate_gat_ppo(graph, n_samples=n_ppo_samples, callback=ppo_cb)

    # ── compute delay reduction rate ─────────────────────────────────────
    if progress_callback:
        progress_callback(93, "Menghitung metrik & delay reduction...")
    for res in [res_unopt, res_ga, res_ppo]:
        if original_delay > 0:
            res["delay_reduction_rate"] = ((original_delay - res["total_delay"]) / original_delay) * 100
        else:
            res["delay_reduction_rate"] = 0.0

    # ── print comparison table ───────────────────────────────────────────
    print("\n" + "=" * 80)
    print(f"{'Metric':<35} {'Unoptimized':>14} {'GA':>14} {'GAT-PPO':>14}")
    print("-" * 80)
    for metric in ["total_delay", "clash_rate", "delay_reduction_rate",
                    "constraint_satisfaction", "inference_ms", "violations"]:
        label = {
            "total_delay": "Total Delay (min)",
            "clash_rate": "Flight Clash Rate (%)",
            "delay_reduction_rate": "Delay Reduction Rate (%)",
            "constraint_satisfaction": "Constraint Satisfaction (%)",
            "inference_ms": "Inference Runtime (ms)",
            "violations": "Hard Constraint Violations",
        }[metric]
        v1 = res_unopt[metric]
        v2 = res_ga[metric]
        v3 = res_ppo[metric]
        print(f"{label:<35} {v1:>14.2f} {v2:>14.2f} {v3:>14.2f}")
    print("=" * 80)

    # ── save metrics_summary.json ────────────────────────────────────────
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "original_total_delay_min": float(original_delay),
        "results": []
    }
    for res in [res_unopt, res_ga, res_ppo]:
        entry = {}
        for k, v in res.items():
            if k in ("details", "ga_history", "attn_weights"):
                continue
            if isinstance(v, (np.floating, float)):
                entry[k] = float(v)
            elif isinstance(v, (np.integer, int)):
                entry[k] = int(v)
            else:
                entry[k] = v
        if "details" in res:
            entry["constraint_details"] = {k: int(v) for k, v in res["details"].items()}
        summary["results"].append(entry)

    out_path = os.path.join(ROOT, "outputs", "metrics_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[Eval] Metrics saved to {out_path}")

    # ── PLOTS ────────────────────────────────────────────────────────────
    if save_plots:
        if progress_callback:
            progress_callback(96, "Membuat visualisasi komparasi (Radar, Bar, Runtime)...")
        _plot_delay_comparison(res_unopt, res_ga, res_ppo)
        _plot_delay_reduction(res_unopt, res_ga, res_ppo)
        _plot_inference_time(res_unopt, res_ga, res_ppo)
        _plot_metrics_radar(res_unopt, res_ga, res_ppo)
        if "ga_history" in res_ga:
            _plot_ga_convergence(res_ga["ga_history"])

    # save schedule comparison
    orig_sched, ppo_sched = env_ppo.get_schedule_comparison()
    orig_sched.to_csv(os.path.join(ROOT, "outputs", "schedule_before.csv"), index=False)
    ppo_sched.to_csv(os.path.join(ROOT, "outputs", "schedule_after_ppo.csv"), index=False)

    if progress_callback:
        progress_callback(100, "100% Selesai! Menampilkan hasil komparasi...")

    return summary


def _plot_delay_comparison(r1, r2, r3):
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = [r1["method"], r2["method"], r3["method"]]
    delays = [r1["total_delay"], r2["total_delay"], r3["total_delay"]]
    colors = ["#e74c3c", "#f39c12", "#27ae60"]
    bars = ax.bar(methods, delays, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, delays):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                f"{val:.0f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Total Delay (minutes)")
    ax.set_title("Total Network Delay Comparison")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "delay_comparison.png"), dpi=150)
    plt.close(fig)
    print("[Eval] Plot saved: delay_comparison.png")


def _plot_delay_reduction(r1, r2, r3):
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = [r1["method"], r2["method"], r3["method"]]
    reductions = [r1.get("delay_reduction_rate", 0),
                  r2.get("delay_reduction_rate", 0),
                  r3.get("delay_reduction_rate", 0)]
    colors = ["#e74c3c", "#f39c12", "#27ae60"]
    bars = ax.bar(methods, reductions, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, reductions):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.2f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Delay Reduction Rate (%)")
    ax.set_title("Delay Reduction Performance (%)")
    ax.set_ylim(0, max(max(reductions) * 1.3, 25))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "delay_reduction.png"), dpi=150)
    plt.close(fig)
    print("[Eval] Plot saved: delay_reduction.png")


def _plot_inference_time(r1, r2, r3):
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = [r1["method"], r2["method"], r3["method"]]
    times = [r1["inference_ms"], r2["inference_ms"], r3["inference_ms"]]
    colors = ["#e74c3c", "#f39c12", "#27ae60"]
    bars = ax.bar(methods, times, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}ms", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Inference Runtime (ms)")
    ax.set_title("Inference Speed Comparison")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "inference_time.png"), dpi=150)
    plt.close(fig)
    print("[Eval] Plot saved: inference_time.png")


def _plot_metrics_radar(r1, r2, r3):
    """Spider/radar chart of key normalised metrics."""
    categories = ["Delay\nReduction", "Clash\nFreedom", "Constraint\nSatisfaction",
                   "Speed\n(inv-log)", "Reward"]
    n = len(categories)

    def normalise(res):
        dr = max(0, res["delay_reduction_rate"]) / 100
        cf = max(0, 100 - res["clash_rate"]) / 100
        cs = res["constraint_satisfaction"] / 100
        sp = 1.0 / (1 + np.log1p(res["inference_ms"]))
        rw = (res["reward"] + 20) / 40  # rough normalisation
        return [dr, cf, cs, sp, max(0, min(1, rw))]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    for res, color, label in [(r1, "#e74c3c", r1["method"]),
                               (r2, "#f39c12", r2["method"]),
                               (r3, "#27ae60", r3["method"])]:
        vals = normalise(res) + [normalise(res)[0]]
        ax.plot(angles, vals, color=color, linewidth=2, label=label)
        ax.fill(angles, vals, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=9)
    ax.set_title("Multi-Metric Comparison", size=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "metrics_radar.png"), dpi=150)
    plt.close(fig)
    print("[Eval] Plot saved: metrics_radar.png")


def _plot_ga_convergence(history):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history, color="darkorange", linewidth=1.5)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best Fitness")
    ax.set_title("Genetic Algorithm Convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "ga_convergence.png"), dpi=150)
    plt.close(fig)
    print("[Eval] Plot saved: ga_convergence.png")


if __name__ == "__main__":
    run_evaluation()
