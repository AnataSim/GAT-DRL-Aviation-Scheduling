"""
env_flight.py – MDP Environment for Flight Rescheduling
=========================================================
Markov Decision Process with:
  State  : PyG graph (node features updated each step)
  Action : Per-node discrete action (6 choices)
  Reward : Multi-objective (delay reduction, constraint satisfaction, swap penalty)
  Constraints: Hard constraints fully checked each step
"""

import os, copy, json
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")

# ── action space ─────────────────────────────────────────────────────────
# 0 = keep schedule, 1 = retime +15, 2 = retime +30, 3 = retime +60,
# 4 = aircraft swap, 5 = ground holding
NUM_ACTIONS = 6
ACTION_NAMES = ["keep", "fast_turnaround", "retime+15", "retime+30", "swap", "ground_hold"]
RETIME_MAP = {0: 0, 1: 0, 2: 15, 3: 30, 4: 0, 5: 20}

# Load airport config
_airport_cfg_path = os.path.join(PROC_DIR, "airport_config.json")
if os.path.exists(_airport_cfg_path):
    with open(_airport_cfg_path) as f:
        AIRPORTS = json.load(f)
else:
    AIRPORTS = {}

MIN_TURNAROUND = 35  # minutes


class FlightSchedulingEnv:
    """
    Gym-like environment for flight rescheduling using graph observations.
    """

    def __init__(self, graph_data, max_steps=3):
        """
        Parameters
        ----------
        graph_data : torch_geometric.data.Data  (from graph_builder)
        max_steps  : number of rescheduling rounds the agent gets
        """
        self.original_graph = graph_data
        self.max_steps = max_steps
        self.n_flights = graph_data.num_nodes
        self.action_dim = NUM_ACTIONS

        # Working copy of schedule
        self.schedule = None
        self.current_step = 0
        self.done = False

        # fleet & airport config
        fleet_cfg_path = os.path.join(PROC_DIR, "fleet_config.json")
        if os.path.exists(fleet_cfg_path):
            with open(fleet_cfg_path) as f:
                fcfg = json.load(f)
            self.fleet = fcfg["fleet"]
        else:
            self.fleet = []

    # ─── reset ───────────────────────────────────────────────────────────
    def reset(self):
        """Reset environment to the initial disrupted state."""
        self.schedule = self.original_graph.schedule_df.copy()
        self.retime_offsets = np.zeros(self.n_flights, dtype=int)
        self.current_step = 0
        self.done = False
        self._propagate_delays()
        return self._get_state()

    # ─── step ────────────────────────────────────────────────────────────
    def step(self, actions):
        """
        Parameters
        ----------
        actions : np.ndarray of shape [n_flights] with action indices 0-5

        Returns
        -------
        state, reward, done, info
        """
        assert len(actions) == self.n_flights
        swap_count = 0

        for i in range(self.n_flights):
            # Only reschedule affected / delayed flights
            is_affected = (self.schedule.loc[i, "total_delay"] > 0) or (self.schedule.loc[i, "primary_delay"] > 0)
            if not is_affected:
                continue

            act = actions[i]
            if act == 0:  # keep
                continue
            elif act == 1:  # fast turnaround / buffer compression (absorbs knock-on delay)
                cur_ta = self.schedule.at[i, "turnaround_time"]
                self.schedule.at[i, "turnaround_time"] = max(MIN_TURNAROUND, cur_ta - 15)
            elif act in (2, 3):  # retime
                delta = RETIME_MAP[act]
                self.retime_offsets[i] += delta
            elif act == 4:  # aircraft swap (2-way swap)
                swapped = self._do_swap(i)
                if swapped:
                    swap_count += 1
            elif act == 5:  # ground holding
                self.retime_offsets[i] += 20

        # propagate knock-on after actions
        self._propagate_delays()

        # check constraints
        violations, details = self._check_hard_constraints()

        # compute reward
        reward = self._compute_reward(swap_count, violations, details)

        self.current_step += 1
        self.done = (self.current_step >= self.max_steps)

        info = {
            "violations": violations,
            "details": details,
            "swap_count": swap_count,
            "total_delay": self.schedule["total_delay"].sum() if "total_delay" in self.schedule else 0,
        }

        return self._get_state(), reward, self.done, info

    # ─── internal helpers ────────────────────────────────────────────────
    def _get_state(self):
        """Rebuild node features from current schedule state."""
        df = self.schedule
        airport_list = sorted(set(df["origin"]) | set(df["destination"]))
        fleet_list = sorted(df["tail_number"].unique())
        t_min = df["scheduled_departure"].min()
        t_max = max(df["actual_arrival"].max(), df["scheduled_arrival"].max())
        delay_max = max((df["actual_departure"] - df["scheduled_departure"]).max(), 1)
        buf_max = max(df["buffer_minutes"].max(), 1) if "buffer_minutes" in df else 1
        pax_max = max(df["passengers"].max(), 1)

        features = []
        for _, row in df.iterrows():
            curr_delay = max(0, row["actual_departure"] - row["scheduled_departure"])
            f = [
                fleet_list.index(row["tail_number"]) / max(len(fleet_list)-1,1),
                airport_list.index(row["origin"]) / max(len(airport_list)-1,1),
                airport_list.index(row["destination"]) / max(len(airport_list)-1,1),
                (row["scheduled_departure"] - t_min) / max(t_max - t_min, 1),
                (row["scheduled_arrival"] - t_min) / max(t_max - t_min, 1),
                1.0 if row.get("primary_delay", 0) > 0 else 0.0,
                curr_delay / delay_max,
                row.get("buffer_minutes", 0) / buf_max,
                row["passengers"] / pax_max,
            ]
            features.append(f)

        x = torch.tensor(features, dtype=torch.float32)
        # keep same edge structure
        return x

    def _do_swap(self, flight_idx):
        """Try a valid 2-way aircraft swap with another flight departing from the same origin."""
        row = self.schedule.iloc[flight_idx]
        origin = row["origin"]
        sched_dep = row["scheduled_departure"]
        current_tail = row["tail_number"]
        cur_total_del = self.get_total_delay()

        # Find other flights departing from the same origin on different tails within +/- 60 min
        other_flights = self.schedule[
            (self.schedule["origin"] == origin) &
            (self.schedule["tail_number"] != current_tail) &
            (self.schedule["flight_id"] != row["flight_id"]) &
            (abs(self.schedule["scheduled_departure"] - sched_dep) <= 60)
        ].index.tolist()

        for cand_idx in other_flights[:2]:
            cand_tail = self.schedule.at[cand_idx, "tail_number"]
            # Tentatively perform mutual 2-way swap
            self.schedule.at[flight_idx, "tail_number"] = cand_tail
            self.schedule.at[cand_idx, "tail_number"] = current_tail
            self._propagate_delays()
            viols, _ = self._check_hard_constraints()
            new_del = self.get_total_delay()

            if viols == 0 and new_del < cur_total_del:
                return True
            else:
                # Revert swap if not strictly improving or violating constraints
                self.schedule.at[flight_idx, "tail_number"] = current_tail
                self.schedule.at[cand_idx, "tail_number"] = cand_tail

        self._propagate_delays()
        return False

    def _propagate_delays(self):
        """Re-propagate knock-on delays along fleet rotation after actions."""
        tails = self.schedule["tail_number"].values
        sched_deps = self.schedule["scheduled_departure"].values
        durations = self.schedule["flight_duration"].values
        prim_delays = self.schedule["primary_delay"].values
        turnarounds = self.schedule["turnaround_time"].values

        retime = getattr(self, "retime_offsets", None)
        if retime is None:
            retime = np.zeros(len(sched_deps), dtype=int)

        act_deps = np.zeros(len(sched_deps), dtype=float)
        act_arrs = np.zeros(len(sched_deps), dtype=float)

        unique_tails = np.unique(tails)
        for tail in unique_tails:
            idx = np.where(tails == tail)[0]
            if len(idx) == 0:
                continue
            idx = idx[np.argsort(sched_deps[idx])]
            for k in range(len(idx)):
                cur = idx[k]
                base_dep = sched_deps[cur] + prim_delays[cur] + retime[cur]
                if k == 0:
                    act_deps[cur] = base_dep
                else:
                    prev = idx[k-1]
                    earliest = act_arrs[prev] + turnarounds[prev]
                    act_deps[cur] = max(base_dep, earliest)
                act_arrs[cur] = act_deps[cur] + durations[cur]

        self.schedule["actual_departure"] = act_deps
        self.schedule["actual_arrival"] = act_arrs
        total_del = np.maximum(0, act_deps - sched_deps)
        self.schedule["total_delay"] = total_del
        self.schedule["knock_on_delay"] = np.maximum(0, total_del - prim_delays)

    def _check_hard_constraints(self):
        """Check all hard constraints. Returns (count_violations, details_dict)."""
        v = 0
        details = {"dual_assign": 0, "turnaround": 0, "gate_cap": 0, "curfew": 0}

        tails = self.schedule["tail_number"].values
        act_deps = self.schedule["actual_departure"].values
        act_arrs = self.schedule["actual_arrival"].values
        origins = self.schedule["origin"].values
        dests = self.schedule["destination"].values

        unique_tails = np.unique(tails)
        for tail in unique_tails:
            idx = np.where(tails == tail)[0]
            if len(idx) <= 1:
                continue
            idx = idx[np.argsort(act_deps[idx])]
            for i in range(len(idx)-1):
                f1, f2 = idx[i], idx[i+1]
                if act_arrs[f1] > act_deps[f2]:
                    details["dual_assign"] += 1
                    v += 1
                gap = act_deps[f2] - act_arrs[f1]
                if gap < MIN_TURNAROUND and dests[f1] == origins[f2]:
                    details["turnaround"] += 1
                    v += 1

        if AIRPORTS:
            for apt, cfg in AIRPORTS.items():
                cap = cfg["gates"]
                orig_mask = (origins == apt)
                dest_mask = (dests == apt)
                for h in range(5, 24):
                    h_start, h_end = h * 60, (h + 1) * 60
                    at_gate = (np.sum(orig_mask & (act_deps >= h_start) & (act_deps < h_end)) +
                               np.sum(dest_mask & (act_arrs >= h_start) & (act_arrs < h_end)))
                    if at_gate > cap:
                        excess = at_gate - cap
                        details["gate_cap"] += int(excess)
                        v += int(excess)

                cs, ce = cfg["curfew_start"]*60, cfg["curfew_end"]*60
                if cs > ce:
                    curfew_viol = (np.sum(orig_mask & ((act_deps >= cs) | (act_deps < ce))) +
                                   np.sum(dest_mask & ((act_arrs >= cs) | (act_arrs < ce))))
                else:
                    curfew_viol = (np.sum(orig_mask & (act_deps >= cs) & (act_deps < ce)) +
                                   np.sum(dest_mask & (act_arrs >= cs) & (act_arrs < ce)))
                details["curfew"] += int(curfew_viol)
                v += int(curfew_viol)

        return v, details

    def _compute_reward(self, swap_count, violations, details):
        """Multi-objective reward function as per paper (normalized for stable RL)."""
        df = self.schedule
        total_delay = df["total_delay"].sum()
        knock_on_sum = df["knock_on_delay"].sum() if "knock_on_delay" in df else 0
        original_delay = self.original_graph.schedule_df["total_delay"].sum() \
            if "total_delay" in self.original_graph.schedule_df else 1

        # Delay reduction reward (positive when delay drops)
        delay_reduced = original_delay - total_delay
        r_delay = (delay_reduced / max(original_delay, 1)) * 2.0

        # Negative penalty proportional to total accumulated knock-on delay
        r_knock_on = -(knock_on_sum / max(original_delay, 1)) * 1.5

        # Hard constraint penalty (heavy)
        r_violations = -2.0 * violations

        # Aircraft swapping penalty (very mild)
        r_swap = -0.02 * swap_count

        # Recovery bonus: positive ONLY if schedule actually recovered without conflicts
        clashes = details.get("dual_assign", 0)
        r_bonus = 1.5 if (clashes == 0 and violations == 0 and delay_reduced > 50) else 0.0

        reward = r_delay + r_knock_on + r_violations + r_swap + r_bonus
        return float(reward)

    def get_action_mask(self):
        """Return boolean mask [N, NUM_ACTIONS] where True means action is valid."""
        mask = torch.zeros((self.n_flights, NUM_ACTIONS), dtype=torch.bool)
        for i in range(self.n_flights):
            is_affected = (self.schedule.loc[i, "total_delay"] > 0) or (self.schedule.loc[i, "primary_delay"] > 0)
            if not is_affected:
                mask[i, 0] = True  # only keep
            else:
                mask[i, :] = True  # all actions available
        return mask

    def get_schedule_comparison(self):
        """Return original vs current schedule for visualization."""
        orig = self.original_graph.schedule_df.copy()
        curr = self.schedule.copy()
        return orig, curr

    def get_clash_rate(self):
        """Compute flight clash rate (%)."""
        v, details = self._check_hard_constraints()
        clashes = details["dual_assign"]
        return (clashes / max(self.n_flights, 1)) * 100.0

    def get_total_delay(self):
        return self.schedule["total_delay"].sum()
