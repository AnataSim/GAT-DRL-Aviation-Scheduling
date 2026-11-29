"""
data_ingestion.py – Hybrid Real-Time Data Ingestion
=====================================================
Fetches live flight data from OpenSky Network REST API with graceful fallback
to realistic synthetic schedule generation. Includes operational enrichment
(fleet inventory, turnaround times, gate/runway capacity, curfews, passenger
counts) and a disruption injector for primary delay simulation.
"""

import os, json, time, random, datetime as dt
import numpy as np
import pandas as pd
import requests

# ── paths ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROC_DIR, exist_ok=True)

# ── airport / fleet config ───────────────────────────────────────────────
AIRPORTS = {
    "CGK": {"name": "Soekarno-Hatta", "lat": -6.125, "lon": 106.655,
            "gates": 42, "runway_slots_per_hour": 36, "curfew_start": 23, "curfew_end": 5},
    "SUB": {"name": "Juanda", "lat": -7.380, "lon": 112.787,
            "gates": 18, "runway_slots_per_hour": 24, "curfew_start": 23, "curfew_end": 5},
    "DPS": {"name": "Ngurah Rai", "lat": -8.748, "lon": 115.167,
            "gates": 20, "runway_slots_per_hour": 20, "curfew_start": 0, "curfew_end": 4},
    "UPG": {"name": "Sultan Hasanuddin", "lat": -5.061, "lon": 119.554,
            "gates": 12, "runway_slots_per_hour": 16, "curfew_start": 23, "curfew_end": 5},
    "JOG": {"name": "Yogyakarta", "lat": -7.788, "lon": 110.432,
            "gates": 10, "runway_slots_per_hour": 14, "curfew_start": 22, "curfew_end": 6},
    "BPN": {"name": "Sepinggan", "lat": -1.268, "lon": 116.894,
            "gates": 10, "runway_slots_per_hour": 14, "curfew_start": 23, "curfew_end": 5},
    "PLM": {"name": "Sultan M. Badaruddin II", "lat": -2.898, "lon": 104.700,
            "gates": 8, "runway_slots_per_hour": 12, "curfew_start": 22, "curfew_end": 6},
    "KNO": {"name": "Kualanamu", "lat": 3.642, "lon": 98.885,
            "gates": 14, "runway_slots_per_hour": 18, "curfew_start": 23, "curfew_end": 5},
}

FLEET = [f"PK-{chr(65+i//26)}{chr(65+i%26)}{j}"
         for i in range(5) for j in range(3)]  # 15 tail numbers

AIRCRAFT_CAPACITY = {t: random.choice([150, 180, 189, 215, 230]) for t in FLEET}

ROUTES = [
    ("CGK", "SUB"), ("SUB", "CGK"), ("CGK", "DPS"), ("DPS", "CGK"),
    ("CGK", "UPG"), ("UPG", "CGK"), ("CGK", "JOG"), ("JOG", "CGK"),
    ("CGK", "BPN"), ("BPN", "CGK"), ("CGK", "PLM"), ("PLM", "CGK"),
    ("CGK", "KNO"), ("KNO", "CGK"), ("SUB", "DPS"), ("DPS", "SUB"),
    ("SUB", "UPG"), ("UPG", "SUB"), ("SUB", "BPN"), ("BPN", "SUB"),
    ("DPS", "UPG"), ("UPG", "DPS"), ("JOG", "DPS"), ("DPS", "JOG"),
]

MIN_TURNAROUND = 35   # minutes
MAX_TURNAROUND = 55

# flight duration lookup (minutes) – approximate
def _flight_duration(orig, dest):
    a = AIRPORTS[orig]; b = AIRPORTS[dest]
    dist_deg = ((a["lat"]-b["lat"])**2 + (a["lon"]-b["lon"])**2)**0.5
    return max(55, int(dist_deg * 15 + random.gauss(0, 5)))


# ═══════════════════════════════════════════════════════════════════════════
# 1.  OpenSky API fetch (with caching & rate-limit fallback)
# ═══════════════════════════════════════════════════════════════════════════
def fetch_opensky(bbox=None, cache_hours=1):
    """Try OpenSky /states/all; returns DataFrame or None on failure."""
    cache_file = os.path.join(RAW_DIR, "opensky_cache.json")

    # check cache freshness
    if os.path.exists(cache_file):
        age_s = time.time() - os.path.getmtime(cache_file)
        if age_s < cache_hours * 3600:
            with open(cache_file) as f:
                data = json.load(f)
            print(f"[OpenSky] Using cached data ({len(data)} states, {age_s/60:.0f}m old)")
            return _opensky_to_df(data)

    # bounding box: Indonesia + SE-Asia
    if bbox is None:
        bbox = {"lamin": -11, "lamax": 6, "lomin": 95, "lomax": 141}
    url = "https://opensky-network.org/api/states/all"
    try:
        print("[OpenSky] Fetching live data …")
        resp = requests.get(url, params=bbox, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        states = payload.get("states", [])
        if states:
            with open(cache_file, "w") as f:
                json.dump(states, f)
            print(f"[OpenSky] Got {len(states)} live aircraft states")
            return _opensky_to_df(states)
        else:
            print("[OpenSky] Empty response, falling back")
            return None
    except Exception as e:
        print(f"[OpenSky] API error: {e} → fallback to synthetic data")
        return None


def _opensky_to_df(states):
    cols = ["icao24","callsign","origin_country","time_position","last_contact",
            "longitude","latitude","baro_altitude","on_ground","velocity",
            "true_track","vertical_rate","sensors","geo_altitude","squawk",
            "spi","position_source"]
    rows = []
    for s in states:
        row = dict(zip(cols, s[:len(cols)]))
        rows.append(row)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# 2.  Synthetic schedule generator (graceful fallback)
# ═══════════════════════════════════════════════════════════════════════════
def generate_synthetic_schedule(n_legs=60, seed=42):
    """Create realistic daily flight schedule with n_legs legs."""
    rng = np.random.RandomState(seed)
    random.seed(seed)

    records = []
    fleet_next_available = {t: 5*60 for t in FLEET}  # all available from 05:00
    fleet_location = {t: rng.choice(list(AIRPORTS.keys())) for t in FLEET}

    flight_id = 0
    while flight_id < n_legs:
        tail = FLEET[flight_id % len(FLEET)]
        loc = fleet_location[tail]

        # pick destination (preferring hub CGK/SUB)
        possible_dests = [d for (o,d) in ROUTES if o == loc]
        if not possible_dests:
            possible_dests = [a for a in AIRPORTS if a != loc]
        dest = rng.choice(possible_dests)

        earliest = fleet_next_available[tail]
        # respect curfew at origin
        curfew_s = AIRPORTS[loc]["curfew_start"] * 60
        curfew_e = AIRPORTS[loc]["curfew_end"] * 60
        dep_time = max(earliest, curfew_e) if earliest < curfew_e else earliest
        if dep_time >= curfew_s and curfew_s > curfew_e:
            dep_time = curfew_e + 24*60  # skip to next day – cap
            if dep_time > 23*60:
                flight_id += 1
                continue

        if dep_time > 22*60:          # stop scheduling after 22:00
            flight_id += 1
            continue

        dur = _flight_duration(loc, dest)
        arr_time = dep_time + dur
        turnaround = rng.randint(MIN_TURNAROUND, MAX_TURNAROUND+1)
        pax = int(AIRCRAFT_CAPACITY[tail] * rng.uniform(0.55, 0.98))

        records.append({
            "flight_id": flight_id,
            "callsign": f"GA{100+flight_id}",
            "tail_number": tail,
            "origin": loc,
            "destination": dest,
            "scheduled_departure": dep_time,   # minutes from midnight
            "scheduled_arrival": arr_time,
            "flight_duration": dur,
            "turnaround_time": turnaround,
            "passengers": pax,
            "aircraft_capacity": AIRCRAFT_CAPACITY[tail],
            "primary_delay": 0,
            "actual_departure": dep_time,
            "actual_arrival": arr_time,
            "status": "on_time",
        })

        fleet_next_available[tail] = arr_time + turnaround
        fleet_location[tail] = dest
        flight_id += 1

    df = pd.DataFrame(records)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 3.  Operational Enrichment
# ═══════════════════════════════════════════════════════════════════════════
def enrich_schedule(df):
    """Add gate assignments, runway slot checks, buffer metrics."""
    df = df.copy()

    # gate assignment (simple round-robin per airport per hour)
    df["gate_number"] = 0
    for apt in AIRPORTS:
        mask = df["origin"] == apt
        n_gates = AIRPORTS[apt]["gates"]
        df.loc[mask, "gate_number"] = np.arange(mask.sum()) % n_gates + 1

    # runway slot utilisation flag
    df["runway_slot_ok"] = True
    for apt in AIRPORTS:
        cap = AIRPORTS[apt]["runway_slots_per_hour"]
        dep_mask = df["origin"] == apt
        arr_mask = df["destination"] == apt
        for h in range(5, 24):
            dep_in_hour = dep_mask & (df["scheduled_departure"] >= h*60) & (df["scheduled_departure"] < (h+1)*60)
            arr_in_hour = arr_mask & (df["scheduled_arrival"] >= h*60) & (df["scheduled_arrival"] < (h+1)*60)
            total = dep_in_hour.sum() + arr_in_hour.sum()
            if total > cap:
                df.loc[dep_in_hour | arr_in_hour, "runway_slot_ok"] = False

    # turnaround buffer (minutes of slack before next scheduled departure of same tail)
    df = df.sort_values(["tail_number", "scheduled_departure"]).reset_index(drop=True)
    df["buffer_minutes"] = 0.0
    for tail in df["tail_number"].unique():
        idx = df[df["tail_number"] == tail].index
        for i in range(len(idx)-1):
            cur = idx[i]; nxt = idx[i+1]
            buf = df.loc[nxt, "scheduled_departure"] - df.loc[cur, "scheduled_arrival"] - df.loc[cur, "turnaround_time"]
            df.loc[cur, "buffer_minutes"] = max(0, buf)

    return df


# ═══════════════════════════════════════════════════════════════════════════
# 4.  Disruption Injector
# ═══════════════════════════════════════════════════════════════════════════
def inject_disruptions(df, n_primary=6, delay_range=(30, 120), seed=99):
    """Inject primary delays on key flights and propagate knock-on delays."""
    rng = np.random.RandomState(seed)
    df = df.copy()
    df["primary_delay"] = 0
    df["knock_on_delay"] = 0
    df["status"] = "on_time"

    # pick flights to disrupt (prefer busy hub departures)
    hub_flights = df[df["origin"].isin(["CGK", "SUB"])].index.tolist()
    if len(hub_flights) < n_primary:
        hub_flights = df.index.tolist()
    targets = rng.choice(hub_flights, size=min(n_primary, len(hub_flights)), replace=False)

    for idx in targets:
        delay = int(rng.randint(delay_range[0], delay_range[1]+1))
        df.loc[idx, "primary_delay"] = delay
        df.loc[idx, "actual_departure"] = df.loc[idx, "scheduled_departure"] + delay
        df.loc[idx, "actual_arrival"] = df.loc[idx, "scheduled_arrival"] + delay
        df.loc[idx, "status"] = "primary_delay"

    # propagate knock-on delays along fleet rotation
    df = df.sort_values(["tail_number", "scheduled_departure"]).reset_index(drop=True)
    for tail in df["tail_number"].unique():
        sub = df[df["tail_number"] == tail].index.tolist()
        for i in range(1, len(sub)):
            prev, cur = sub[i-1], sub[i]
            prev_arr = df.loc[prev, "actual_arrival"]
            prev_turn = df.loc[prev, "turnaround_time"]
            earliest_dep = prev_arr + prev_turn
            sched_dep = df.loc[cur, "scheduled_departure"]
            if earliest_dep > sched_dep:
                knock = earliest_dep - sched_dep
                total = knock + df.loc[cur, "primary_delay"]
                df.loc[cur, "knock_on_delay"] = knock
                df.loc[cur, "actual_departure"] = sched_dep + total
                df.loc[cur, "actual_arrival"] = df.loc[cur, "scheduled_arrival"] + total
                if df.loc[cur, "status"] == "on_time":
                    df.loc[cur, "status"] = "knock_on_delay"
                else:
                    df.loc[cur, "status"] = "primary+knock_on"

    df["total_delay"] = df["primary_delay"] + df["knock_on_delay"]
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 5.  Main pipeline
# ═══════════════════════════════════════════════════════════════════════════
def run_ingestion(n_legs=60, n_disruptions=6, seed=42):
    """Full ingestion pipeline. Returns enriched & disrupted DataFrame."""
    # Try live data first
    live_df = fetch_opensky()
    if live_df is not None:
        live_df.to_csv(os.path.join(RAW_DIR, "opensky_live.csv"), index=False)
        print(f"[Ingestion] Saved {len(live_df)} live states to raw/opensky_live.csv")

    # Always use synthetic schedule (live data = states, not schedules)
    print(f"[Ingestion] Generating synthetic schedule: {n_legs} legs …")
    df = generate_synthetic_schedule(n_legs=n_legs, seed=seed)
    df.to_csv(os.path.join(RAW_DIR, "synthetic_schedule_raw.csv"), index=False)

    df = enrich_schedule(df)
    df.to_csv(os.path.join(PROC_DIR, "enriched_schedule.csv"), index=False)
    print(f"[Ingestion] Enriched schedule saved ({len(df)} legs)")

    df_disrupted = inject_disruptions(df, n_primary=n_disruptions, seed=seed+1)
    df_disrupted.to_csv(os.path.join(PROC_DIR, "disrupted_schedule.csv"), index=False)
    n_delayed = (df_disrupted["total_delay"] > 0).sum()
    total_delay = df_disrupted["total_delay"].sum()
    print(f"[Ingestion] Disruptions injected: {n_delayed} flights delayed, "
          f"total delay = {total_delay} min")

    # save airport config
    with open(os.path.join(PROC_DIR, "airport_config.json"), "w") as f:
        json.dump(AIRPORTS, f, indent=2)
    with open(os.path.join(PROC_DIR, "fleet_config.json"), "w") as f:
        json.dump({"fleet": FLEET, "capacity": AIRCRAFT_CAPACITY}, f, indent=2)

    return df_disrupted


if __name__ == "__main__":
    df = run_ingestion(n_legs=60, n_disruptions=6, seed=42)
    print("\n── Schedule Summary ──")
    print(df[["flight_id","callsign","tail_number","origin","destination",
              "scheduled_departure","actual_departure","total_delay","status"]].to_string(index=False))
    print(f"\nTotal flights: {len(df)}")
    print(f"Delayed flights: {(df['total_delay']>0).sum()}")
    print(f"Total delay minutes: {df['total_delay'].sum()}")
