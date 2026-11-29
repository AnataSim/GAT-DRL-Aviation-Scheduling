"""
app.py – Streamlit Interactive Dashboard for GAT-DRL Flight Rescheduling
=========================================================================
Displays data status, metric comparisons, graph visualizations,
reward convergence, and schedule before/after tables.
"""

import os, json, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st
import networkx as nx
import torch
import plotly.graph_objects as go

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.data_ingestion import run_ingestion, AIRPORTS
from src.graph_builder import load_and_build, build_conflict_graph
from src.env_flight import FlightSchedulingEnv, NUM_ACTIONS, ACTION_NAMES
from src.model_gat_ppo import GATActorCritic
from src.evaluate import run_evaluation
from src.animation import (
    render_metric_scramble,
    render_comparative_count_up,
    render_all_graph_animations
)

PROC_DIR = os.path.join(ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(ROOT, "outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")

st.set_page_config(
    page_title="✈️ GAT-DRL Flight Rescheduling",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "Get Help": "https://github.com/AnataSim/GAT-DRL-Aviation-Scheduling",
        "Report a bug": "https://github.com/AnataSim/GAT-DRL-Aviation-Scheduling/issues",
        "About": """### ✈️ GAT-DRL Flight Rescheduling Dashboard
**Deep Reinforcement Learning + Graph Attention Networks (GAT-PPO)** for dynamic flight disruption recovery and delay propagation mitigation.

- **GitHub Repository:** [AnataSim/GAT-DRL-Aviation-Scheduling](https://github.com/AnataSim/GAT-DRL-Aviation-Scheduling)
- **Author:** AnataSim
- **Tech Stack:** PyTorch Geometric, Stable-Baselines3, Streamlit, Plotly, NetworkX
"""
    }
)

# Custom Mobile-Responsive CSS & GitHub Header Link
st.markdown("""
<style>
/* =====================================================================
   RESPONSIVE MOBILE-FIRST & DESKTOP STYLING FOR GAT-DRL AVIATION DASHBOARD
   ===================================================================== */

/* Global container constraints to prevent mobile overflow */
html, body, [data-testid="stAppViewContainer"] {
    overflow-x: hidden !important;
    max-width: 100vw !important;
}

/* Eliminate giant empty gap above dashboard title on Desktop & Mobile */
header[data-testid="stHeader"] {
    height: 2.2rem !important;
    background: transparent !important;
}
.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
}
h1, [data-testid="stTitle"] {
    margin-top: -0.6rem !important;
    padding-top: 0 !important;
}

/* TOP LOADING HORIZONTAL PROGRESS BAR (Left-to-Right Initial Progress) */
#top-progress-bar {
    position: fixed;
    top: 0;
    left: 0;
    height: 3.5px;
    width: 0%;
    background: linear-gradient(90deg, #38bdf8, #2563eb, #6366f1);
    box-shadow: 0 0 12px rgba(56, 189, 248, 0.9), 0 0 4px #38bdf8;
    z-index: 99999999;
    pointer-events: none;
    border-radius: 0 2px 2px 0;
    animation: topProgressAnim 1.5s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}
@keyframes topProgressAnim {
    0% { width: 0%; opacity: 1; }
    35% { width: 55%; opacity: 1; }
    70% { width: 88%; opacity: 1; }
    92% { width: 100%; opacity: 1; }
    100% { width: 100%; opacity: 0; }
}

/* Floating / Top-Right GitHub Quick Access Button */
.github-corner-btn {
    position: fixed;
    top: 0.62rem;
    right: 3.6rem;
    z-index: 99999;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 14px;
    background: linear-gradient(135deg, #1e293b, #0f172a);
    color: #f8fafc !important;
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 600;
    text-decoration: none !important;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4);
    transition: all 0.22s ease-in-out;
    backdrop-filter: blur(8px);
}
.github-corner-btn:hover {
    background: linear-gradient(135deg, #334155, #1e293b);
    border-color: #38bdf8;
    color: #38bdf8 !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(56, 189, 248, 0.28);
}
.github-corner-btn svg {
    fill: currentColor;
    transition: transform 0.2s ease;
}
.github-corner-btn:hover svg {
    transform: scale(1.1);
}

/* Metric card styling for clarity & smooth hover */
[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.45);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 10px 14px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15);
    transition: transform 0.2s ease, border-color 0.2s ease;
}
[data-testid="stMetric"]:hover {
    border-color: rgba(56, 189, 248, 0.3);
}

/* Responsive Breakpoint for Tablets & Mobile Devices (< 768px) */
@media screen and (max-width: 768px) {
    /* Optimize block container padding for narrow screens */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }
    
    /* Top GitHub button adaptation on phone */
    .github-corner-btn {
        top: 0.55rem;
        right: 3.1rem;
        padding: 5px 10px;
        font-size: 0.74rem;
    }
    .github-corner-btn .github-star-text {
        display: none;
    }

    /* Wrap columns cleanly into responsive cards instead of squishing */
    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 8px !important;
    }
    
    /* Metric and control columns wrap gracefully */
    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        flex: 1 1 calc(50% - 8px) !important;
        min-width: 140px !important;
        max-width: 100% !important;
    }

    /* Header text responsive scaling */
    h1 {
        font-size: 1.45rem !important;
        line-height: 1.25 !important;
    }
    h2, [data-testid="stHeader"] {
        font-size: 1.2rem !important;
    }
    h3, [data-testid="stSubheader"] {
        font-size: 1.05rem !important;
    }

    /* Metric numbers & label sizing */
    [data-testid="stMetricValue"] {
        font-size: 1.3rem !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        white-space: normal !important;
        word-break: break-word !important;
    }

    /* Smooth swipeable tabs on touchscreens */
    [data-testid="stTabs"] [role="tablist"] {
        display: flex !important;
        overflow-x: auto !important;
        flex-wrap: nowrap !important;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
        gap: 6px !important;
        padding-bottom: 6px !important;
    }
    [data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {
        display: none;
    }
    [data-testid="stTabs"] button[role="tab"] {
        flex-shrink: 0 !important;
        white-space: nowrap !important;
        font-size: 0.8rem !important;
        padding: 6px 12px !important;
    }

    /* Plotly charts fit screen without horizontal overflow */
    .js-plotly-plot, .plot-container {
        max-width: 100% !important;
        width: 100% !important;
    }
    
    /* Tables touch scroll */
    [data-testid="stDataFrame"] {
        width: 100% !important;
        overflow-x: auto !important;
        -webkit-overflow-scrolling: touch;
    }
}

/* Extra small mobile screens (< 480px) */
@media screen and (max-width: 480px) {
    .block-container {
        padding-left: 0.5rem !important;
        padding-right: 0.5rem !important;
    }
    
    /* Single card stack for very small screens if needed */
    [data-testid="stSelectbox"], [data-testid="stSlider"] {
        width: 100% !important;
    }
}
</style>

<!-- Top Horizontal Loading Progress Bar -->
<div id="top-progress-bar"></div>

<!-- Top Right GitHub Access Link -->
<a href="https://github.com/AnataSim/GAT-DRL-Aviation-Scheduling" target="_blank" rel="noopener noreferrer" class="github-corner-btn" title="View Source on GitHub">
    <svg height="16" width="16" viewBox="0 0 16 16">
        <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/>
    </svg>
    <span>GitHub</span>
    <span class="github-star-text" style="color: #38bdf8; font-size: 0.75rem; background: rgba(56, 189, 248, 0.15); padding: 1px 6px; border-radius: 6px;">Repo</span>
</a>
""", unsafe_allow_html=True)

# Tailwind CSS Ready for Custom Animations
st.markdown('<script src="https://cdn.tailwindcss.com"></script>', unsafe_allow_html=True)

# Sidebar
st.sidebar.markdown("""
<div style="background: linear-gradient(135deg, #1e293b, #0f172a); padding: 14px 16px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.08); margin-bottom: 14px;">
    <div style="font-weight: 700; color: #38bdf8; font-size: 1.1rem; display: flex; align-items: center; gap: 8px;">
        ✈️ Control Center
    </div>
    <div style="color: #94a3b8; font-size: 0.8rem; margin-top: 3px;">
        GAT-DRL Aviation Rescheduling
    </div>
</div>
""", unsafe_allow_html=True)

# 1. Konfigurasi Mesin Evaluasi (Collapsible Settings, no clutter)
with st.sidebar.expander("⚙️ Pengaturan Evaluasi Real-Time", expanded=False):
    auto_eval = st.toggle(
        "⚡ Auto-Evaluasi saat Reload",
        value=True,
        help="Otomatis mengevaluasi komparasi (Unoptimized vs GA vs GAT-PPO) setiap kali data baru dibuat atau di-fetch."
    )
    eval_speed_choice = st.select_slider(
        "Kecepatan Komparasi GA:",
        options=["⚡ Cepat (6s)", "⚖️ Standar (15s)", "🔬 Mendalam (50s)"],
        value="⚡ Cepat (6s)",
        help="• Cepat: 5 gen GA (responsif untuk real-time)\n• Standar: 10 gen GA\n• Mendalam: 25 gen GA (benchmark penuh)"
    )
    if "Cepat" in eval_speed_choice:
        eval_ga_gen = 5
        eval_ppo_samples = 4
    elif "Standar" in eval_speed_choice:
        eval_ga_gen = 10
        eval_ppo_samples = 6
    else:
        eval_ga_gen = 25
        eval_ppo_samples = 8

    st.markdown("""
    <div style="background: rgba(15, 23, 42, 0.6); padding: 8px 10px; border-radius: 6px; font-size: 0.75rem; color: #94a3b8; margin-top: 6px; line-height: 1.4;">
        🤖 <b>Model:</b> GATv2 + PPO Actor-Critic<br>
        ⚡ <b>Inference:</b> ~700–900 ms<br>
        🔒 <b>Action Masking:</b> Active
    </div>
    """, unsafe_allow_html=True)

# 2. Mode Input Data (Tabs) - Default: 📡 Live OpenSky
st.sidebar.markdown("<p style='font-size:0.82rem; font-weight:600; color:#cbd5e1; margin-bottom:4px; text-transform:uppercase; letter-spacing:0.5px;'>Pilih Sumber Data & Skenario:</p>", unsafe_allow_html=True)
tab_live, tab_sim = st.sidebar.tabs(["📡 Live OpenSky", "🌪️ Simulasi Disrupsi"])

with tab_live:
    # Fitur: Tombol Ambil Data Live OpenSky
    # Deskripsi: Mengambil streaming live transponder penerbangan komersial ADS-B
    # Sumber Data: OpenSky Network REST API (wilayah udara FIR Jakarta WIIF & FIR Makassar WAAF)
    # Output: Menghasilkan 60 leg jadwal aktif dengan disrupsi real-time dan evaluasi otomatis
    st.caption("Menghubungkan langsung ke OpenSky Network REST API via transponder ADS-B.")
    st.info("🛰️ **Wilayah Udara:** FIR Jakarta & Makassar (100–350 pesawat)")
    btn_fetch = st.button("📡 Ambil Data Live OpenSky", use_container_width=True, type="primary")
    fetch_slot = st.empty()

with tab_sim:
    st.caption("Generate skenario gangguan dengan propagasi knock-on delay pada rotasi armada.")
    n_disruptions = st.slider("Jumlah Penerbangan Terdisrupsi:", 2, 12, 6, help="Jumlah leg penerbangan yang terkena primary delay awal.")
    
    if "sim_seed" not in st.session_state:
        st.session_state.sim_seed = 42

    c_s1, c_s2 = st.columns([1.6, 1])
    with c_s1:
        seed = st.number_input("Random Seed:", value=st.session_state.sim_seed, min_value=0, step=1)
        st.session_state.sim_seed = seed
    with c_s2:
        st.write("")
        st.write("")
        if st.button("🎲 Acak", help="Ganti seed acak"):
            st.session_state.sim_seed = int(time.time()) % 10000
            st.rerun()

    btn_simulate = st.button("🌪️ Generate Skenario Baru", use_container_width=True, type="primary")
    sim_slot = st.empty()

st.sidebar.markdown("---")

# 3. Quick Action Button
btn_reval = st.sidebar.button(
    "🚀 Evaluasi Ulang Skenario Aktif",
    use_container_width=True,
    help="Jalankan ulang evaluasi komparasi ketiga metode pada data yang sedang aktif."
)
reval_slot = st.sidebar.empty()

# Execution Logic with Real-Time Progress Bar
if btn_fetch:
    pbar = fetch_slot.progress(5, text="📡 5% — Menginisialisasi koneksi OpenSky Network...")
    time.sleep(0.15)
    pbar.progress(15, text="📥 15% — Mengambil live transponder ADS-B (FIR Jakarta & Makassar)...")
    df = run_ingestion(n_legs=60, n_disruptions=6, seed=int(time.time()) % 10000)
    pbar.progress(30, text=f"✅ 30% — {len(df)} leg penerbangan diterima. Mempersiapkan graph...")
    
    if auto_eval:
        def fetch_eval_cb(pct, msg):
            scaled = int(30 + (pct / 100.0) * 68)
            scaled = min(max(scaled, 30), 98)
            pbar.progress(scaled, text=f"⚡ {scaled}% — {msg}")

        run_evaluation(n_ga_generations=eval_ga_gen, n_ppo_samples=eval_ppo_samples, save_plots=True, progress_callback=fetch_eval_cb)
        pbar.progress(100, text="🎉 100% — Full Generated! Data OpenSky & komparasi selesai.")
    else:
        pbar.progress(100, text="🎉 100% — Full Generated! Data OpenSky berhasil dimuat.")
    
    time.sleep(1.2)
    st.rerun()

if btn_simulate:
    pbar = sim_slot.progress(5, text="🌪️ 5% — Menginisialisasi generator skenario...")
    time.sleep(0.15)
    pbar.progress(15, text="✈️ 15% — Mensimulasikan rotasi armada & propagasi delay...")
    df = run_ingestion(n_legs=60, n_disruptions=n_disruptions, seed=st.session_state.sim_seed)
    pbar.progress(30, text=f"✅ 30% — {(df['total_delay']>0).sum()} flight delay ({df['total_delay'].sum():.0f}m) terbentuk!")
    
    if auto_eval:
        def sim_eval_cb(pct, msg):
            scaled = int(30 + (pct / 100.0) * 68)
            scaled = min(max(scaled, 30), 98)
            pbar.progress(scaled, text=f"⚡ {scaled}% — {msg}")

        run_evaluation(n_ga_generations=eval_ga_gen, n_ppo_samples=eval_ppo_samples, save_plots=True, progress_callback=sim_eval_cb)
        pbar.progress(100, text="🎉 100% — Full Generated! Skenario baru & komparasi selesai.")
    else:
        pbar.progress(100, text="🎉 100% — Full Generated! Skenario baru berhasil dibuat.")
    
    time.sleep(1.2)
    st.rerun()

if btn_reval:
    pbar = reval_slot.progress(5, text="🚀 5% — Menginisialisasi evaluasi skenario aktif...")
    
    def reval_cb(pct, msg):
        pbar.progress(pct, text=f"🚀 {pct}% — {msg}")

    run_evaluation(n_ga_generations=eval_ga_gen, n_ppo_samples=eval_ppo_samples, save_plots=True, progress_callback=reval_cb)
    pbar.progress(100, text="🎉 100% — Full Generated! Komparasi selesai diperbarui.")
    time.sleep(1.2)
    st.rerun()

# Fitur: Header & Informasi Ringkasan Proyek
# Deskripsi: Menampilkan judul utama dan deskripsi model GAT-DRL
st.title("✈️ GAT-DRL Flight Rescheduling Dashboard")
st.markdown("""
**Real-time flight schedule recovery** using Graph Attention Networks + Proximal Policy Optimization.
This dashboard shows the results of training and evaluating the GAT-PPO model against
Genetic Algorithm (GA) and Unoptimized baselines.
""")

# Fitur: Data & Scenario Status (Section 1)
# Deskripsi: Menampilkan ringkasan metrik global dari skenario jadwal aktif
st.header("📊 Data & Scenario Status")

disrupted_path = os.path.join(PROC_DIR, "disrupted_schedule.csv")
if os.path.exists(disrupted_path):
    df = pd.read_csv(disrupted_path)
    col1, col2, col3, col4 = st.columns(4)

    # Fitur: Total Flights
    # Lokasi Kalkulasi : len(df)
    # Sumber Data      : data/processed/disrupted_schedule.csv (dibuat di src/data_ingestion.py)
    # Formula / Arti   : Total jumlah leg penerbangan dalam jaringan skenario aktif (60 penerbangan)
    col1.metric("Total Flights", len(df))

    # Fitur: Delayed Flights
    # Lokasi Kalkulasi : int((df["total_delay"] > 0).sum())
    # Sumber Data      : Kolom 'total_delay' pada disrupted_schedule.csv
    # Formula / Arti   : Menghitung berapa banyak penerbangan yang mengalami keterlambatan > 0 menit
    col2.metric("Delayed Flights", int((df["total_delay"] > 0).sum()))

    # Fitur: Total Delay (min)
    # Lokasi Kalkulasi : df['total_delay'].sum()
    # Sumber Data      : Kolom 'total_delay' dihitung dari (actual_departure - scheduled_departure)
    # Formula / Arti   : Akumulasi seluruh menit keterlambatan di seluruh jaringan bandara
    col3.metric("Total Delay (min)", f"{df['total_delay'].sum():.0f}")

    # Fitur: Airports
    # Lokasi Kalkulasi : df["origin"].nunique()
    # Sumber Data      : Kolom 'origin' pada disrupted_schedule.csv
    # Formula / Arti   : Menghitung jumlah bandara keberangkatan unik dalam skenario aktif
    col4.metric("Airports", df["origin"].nunique())

    # ==========================================================================
    # Fitur: Animasi Angka Acak Scramble (Looping 0-9 Cepat & Muncul Kiri ke Kanan)
    # Deskripsi: Berada di src/animation.py -> render_metric_scramble()
    # ==========================================================================
    render_metric_scramble(
        n_flights=len(df),
        n_delayed=int((df["total_delay"] > 0).sum()),
        total_delay=int(df["total_delay"].sum()),
        n_airports=df["origin"].nunique()
    )

    # Fitur: Animasi Khusus Grafik Plotly (src/graph_animation.py)
    render_all_graph_animations()

    # Fitur: Tabel Raw Disrupted Schedule (Expander 60 Penerbangan)
    # Deskripsi: Menampilkan dataset mentah 60 penerbangan sebelum dioptimasi
    # Kalkulasi Kolom Tabel:
    # - flight_id           : ID numerik penerbangan (0 .. 59)
    # - callsign            : Nomor penerbangan (contoh: GIA101, BTK202)
    # - tail_number         : Registrasi armada pesawat (contoh: PK-GIA, PK-LNI)
    # - origin, destination : Bandara asal dan tujuan penerbangan
    # - scheduled_departure : Menit jadwal keberangkatan awal (dari 00:00)
    # - actual_departure    : Menit keberangkatan aktual setelah terkena disrupsi
    # - total_delay         : actual_departure - scheduled_departure (menit delay)
    # - status              : on_time, primary_delay, atau knock_on_delay
    with st.expander("📋 Disrupted Schedule (Raw 60 Penerbangan)", expanded=False):
        st.dataframe(df[["flight_id","callsign","tail_number","origin","destination",
                         "scheduled_departure","actual_departure","total_delay","status"]], use_container_width=True)

    # Fitur: Detail Keterlambatan per Bandara (Delay Drill-Down Section)
    # Deskripsi: Rincian keterlambatan per bandara asal dan pemisahan delay
    st.markdown("---")
    st.subheader("🔍 Detail & Rincian Keterlambatan per Bandara (Delay Drill-Down)")
    st.markdown(
        "Pilih bandara asal melalui **dropdown** di bawah untuk melihat rincian penerbangan mana saja yang delay, "
        "berapa menit keterlambatan masing-masing penerbangan, serta pemisahan antara **Primary Delay** (gangguan awal) "
        "dan **Knock-on Delay** (efek propagasi rantai jadwal)."
    )

    # Fitur: Filter Controls (Dropdown Bandara, Kategori Delay, & Pengurutan)
    # Deskripsi: Kontrol dropdown interaktif untuk menyaring dan mengurutkan data
    f_col1, f_col2, f_col3 = st.columns([2.5, 2.2, 1.8])

    origin_list = sorted(df["origin"].unique().tolist())
    def format_airport_opt(opt):
        if opt == "Semua Bandara (All Airports)":
            total_del = int((df["total_delay"] > 0).sum())
            total_min = int(df["total_delay"].sum())
            return f"🌐 Semua Bandara (All Airports) — {total_del} flight delay, {total_min}m"
        apt_name = AIRPORTS.get(opt, {}).get("name", opt)
        sub_apt = df[df["origin"] == opt]
        sub_del = int((sub_apt["total_delay"] > 0).sum())
        sub_min = int(sub_apt["total_delay"].sum())
        if sub_del > 0:
            return f"🔴 {opt} ({apt_name}) — {sub_del} flight delay ({sub_min}m)"
        return f"🟢 {opt} ({apt_name}) — On-time (0m delay)"

    # Fitur: Dropdown Bandara Asal
    with f_col1:
        sel_airport = st.selectbox(
            "🛫 Pilih Bandara Asal (Origin Airport):",
            ["Semua Bandara (All Airports)"] + origin_list,
            format_func=format_airport_opt,
            help="Filter penerbangan berdasarkan bandara keberangkatan."
        )

    # Fitur: Dropdown Kategori Keterlambatan
    with f_col2:
        filter_status = st.selectbox(
            "⚡ Filter Kategori Penerbangan:",
            [
                "Semua Penerbangan Terdampak Delay (Delay > 0)",
                "Semua 60 Penerbangan (Termasuk On-Time)",
                "Hanya Primary Delay (Akar Gangguan)",
                "Hanya Knock-on Delay (Propagasi Pesawat)"
            ],
            help="Filter berdasarkan jenis keterlambatan."
        )

    # Fitur: Dropdown Urutkan Berdasarkan (Sorting)
    with f_col3:
        sort_choice = st.selectbox(
            "📊 Urutkan Berdasarkan:",
            [
                "Delay Terbesar (Highest Delay)",
                "Jadwal Keberangkatan Terawal",
                "Nomor Penerbangan (Callsign)"
            ]
        )

    # Penerapan Logika Filter
    if sel_airport == "Semua Bandara (All Airports)":
        f_df = df.copy()
    else:
        f_df = df[df["origin"] == sel_airport].copy()

    if filter_status == "Semua Penerbangan Terdampak Delay (Delay > 0)":
        f_df = f_df[f_df["total_delay"] > 0]
    elif filter_status == "Hanya Primary Delay (Akar Gangguan)":
        f_df = f_df[f_df["primary_delay"] > 0]
    elif filter_status == "Hanya Knock-on Delay (Propagasi Pesawat)":
        f_df = f_df[f_df["knock_on_delay"] > 0]

    # Penerapan Logika Sorting
    if sort_choice == "Delay Terbesar (Highest Delay)":
        f_df = f_df.sort_values(by="total_delay", ascending=False)
    elif sort_choice == "Jadwal Keberangkatan Terawal":
        f_df = f_df.sort_values(by="scheduled_departure", ascending=True)
    elif sort_choice == "Nomor Penerbangan (Callsign)":
        f_df = f_df.sort_values(by="callsign", ascending=True)

    # Fitur: Metrics Summary Bar Hasil Filter (KPI Cards)
    # Kalkulasi:
    # - n_shown         : len(f_df) -> Banyak penerbangan lolos filter
    # - n_delayed_shown : (f_df["total_delay"] > 0).sum() -> Banyak penerbangan delay
    # - total_min_shown : f_df["total_delay"].sum() -> Akumulasi menit delay filter
    # - avg_del         : f_df[total_delay > 0].mean() -> Rata-rata menit delay per flight
    # - max_del         : f_df["total_delay"].max() -> Keterlambatan tunggal tertinggi
    n_shown = len(f_df)
    n_delayed_shown = int((f_df["total_delay"] > 0).sum())
    total_min_shown = int(f_df["total_delay"].sum())
    avg_del = (f_df[f_df["total_delay"] > 0]["total_delay"].mean() if n_delayed_shown > 0 else 0.0)
    max_del = int(f_df["total_delay"].max()) if n_shown > 0 else 0

    m1, m2, m3, m4, m5 = st.columns(5)
    # Fitur: Metric Penerbangan Ditampilkan
    m1.metric("Penerbangan Ditampilkan", f"{n_shown} leg", help="Jumlah penerbangan yang sesuai dengan filter aktif.")
    # Fitur: Metric Penerbangan Delay
    m2.metric("Penerbangan Delay", f"{n_delayed_shown} leg", delta=f"{n_delayed_shown} delay" if n_delayed_shown > 0 else "0 delay", delta_color="inverse")
    # Fitur: Metric Total Delay
    m3.metric("Total Delay", f"{total_min_shown} menit", help="Akumulasi seluruh keterlambatan dalam menit.")
    # Fitur: Metric Rata-rata Delay
    m4.metric("Rata-rata Delay", f"{avg_del:.1f} menit", help="Rata-rata delay per penerbangan terdampak.")
    # Fitur: Metric Delay Terparah
    m5.metric("Delay Terparah", f"{max_del} menit", help="Keterlambatan tunggal tertinggi.")

    if n_shown == 0:
        st.info("ℹ️ Tidak ada penerbangan yang sesuai dengan filter di atas. Coba pilih kategori filter lain seperti 'Semua 60 Penerbangan'.")
    else:
        # Visual breakdown & Detailed table
        tab_chart, tab_table = st.tabs([
            "📊 Visualisasi Interaktif Delay Tiap Penerbangan",
            "📋 Tabel Rincian Lengkap Seluruh Penerbangan"
        ])

        with tab_chart:
            # Fitur: Visualisasi Interaktif Delay Tiap Penerbangan (Stacked Horizontal Bar Chart)
            # Deskripsi: Menampilkan durasi delay per penerbangan, memisahkan Primary Delay vs Knock-on Delay
            # Animasi  : src/animation.py -> render_scroll_graph_animation() (muncul bertahap 1, 2, 3, 4 dari kiri ke kanan)
            # Kalkulasi & Formula:
            # - Primary Delay  : r['primary_delay'] (Menit delay awal akibat disrupsi cuaca/teknis)
            # - Knock-on Delay : r['knock_on_delay'] (Menit delay akibat pesawat terlambat tiba dari rute sebelumnya)
            # - Total Delay    : r['primary_delay'] + r['knock_on_delay']
            delayed_chart_df = f_df[f_df["total_delay"] > 0].copy()
            if len(delayed_chart_df) > 0:
                # Horizontal stacked bar chart sorted ascending so largest is on top
                chart_df = delayed_chart_df.sort_values(by="total_delay", ascending=True)
                chart_df["route_label"] = (
                    chart_df["callsign"] + " (" + chart_df["origin"] + " → " +
                    chart_df["destination"] + ") | " + chart_df["tail_number"]
                )

                def _m_to_time(m):
                    return f"{int(m//60):02d}:{int(m%60):02d} ({int(m)}m)"

                custom_hover = []
                for _, r in chart_df.iterrows():
                    custom_hover.append(
                        f"<b>{r['callsign']}</b> (ID: {r['flight_id']})<br>"
                        f"✈️ Pesawat: {r['tail_number']}<br>"
                        f"🗺️ Rute: {r['origin']} → {r['destination']}<br>"
                        f"⏰ Jadwal: {_m_to_time(r['scheduled_departure'])}<br>"
                        f"🚀 Aktual: {_m_to_time(r['actual_departure'])}<br>"
                        f"🔴 Primary Delay: {int(r['primary_delay'])} min<br>"
                        f"🟠 Knock-on Delay: {int(r['knock_on_delay'])} min<br>"
                        f"⏱️ <b>Total Delay: {int(r['total_delay'])} min</b><br>"
                        f"🏷️ Status: {r['status']}<br>"
                        f"🚪 Gate: {r['gate_number']} | 👥 Penumpang: {r['passengers']}"
                    )

                fig_delay = go.Figure()
                fig_delay.add_trace(go.Bar(
                    y=chart_df["route_label"],
                    x=chart_df["primary_delay"],
                    name="Primary Delay (Akar Masalah)",
                    orientation="h",
                    marker=dict(color="#ef4444", line=dict(color="#b91c1c", width=1)),
                    text=[f"{int(x)}m" if x > 0 else "" for x in chart_df["primary_delay"]],
                    textposition="inside",
                    textfont=dict(color="#ffffff", size=11, family="sans-serif"),
                    customdata=custom_hover,
                    hovertemplate="%{customdata}<extra></extra>"
                ))
                fig_delay.add_trace(go.Bar(
                    y=chart_df["route_label"],
                    x=chart_df["knock_on_delay"],
                    name="Knock-on Delay (Propagasi Pesawat)",
                    orientation="h",
                    marker=dict(color="#f59e0b", line=dict(color="#d97706", width=1)),
                    text=[f"{int(x)}m" if x > 0 else "" for x in chart_df["knock_on_delay"]],
                    textposition="inside",
                    textfont=dict(color="#000000", size=11, family="sans-serif"),
                    customdata=custom_hover,
                    hovertemplate="%{customdata}<extra></extra>"
                ))

                chart_height = max(320, len(chart_df) * 38 + 110)
                fig_delay.update_layout(
                    barmode="stack",
                    title=dict(
                        text=f"Rincian Keterlambatan Masing-Masing Penerbangan ({sel_airport})",
                        font=dict(size=15)
                    ),
                    xaxis=dict(title="Durasi Keterlambatan (Menit)", gridcolor="#334155"),
                    yaxis=dict(title="Penerbangan (Callsign & Rute)", dtick=1),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    height=chart_height,
                    margin=dict(l=10, r=20, t=60, b=40),
                    template="plotly_dark",
                    hoverlabel=dict(bgcolor="#1e293b", font_size=12, font_color="#ffffff")
                )
                st.plotly_chart(fig_delay, use_container_width=True)

                if sel_airport == "Semua Bandara (All Airports)":
                    # Fitur: Akumulasi Menit Keterlambatan per Bandara Asal
                    # Deskripsi: Mengelompokkan total keterlambatan berdasarkan bandara keberangkatan
                    # Kalkulasi & Formula:
                    # - delayed_flights  : df.groupby("origin")["total_delay"].apply(lambda x: (x > 0).sum())
                    # - total_delay_min  : df.groupby("origin")["total_delay"].sum()
                    apt_agg = df.groupby("origin").agg(
                        delayed_flights=("total_delay", lambda x: (x > 0).sum()),
                        total_delay_min=("total_delay", "sum")
                    ).reset_index()
                    apt_agg = apt_agg[apt_agg["total_delay_min"] > 0].sort_values("total_delay_min", ascending=True)
                    apt_agg["apt_name"] = apt_agg["origin"].apply(lambda x: f"{x} - {AIRPORTS.get(x,{}).get('name',x)}")

                    fig_apt = go.Figure(go.Bar(
                        y=apt_agg["apt_name"],
                        x=apt_agg["total_delay_min"],
                        orientation="h",
                        marker=dict(color="#3b82f6", line=dict(color="#1d4ed8", width=1)),
                        text=[f"{int(x)} min ({n} flights)" for x, n in zip(apt_agg["total_delay_min"], apt_agg["delayed_flights"])],
                        textposition="auto",
                        textfont=dict(color="#ffffff", size=11),
                        hovertemplate="<b>%{y}</b><br>Total Akumulasi Delay: %{x} menit<extra></extra>"
                    ))
                    fig_apt.update_layout(
                        title=dict(text="Akumulasi Menit Keterlambatan per Bandara Asal", font=dict(size=14)),
                        xaxis=dict(title="Total Delay (Menit)", gridcolor="#334155"),
                        yaxis=dict(title="Bandara Asal"),
                        height=260,
                        margin=dict(l=10, r=20, t=50, b=30),
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig_apt, use_container_width=True)
            else:
                st.success("🎉 Seluruh penerbangan pada bandara/filter ini beroperasi tepat waktu (On-time, 0 delay)!")

        with tab_table:
            # Fitur: Tabel Rincian Lengkap Seluruh Penerbangan
            # Deskripsi: Menampilkan tabel komprehensif data operasional setiap leg penerbangan
            # Sumber Data: disrupted_schedule.csv (dihasilkan di src/data_ingestion.py)
            # Kalkulasi Seluruh Kolom:
            # 1. Flight ID         : f_df["flight_id"] (ID unik indeks penerbangan 0..59)
            # 2. Callsign          : f_df["callsign"] (Kode registrasi penerbangan, contoh GA158)
            # 3. Pesawat           : f_df["tail_number"] (Registrasi pesawat fisik, contoh PK-AE1)
            # 4. Rute              : origin + " → " + destination (Bandara asal ke bandara tujuan)
            # 5. Jadwal Dep        : f_df["scheduled_departure"] (Jadwal awal dalam format HH:MM)
            # 6. Aktual Dep        : f_df["actual_departure"] (Waktu riil lepas landas setelah delay = scheduled + total_delay)
            # 7. Primary Delay (m) : f_df["primary_delay"] (Keterlambatan langsung karena disrupsi lokal)
            # 8. Knock-on Delay (m): f_df["knock_on_delay"] (Keterlambatan propagasi karena pesawat terlambat tiba)
            # 9. Total Delay (m)   : f_df["total_delay"] (Total akumulasi menit keterlambatan = primary + knock_on)
            # 10. Status           : f_df["status"] (Kategori status operasional: on_time, primary_delay, knock_on_delay)
            # 11. Gate             : f_df["gate_number"] (Alokasi nomor pintu terminal keberangkatan)
            # 12. Penumpang        : f_df["passengers"] / f_df["aircraft_capacity"] (Jumlah penumpang terhadap kapasitas seat)
            def _to_hhmm(m):
                return f"{int(m // 60):02d}:{int(m % 60):02d} ({int(m)}m)"

            detail_view = pd.DataFrame({
                "Flight ID": f_df["flight_id"],
                "Callsign": f_df["callsign"],
                "Pesawat": f_df["tail_number"],
                "Rute": f_df["origin"] + " → " + f_df["destination"],
                "Jadwal Dep": f_df["scheduled_departure"].apply(_to_hhmm),
                "Aktual Dep": f_df["actual_departure"].apply(_to_hhmm),
                "Primary Delay (m)": f_df["primary_delay"].astype(int),
                "Knock-on Delay (m)": f_df["knock_on_delay"].astype(int),
                "Total Delay (m)": f_df["total_delay"].astype(int),
                "Status": f_df["status"],
                "Gate": f_df["gate_number"],
                "Penumpang": f_df["passengers"].astype(str) + " / " + f_df["aircraft_capacity"].astype(str),
            })

            def highlight_detail_row(row):
                del_m = row.get("Total Delay (m)", 0)
                status_val = str(row.get("Status", ""))
                if del_m > 0 or "delay" in status_val:
                    # High contrast yellow/amber background with pitch black text
                    return ["background-color: #fef08a; color: #000000; font-weight: bold;"] * len(row)
                else:
                    # High contrast light green background with pitch black text
                    return ["background-color: #dcfce7; color: #000000; font-weight: 500;"] * len(row)

            st.dataframe(
                detail_view.style.apply(highlight_detail_row, axis=1),
                use_container_width=True,
                height=min(480, 50 + len(detail_view) * 36)
            )
            st.caption("💡 *Catatan:* Baris berwarna kuning/amber menandakan penerbangan mengalami keterlambatan. Baris hijau menandakan on-time. Teks hitam tebal memastikan keterbacaan tinggi di tema gelap/terang.")

else:
    st.warning("⚠️ No data found. Click **Fetch Live OpenSky Data** or **Simulate New Disruption**.")
    st.stop()

# Fitur: Comparative Evaluation Results (Section 2)
# Deskripsi: Menampilkan tabel perbandingan kuantitatif Unoptimized vs GA vs GAT-PPO
st.header("📈 Comparative Evaluation Results")

metrics_path = os.path.join(OUTPUT_DIR, "metrics_summary.json")
if os.path.exists(metrics_path):
    with open(metrics_path) as f:
        metrics = json.load(f)

    # Check sync status with active scenario
    current_total_delay = float(df["total_delay"].sum()) if 'df' in locals() else None
    eval_delay = float(metrics.get("original_total_delay_min", -1))
    is_synced = (current_total_delay is not None) and (abs(current_total_delay - eval_delay) < 1.0)

    if not is_synced and current_total_delay is not None:
        st.warning(
            f"⚠️ **Skenario Belum Sinkron:** Total delay skenario aktif saat ini adalah **{current_total_delay:.0f} menit**, "
            f"sedangkan data evaluasi di bawah masih berasal dari skenario terdahulu (**{eval_delay:.0f} menit**)."
        )
        if st.button("⚡ Sinkronkan & Jalankan Evaluasi Komparasi Real-Time Sekarang", key="sync_eval_btn"):
            with st.spinner("Menjalankan komparasi real-time (Unoptimized vs GA vs GAT-PPO)..."):
                run_evaluation(n_ga_generations=eval_ga_gen, n_ppo_samples=eval_ppo_samples, save_plots=True)
            st.rerun()
    else:
        st.caption(
            f"🟢 **Komparasi Real-Time Sinkron:** Dievaluasi langsung pada skenario aktif dengan total delay awal **{eval_delay:.0f} menit** "
            f"| Pembaruan: **{metrics.get('timestamp', 'Baru saja')}**."
        )

    # Build comparison dataframe
    rows = []
    for r in metrics["results"]:
        rows.append({
            "Method": r["method"],
            "Total Delay (min)": f"{r['total_delay']:.0f}",
            "Clash Rate (%)": f"{r['clash_rate']:.2f}",
            "Delay Reduction (%)": f"{r.get('delay_reduction_rate', 0):.2f}",
            "Constraint Sat. (%)": f"{r['constraint_satisfaction']:.2f}",
            "Inference (ms)": f"{r['inference_ms']:.1f}",
            "Violations": r["violations"],
        })
    comp_df = pd.DataFrame(rows)

    # Highlight GAT-PPO row with clear black text for high contrast in dark/light mode
    def highlight_best(row):
        if row["Method"] == "GAT-PPO (Proposed)":
            return ["background-color: #bbf7d0; color: #000000; font-weight: bold;"] * len(row)
        return [""] * len(row)

    st.dataframe(comp_df.style.apply(highlight_best, axis=1), use_container_width=True)

    # Fitur: Key Improvement Metrics Cards
    # Deskripsi: Menampilkan highlight keunggulan performa GAT-PPO dibandingkan baseline
    # Sumber Data: metrics_summary.json (dihasilkan oleh src/evaluate.py)
    # Kalkulasi Tiap Metrik:
    # 1. GAT-PPO vs Unoptimized :
    #    - Value Formula: ((unopt['total_delay'] - ppo['total_delay']) / unopt['total_delay']) * 100%
    #    - Delta Formula: ppo['total_delay'] - unopt['total_delay'] (pengurangan akumulasi menit delay)
    # 2. Speed vs GA :
    #    - Value Formula: ga['inference_ms'] / max(ppo['inference_ms'], 0.01) (rasio percepatan komputasi)
    #    - Delta Formula: ppo['inference_ms'] (waktu inferensi murni model neural GAT dalam milidetik)
    # 3. Constraint Satisfaction :
    #    - Value Formula: (1 - (ppo['violations'] / len(schedule))) * 100% (persentase kepatuhan aturan)
    #    - Delta Formula: ppo['constraint_satisfaction'] - unopt['constraint_satisfaction']
    if len(metrics["results"]) >= 3:
        unopt = metrics["results"][0]
        ga = metrics["results"][1]
        ppo = metrics["results"][2]
        c1, c2, c3 = st.columns(3)
        c1.metric("GAT-PPO vs Unoptimized",
                   f"{ppo.get('delay_reduction_rate',0):.1f}% delay reduction",
                   delta=f"{ppo['total_delay'] - unopt['total_delay']:.0f} min")
        if ga["inference_ms"] > 0:
            speedup = ga["inference_ms"] / max(ppo["inference_ms"], 0.01)
            c2.metric("Speed vs GA", f"{speedup:.0f}x faster",
                       delta=f"{ppo['inference_ms']:.1f} ms")
        c3.metric("Constraint Satisfaction",
                   f"{ppo['constraint_satisfaction']:.1f}%",
                   delta=f"{ppo['constraint_satisfaction'] - unopt['constraint_satisfaction']:.1f}%")
        
        # Fitur: Animasi Count-Up (Bergulir naik dari 0 ke angka asli saat di-scroll)
        render_comparative_count_up()
else:
    st.info("ℹ️ Run `evaluate.py` first to generate metrics.")

# Fitur: Visualizations (Section 3 - Multi-Tab Visualizations)
# Deskripsi: Menampilkan kurva konvergensi reward, grafik komparasi metrik,
#            peta interaktif graf konflik G=(V,E,W), dan tabel perbandingan jadwal.
st.header("📉 Visualizations")

tab1, tab2, tab3, tab4 = st.tabs([
    "Reward Convergence", "Delay & Runtime Comparison",
    "Conflict Graph", "Schedule Before vs After"
])

# Fitur: Visualisasi Tab 1 - Kurva Konvergensi Reward (Reward Convergence Curve)
# Deskripsi: Menampilkan kurva pembelajaran agen GAT-PPO sepanjang episode training
# Komponen Grafik:
# - Garis Biru Muda : Reward kumulatif per episode
# - Garis Biru Tua  : Moving Average (window=20) tren kestabilan konvergensi
# Sumber Data       : outputs/training_log.json (dihasilkan saat pelatihan di src/train.py)
with tab1:
    log_path = os.path.join(OUTPUT_DIR, "training_log.json")
    if os.path.exists(log_path):
        with open(log_path) as f:
            tlog = json.load(f)
        tdf = pd.DataFrame(tlog)

        window = 20
        if len(tdf) >= window:
            tdf["moving_avg"] = tdf["reward"].rolling(window=window).mean()
        else:
            tdf["moving_avg"] = tdf["reward"]

        fig_rw = go.Figure()
        fig_rw.add_trace(go.Scatter(
            x=tdf["episode"], y=tdf["reward"],
            mode="lines", name="Episode Reward",
            line=dict(color="#60a5fa", width=1.5), opacity=0.45,
            hovertemplate="<b>Episode %{x}</b><br>Reward: %{y:.2f}<br>Delay: %{customdata[0]:.0f} min<br>Violations: %{customdata[1]}<extra></extra>",
            customdata=tdf[["total_delay", "violations"]].values
        ))
        fig_rw.add_trace(go.Scatter(
            x=tdf["episode"], y=tdf["moving_avg"],
            mode="lines", name=f"Moving Avg ({window})",
            line=dict(color="#2563eb", width=2.8),
            hovertemplate="<b>Moving Avg (%{x})</b><br>Avg Reward: %{y:.2f}<extra></extra>"
        ))
        fig_rw.update_layout(
            title="<b>GAT-PPO Reward Convergence Curve (Interactive)</b>",
            xaxis_title="Episode", yaxis_title="Cumulative Reward",
            hovermode="x unified",
            height=430, margin=dict(l=40, r=40, t=50, b=40),
            legend=dict(x=0.02, y=0.98)
        )
        st.plotly_chart(fig_rw, use_container_width=True)
    else:
        reward_img = os.path.join(PLOT_DIR, "reward_convergence.png")
        if os.path.exists(reward_img):
            st.image(reward_img, caption="GAT-PPO Reward Convergence over Training Episodes")

# Fitur: Visualisasi Tab 2 - Delay & Runtime Comparison Graphs
# Deskripsi: 4 grafik Plotly interaktif untuk komparasi multi-aspek ketiga metode
with tab2:
    if os.path.exists(metrics_path):
        methods = [r["method"] for r in metrics["results"]]
        delays = [r["total_delay"] for r in metrics["results"]]
        times = [r["inference_ms"] for r in metrics["results"]]
        reductions = [r.get("delay_reduction_rate", 0) for r in metrics["results"]]
        orig_del = metrics.get("original_total_delay_min", 1131)
        saved_delays = [max(0, orig_del - d) for d in delays]
        bar_colors = ["#ef4444", "#f59e0b", "#10b981"]

        col1, col2 = st.columns(2)
        with col1:
            # Fitur: Grafik Bar Total Network Delay (minutes)
            # Deskripsi: Membandingkan total akumulasi keterlambatan (menit)
            # Kalkulasi: r['total_delay'] dari masing-masing metode di metrics_summary.json
            fig_d = go.Figure(data=[go.Bar(
                x=methods, y=delays,
                marker=dict(color=bar_colors, line=dict(color="#ffffff", width=1)),
                text=[f"<b>{d:.0f} min</b>" for d in delays], textposition="auto",
                hovertemplate="<b>%{x}</b><br>Total Delay: %{y:.0f} min<br>Delay Reduced: %{customdata[0]:.0f} min (%{customdata[1]:.1f}%)<br>Clash Rate: 0.0%<extra></extra>",
                customdata=np.column_stack((saved_delays, reductions))
            )])
            fig_d.update_layout(
                title="<b>Total Network Delay (minutes)</b>",
                yaxis_title="Delay (min)", height=370,
                margin=dict(l=30, r=30, t=40, b=30)
            )
            st.plotly_chart(fig_d, use_container_width=True)

        with col2:
            # Fitur: Grafik Bar Inference Speed Comparison (Log Scale)
            # Deskripsi: Membandingkan runtime komputasi penyelesaian jadwal (ms)
            # Kalkulasi: r['inference_ms'] dengan visualisasi skala logaritmik
            time_labels = [f"{t/1000:.1f}s" if t >= 1000 else f"{t:.1f}ms" for t in times]
            speedups = [f"{(times[1]/max(t, 0.01)):.0f}x vs GA" if t < times[1] else "Baseline (GA)" for t in times]
            fig_t = go.Figure(data=[go.Bar(
                x=methods, y=times,
                marker=dict(color=bar_colors, line=dict(color="#ffffff", width=1)),
                text=[f"<b>{tl}</b>" for tl in time_labels], textposition="auto",
                hovertemplate="<b>%{x}</b><br>Inference Runtime: %{y:.1f} ms<br>Speed Benchmark: %{customdata}<extra></extra>",
                customdata=speedups
            )])
            fig_t.update_yaxes(type="log", title="Runtime (ms) - Log Scale")
            fig_t.update_layout(
                title="<b>Inference Speed Comparison (Log Scale)</b>",
                height=370, margin=dict(l=30, r=30, t=40, b=30)
            )
            st.plotly_chart(fig_t, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            # Fitur: Grafik Bar Delay Reduction Performance (%)
            # Deskripsi: Membandingkan persentase delay yang berhasil dipangkas
            # Kalkulasi: r['delay_reduction_rate'] = ((original - total) / original) * 100
            fig_r = go.Figure(data=[go.Bar(
                x=methods, y=reductions,
                marker=dict(color=bar_colors, line=dict(color="#ffffff", width=1)),
                text=[f"<b>{r:.2f}%</b>" for r in reductions], textposition="auto",
                hovertemplate="<b>%{x}</b><br>Delay Reduction Rate: %{y:.2f}%<br>Minutes Saved: %{customdata:.0f} min<extra></extra>",
                customdata=saved_delays
            )])
            fig_r.update_layout(
                title="<b>Delay Reduction Performance (%)</b>",
                yaxis_title="Reduction (%)", height=370,
                margin=dict(l=30, r=30, t=40, b=30)
            )
            st.plotly_chart(fig_r, use_container_width=True)

        with col4:
            # Fitur: Grafik Multi-Metric Radar Comparison (Spider Chart)
            # Deskripsi: Visualisasi radar 5 dimensi performa: Delay Reduction,
            #            Clash Freedom, Constraint Satisfaction, Speed, Reward
            categories = ["Delay Reduction", "Clash Freedom", "Constraint Sat.", "Speed (inv-log)", "Reward"]
            def norm_res(res):
                dr = max(0, res.get("delay_reduction_rate", 0)) / 100.0
                cf = max(0, 100.0 - res.get("clash_rate", 0)) / 100.0
                cs = res.get("constraint_satisfaction", 100) / 100.0
                sp = 1.0 / (1.0 + np.log1p(res.get("inference_ms", 1)))
                rw = max(0.0, min(1.0, (res.get("reward", 0) + 10.0) / 20.0))
                return [dr, cf, cs, sp, rw]

            fig_rad = go.Figure()
            for res, col in zip(metrics["results"], bar_colors):
                vals = norm_res(res)
                vals_closed = vals + [vals[0]]
                cats_closed = categories + [categories[0]]
                fig_rad.add_trace(go.Scatterpolar(
                    r=vals_closed, theta=cats_closed, fill="toself",
                    name=res["method"], line=dict(color=col, width=2),
                    hovertemplate="<b>%{theta}</b>: %{r:.2f}<extra>" + res["method"] + "</extra>"
                ))
            fig_rad.update_layout(
                title="<b>Multi-Metric Radar Comparison</b>",
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=370, margin=dict(l=30, r=30, t=40, b=30),
                legend=dict(x=0.82, y=1.18, font=dict(size=9))
            )
            st.plotly_chart(fig_rad, use_container_width=True)

# Fitur: Visualisasi Tab 3 - Peta Jaringan Graf Konflik (Weighted Conflict Graph)
# Deskripsi: Pemodelan matematis relasi antar-penerbangan G = (V, E, W)
# STRUKTUR ELEMEN GRAF:
# - Simpul / Nodes (V) : 60 penerbangan (warna: gradien delay, ukuran: durasi delay)
# - Sisi / Edges (E)    : Relasi potensi konflik (pesawat sama beruntun, overlap bandara, dsb.)
# - Bobot Sisi (W)      : Kedekatan selisih waktu & risiko propagasi delay
# - Hover Interaktif    : Detail rute, pesawat, jam aktual, total delay, derajat konflik
with tab3:
    st.subheader("🔗 Interactive Weighted Conflict Graph G=(V, E, W)")
    st.markdown("💡 *Arahkan mouse (hover) ke setiap simpul/penerbangan untuk melihat mini info detail (rute, pesawat, waktu aktual, delay primer & total, koneksi konflik).*")

    if os.path.exists(disrupted_path):
        graph = load_and_build(disrupted_path)

        G = nx.DiGraph()
        df_sched = graph.schedule_df.copy()
        for _, row in df_sched.iterrows():
            G.add_node(row["flight_id"],
                       callsign=row["callsign"],
                       tail=row["tail_number"],
                       origin=row["origin"],
                       dest=row["destination"],
                       dep=f"{int(row['actual_departure']//60):02d}:{int(row['actual_departure']%60):02d}",
                       arr=f"{int(row['actual_arrival']//60):02d}:{int(row['actual_arrival']%60):02d}",
                       sched_dep=f"{int(row['scheduled_departure']//60):02d}:{int(row['scheduled_departure']%60):02d}",
                       delay=row.get("total_delay", 0),
                       prim_delay=row.get("primary_delay", 0),
                       pax=row.get("passengers", 0),
                       status=row.get("status", "on_time"))

        ei = graph.edge_index.numpy()
        ew = graph.edge_attr.numpy().flatten()
        flight_ids = graph.flight_ids
        for k in range(ei.shape[1]):
            src_fid = flight_ids[ei[0, k]]
            dst_fid = flight_ids[ei[1, k]]
            G.add_edge(src_fid, dst_fid, weight=float(ew[k]))

        pos = nx.spring_layout(G, seed=42, k=2.2)

        edge_x = []
        edge_y = []
        for edge in G.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.7, color="rgba(160, 160, 160, 0.4)"),
            hoverinfo="none",
            mode="lines"
        )

        node_x = []
        node_y = []
        node_text = []
        node_hover = []
        node_colors = []
        node_sizes = []

        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            data = G.nodes[node]
            d = data["delay"]
            node_colors.append(d)
            node_sizes.append(15 + min(d / 4.0, 20))
            node_text.append(data["callsign"])

            hover_html = (
                f"<b>✈️ Penerbangan: {data['callsign']} ({data['tail']})</b><br>"
                f"<b>Rute:</b> {data['origin']} ➔ {data['dest']}<br>"
                f"<b>Waktu:</b> {data['dep']} ➔ {data['arr']} (Jadwal: {data['sched_dep']})<br>"
                f"<b>Total Delay:</b> {d} menit (Primer: {data['prim_delay']}m)<br>"
                f"<b>Penumpang:</b> {data['pax']} pax<br>"
                f"<b>Status:</b> {data['status']}<br>"
                f"<b>Derajat Konflik:</b> {len(G.edges(node))} relasi sisi"
            )
            node_hover.append(hover_html)

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            hoverinfo="text",
            text=node_text,
            textposition="top center",
            textfont=dict(size=9),
            hovertext=node_hover,
            marker=dict(
                showscale=True,
                colorscale="RdYlGn_r",
                color=node_colors,
                size=node_sizes,
                colorbar=dict(
                    thickness=14,
                    title="Delay (menit)",
                    xanchor="left"
                ),
                line=dict(width=1.5, color="#1e1e24")
            )
        )

        fig_net = go.Figure(
            data=[edge_trace, node_trace],
            layout=go.Layout(
                title=dict(text="<b>Peta Jaringan Konflik Penerbangan (Weighted Conflict Graph)</b>", font=dict(size=15)),
                showlegend=False,
                hovermode="closest",
                margin=dict(b=20, l=15, r=15, t=45),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=650
            )
        )
        st.plotly_chart(fig_net, use_container_width=True)
        st.caption(f"Grafik memuat {G.number_of_nodes()} simpul penerbangan dan {G.number_of_edges()} relasi konflik operasional.")

# Fitur: Visualisasi Tab 4 - Tabel Komparasi Jadwal Before vs After GAT-PPO
# Deskripsi: Menyajikan perbandingan jadwal sebelum mitigasi vs sesudah optimasi GAT-PPO    
# KALKULASI SETIAP KOLOM TABEL:
# - Flight        : Kode penerbangan (callsign)
# - Route         : origin → destination
# - Tail (Before) : Nomor pesawat sebelum optimasi
# - Tail (After)  : Nomor pesawat sesudah optimasi (berubah jika Aircraft Swap diambil)
# - Dep Before    : Waktu keberangkatan aktual sebelum mitigasi (format HH:MM)
# - Dep After     : Waktu keberangkatan aktual sesudah mitigasi GAT-PPO (format HH:MM)
# - Delay Before  : Menit delay awal pada skenario terdisrupsi
# - Delay After   : Menit delay akhir setelah penerapan tindakan GAT-PPO
# - Action        : Klasifikasi tindakan perbaikan jadwal yang diputuskan model:
#                   * ✈️ Aircraft Swap : Tukar armada pesawat untuk memutus rantai delay
#                   * ⏰ Retime +X min : Penyesuaian mundur jadwal keberangkatan
#                   * 🛑 Ground Hold   : Penahanan singkat pesawat di darat
#                   * ✅ Keep          : Mempertahankan jadwal yang sudah efisien
with tab4:
    before_path = os.path.join(OUTPUT_DIR, "schedule_before.csv")
    after_path = os.path.join(OUTPUT_DIR, "schedule_after_ppo.csv")

    if os.path.exists(before_path) and os.path.exists(after_path):
        df_before = pd.read_csv(before_path)
        df_after = pd.read_csv(after_path)

        # Logika deteksi tindakan mitigasi yang diambil oleh model GAT-PPO
        actions_taken = []
        for i in range(len(df_before)):
            dep_diff = df_after.iloc[i]["actual_departure"] - df_before.iloc[i]["actual_departure"]
            tail_changed = df_before.iloc[i]["tail_number"] != df_after.iloc[i]["tail_number"]
            if tail_changed:
                actions_taken.append("✈️ Aircraft Swap")
            elif dep_diff >= 55:
                actions_taken.append("⏰ Retime +60min")
            elif dep_diff >= 25:
                actions_taken.append("⏰ Retime +30min")
            elif dep_diff >= 10:
                actions_taken.append("⏰ Retime +15min")
            elif dep_diff > 0:
                actions_taken.append("🛑 Ground Hold")
            else:
                actions_taken.append("✅ Keep")

        comparison = pd.DataFrame({
            "Flight": df_before["callsign"],
            "Route": df_before["origin"] + "→" + df_before["destination"],
            "Tail (Before)": df_before["tail_number"],
            "Tail (After)": df_after["tail_number"],
            "Dep Before": df_before["actual_departure"].apply(lambda m: f"{int(m//60):02d}:{int(m%60):02d}"),
            "Dep After": df_after["actual_departure"].apply(lambda m: f"{int(m//60):02d}:{int(m%60):02d}"),
            "Delay Before": df_before["total_delay"],
            "Delay After": df_after["total_delay"],
            "Action": actions_taken,
        })

        # Highlight baris yang mengalami perubahan/tindakan perbaikan
        def highlight_action(row):
            if row["Action"] != "✅ Keep":
                return ["background-color: #fef08a; color: #000000; font-weight: bold;"] * len(row)
            return [""] * len(row)

        st.dataframe(comparison.style.apply(highlight_action, axis=1),
                     use_container_width=True, height=500)

        # Fitur: Metric Before vs After Delay Summary
        # Kalkulasi: df_before['total_delay'].sum() vs df_after['total_delay'].sum()
        col1, col2 = st.columns(2)
        col1.metric("Delay Before (total)", f"{df_before['total_delay'].sum():.0f} min")
        col2.metric("Delay After GAT-PPO", f"{df_after['total_delay'].sum():.0f} min",
                     delta=f"{df_after['total_delay'].sum() - df_before['total_delay'].sum():.0f} min")
    else:
        st.info("Run evaluate.py first to generate schedule comparisons.")

# Fitur: Footer Sistem Informasi Rescheduling GAT-DRL
st.divider()
st.markdown("""
<div style="text-align: center; color: gray;">
<small>GAT-DRL Flight Rescheduling System | Graph Attention Network + Proximal Policy Optimization<br>
Based on: "Optimasi Penjadwalan Penerbangan Real-Time Berbasis Metode Graph Attention Network"</small>
</div>
""", unsafe_allow_html=True)
