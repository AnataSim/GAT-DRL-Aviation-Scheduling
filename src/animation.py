"""
animation.py – UI Animation Components for GAT-DRL Aviation Dashboard
======================================================================
Contains modular visual animation scripts and components:
1. Number Scramble Animation:
   - Rapid 0-9 random looping that locks digits progressively from left
     to right across the 4 status columns:
     * Kolom 1 (paling kiri  - Total Flights)   : 0.8 detik (800ms) - Selesai paling cepat
     * Kolom 2 (kiri 2       - Delayed Flights) : 1.8 detik (1800ms)
     * Kolom 3 (kanan 1      - Total Delay)     : 3.0 detik (3000ms)
     * Kolom 4 (paling kanan - Airports)        : 4.5 detik (4500ms) - Selesai paling lambat
   - Makin kiri makin cepat, makin kanan makin lambat (diurutkan berdasarkan posisi visual .left).
   - Digit dalam masing-masing angka juga mengunci dari digit kiri ke digit kanan secara progresif.
   - Font dijamin identik (inherit font, tabular-nums agar angka stabil tanpa getar).

2. Comparative Count-Up Animation (Dari 0 Ke Atas Sampai Angka Aslinya):
   - Menggerakkan angka dari 0 bergulir naik ke atas (count-up) hingga mencapai angka target sebenarnya.
   - Menggunakan kurva perlambatan halus (ease-out cubic) dengan durasi 1.6 detik.
   - Mendukung format desimal (24.1%, 100.0%), integer (5x), sufiks ("% delay reduction", "x faster"),
     serta animasi delta (misal: ↓ -260 min, ↑ 1090.8 ms).

3. Scroll Graph Animation:
   - Mendeteksi saat grafik Plotly di-scroll masuk ke viewport (IntersectionObserver).
   - Memunculkan bar grafik secara berurutan: bar 1, bar 2, bar 3, bar 4, dst (staggered cascade).
   - Masing-masing bar menganimasikan panjangnya tumbuh dari kiri ke kanan (left-to-right unrolling).
"""

import streamlit.components.v1 as components


def render_metric_scramble(n_flights, n_delayed, total_delay, n_airports):
    """
    Animasi angka acak (scramble) untuk 4 metrik status jadwal penerbangan.
    Aturan waktu:
    - Kolom 1 (paling kiri  - Total Flights)   : 0.8s (selesai paling awal)
    - Kolom 2 (kiri 2       - Delayed Flights) : 1.8s
    - Kolom 3 (kanan 1      - Total Delay)     : 3.0s
    - Kolom 4 (paling kanan - Airports)        : 4.5s (selesai paling lambat)
    """
    scramble_js = f"""
    <script>
    (function() {{
        function getTargetDocument() {{
            try {{
                if (window.parent && window.parent.document) {{
                    return window.parent.document;
                }}
            }} catch(e) {{}}
            return document;
        }}

        function findStatusCards(doc) {{
            const allMetrics = Array.from(doc.querySelectorAll('[data-testid="stMetric"]'));
            if (!allMetrics || allMetrics.length < 4) return null;

            // Cari spesifik berdasarkan teks label kartu metrik
            function getByLabel(keyword) {{
                return allMetrics.find(m => {{
                    const lbl = m.querySelector('[data-testid="stMetricLabel"]');
                    return lbl && lbl.innerText.trim().toLowerCase().includes(keyword.toLowerCase());
                }});
            }}

            const c1 = getByLabel("total flights");
            const c2 = getByLabel("delayed flights");
            const c3 = getByLabel("total delay");
            const c4 = getByLabel("airports");

            if (c1 && c2 && c3 && c4) {{
                return [c1, c2, c3, c4];
            }}

            // Fallback: Urutkan 4 kartu pertama secara fisik dari kiri ke kanan berdasarkan posisi koordinat .left
            const top4 = allMetrics.slice(0, 4);
            top4.sort((a, b) => {{
                const rA = a.getBoundingClientRect();
                const rB = b.getBoundingClientRect();
                return rA.left - rB.left;
            }});
            return top4;
        }}

        function initScramble() {{
            const doc = getTargetDocument();
            let attempts = 0;
            const poll = setInterval(() => {{
                attempts++;
                const cards = findStatusCards(doc);
                if (cards && cards.length >= 4) {{
                    clearInterval(poll);

                    // Konfigurasi waktu: Makin kiri makin cepat, makin kanan makin lambat
                    const items = [
                        {{ card: cards[0], val: "{n_flights}", dur: 800 }},    // Kolom 1 (paling kiri)   : 0.8s
                        {{ card: cards[1], val: "{n_delayed}", dur: 1800 }},   // Kolom 2                 : 1.8s
                        {{ card: cards[2], val: "{total_delay}", dur: 3000 }}, // Kolom 3                 : 3.0s
                        {{ card: cards[3], val: "{n_airports}", dur: 4500 }}   // Kolom 4 (paling kanan)  : 4.5s
                    ];

                    items.forEach((item) => {{
                        scrambleCard(item.card, item.val, item.dur);
                    }});
                }} else if (attempts > 80) {{
                    clearInterval(poll);
                }}
            }}, 30);
        }}

        function scrambleCard(cardElement, finalValue, duration) {{
            const targetStr = String(finalValue);
            const len = targetStr.length;
            const isDigit = (ch) => /\\d/.test(ch);

            const startTime = performance.now();
            
            // Waktu pembagian penguncian digit dari kiri ke kanan
            const initialRoll = Math.min(250, duration * 0.2);
            const lockWindow = duration - initialRoll;
            const lockStep = len > 1 ? (lockWindow / len) : 0;

            const interval = setInterval(() => {{
                // Ambil target node aktif di DOM secara dinamis (mencegah desinkronisasi React)
                const valContainer = cardElement.querySelector('[data-testid="stMetricValue"]');
                if (!valContainer) return;
                const node = valContainer.querySelector('[data-testid="stMarkdownContainer"]') || valContainer.querySelector('div') || valContainer;

                node.style.fontVariantNumeric = "tabular-nums";
                node.style.fontFamily = "inherit";
                node.style.letterSpacing = "0.5px";

                const now = performance.now();
                const elapsed = now - startTime;

                let html = "";
                let allLocked = true;

                for (let i = 0; i < len; i++) {{
                    const char = targetStr[i];
                    if (!isDigit(char)) {{
                        html += char;
                        continue;
                    }}

                    // Digit kiri mengunci duluan, digit kanan mengunci belakangan
                    const lockTime = len === 1 ? duration : (initialRoll + (i + 1) * lockStep);

                    if (elapsed >= lockTime) {{
                        html += '<span style="font-family: inherit; font-size: inherit; font-weight: inherit; color: inherit; opacity: 1;">' + char + '</span>';
                    }} else {{
                        allLocked = false;
                        // Acak digit 0-9 dan pastikan tidak sama persis dengan angka final saat fase acak
                        let rand = Math.floor(Math.random() * 9);
                        const numChar = parseInt(char);
                        if (!isNaN(numChar) && rand >= numChar) {{
                            rand = (rand + 1) % 10;
                        }}
                        html += '<span style="font-family: inherit; font-size: inherit; font-weight: inherit; color: #38bdf8; opacity: 0.95;">' + rand + '</span>';
                    }}
                }}

                node.innerHTML = html;

                if (allLocked || elapsed >= duration + 50) {{
                    clearInterval(interval);
                    node.innerText = targetStr;
                }}
            }}, 35);
        }}

        initScramble();
    }})();
    </script>
    """
    components.html(scramble_js, height=0)


def render_comparative_count_up():
    """
    Animasi Count-Up (Bergulir naik dari 0 ke atas sampai angka aslinya)
    untuk 3 kartu metrik hasil evaluasi komparasi:
    1. GAT-PPO vs Unoptimized (contoh: 0.0% -> 24.1% delay reduction)
    2. Speed vs GA            (contoh: 0x -> 5x faster)
    3. Constraint Satisfaction (contoh: 0.0% -> 100.0%)
    Termasuk animasi count-up pada angka delta di bawahnya!
    """
    countup_js = """
    <script>
    (function() {
        function getTargetDoc() {
            try {
                if (window.parent && window.parent.document) {
                    return window.parent.document;
                }
            } catch(e) {}
            return document;
        }

        function findComparativeCards(doc) {
            const allMetrics = Array.from(doc.querySelectorAll('[data-testid="stMetric"]'));
            const targets = [];
            const keywords = ["gat-ppo vs unoptimized", "speed vs ga", "constraint satisfaction"];

            keywords.forEach((kw) => {
                const found = allMetrics.find((m) => {
                    const lbl = m.querySelector('[data-testid="stMetricLabel"]');
                    return lbl && lbl.innerText.trim().toLowerCase().includes(kw);
                });
                if (found) targets.push(found);
            });

            return targets;
        }

        function parseMetric(text) {
            const match = text.match(/^([^\\d]*)([\\d,]+(?:\\.\\d+)?)(.*)$/);
            if (!match) return null;
            const prefix = match[1];
            const numStr = match[2].replace(/,/g, '');
            const num = parseFloat(numStr);
            const suffix = match[3];
            const decimals = numStr.includes('.') ? numStr.split('.')[1].length : 0;
            return { prefix, num, suffix, decimals };
        }

        function parseDelta(text) {
            const match = text.match(/^([^\\d\\-+]*)([-+]?)([\\d,]+(?:\\.\\d+)?)(.*)$/);
            if (!match) return null;
            const arrow = match[1];
            const sign = match[2];
            const numStr = match[3].replace(/,/g, '');
            const num = parseFloat(numStr);
            const suffix = match[4];
            const decimals = numStr.includes('.') ? numStr.split('.')[1].length : 0;
            return { arrow, sign, num, suffix, decimals };
        }

        function animateCardCountUp(card, staggerDelay) {
            setTimeout(() => {
                const valContainer = card.querySelector('[data-testid="stMetricValue"]');
                if (!valContainer) return;
                const valNode = valContainer.querySelector('[data-testid="stMarkdownContainer"]') ||
                                 valContainer.querySelector('div') ||
                                 valContainer;

                const origValText = valNode.innerText.trim();
                const parsedVal = parseMetric(origValText);
                if (!parsedVal) return;

                valNode.style.fontVariantNumeric = "tabular-nums";
                valNode.style.fontFamily = "inherit";

                // Deteksi delta bila ada
                const deltaContainer = card.querySelector('[data-testid="stMetricDelta"]');
                let deltaNode = null;
                let parsedDelta = null;
                let origDeltaText = "";
                if (deltaContainer) {
                    deltaNode = deltaContainer.querySelector('div') || deltaContainer;
                    origDeltaText = deltaNode.innerText.trim();
                    parsedDelta = parseDelta(origDeltaText);
                    if (deltaNode) {
                        deltaNode.style.fontVariantNumeric = "tabular-nums";
                        deltaNode.style.fontFamily = "inherit";
                    }
                }

                const duration = 1600; // 1.6s animasi bergulir naik dari 0 ke atas
                const startTime = performance.now();

                const timer = setInterval(() => {
                    const elapsed = performance.now() - startTime;
                    const progress = Math.min(1, elapsed / duration);
                    // Ease-out cubic: bergulir cepat dari 0, lalu melambat secara halus di angka target
                    const eased = 1 - Math.pow(1 - progress, 3);

                    // Update Nilai Utama: 0 -> Nilai Asli
                    const curVal = (parsedVal.num * eased).toFixed(parsedVal.decimals);
                    valNode.innerText = `${parsedVal.prefix}${curVal}${parsedVal.suffix}`;

                    // Update Nilai Delta: 0 -> Nilai Delta Asli
                    if (parsedDelta && deltaNode) {
                        const curDelta = (parsedDelta.num * eased).toFixed(parsedDelta.decimals);
                        deltaNode.innerText = `${parsedDelta.arrow}${parsedDelta.sign}${curDelta}${parsedDelta.suffix}`;
                    }

                    if (progress >= 1) {
                        clearInterval(timer);
                        valNode.innerText = origValText;
                        if (deltaNode && origDeltaText) {
                            deltaNode.innerText = origDeltaText;
                        }
                    }
                }, 25);
            }, staggerDelay);
        }

        function initCountUp() {
            const doc = getTargetDoc();
            const observer = new IntersectionObserver((entries) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        const card = entry.target;
                        if (card.dataset.countedUp === "true") return;
                        card.dataset.countedUp = "true";

                        const delay = parseInt(card.dataset.staggerDelay || "0");
                        animateCardCountUp(card, delay);
                    }
                });
            }, { threshold: 0.15 });

            function bindCards() {
                const cards = findComparativeCards(doc);
                cards.forEach((card, idx) => {
                    card.dataset.staggerDelay = String(idx * 180); // Stagger cascade dari kiri ke kanan (0ms, 180ms, 360ms)
                    observer.observe(card);
                });
            }

            let attempts = 0;
            const poller = setInterval(() => {
                attempts++;
                bindCards();
                if (attempts > 30) clearInterval(poller);
            }, 80);
        }

        initCountUp();
    })();
    </script>
    """
    components.html(countup_js, height=0)


# Alias untuk kompatibilitas ke belakang
render_comparative_metric_scramble = render_comparative_count_up

# Import engine animasi grafik khusus dari file modular src/graph_animation.py
from src.graph_animation import render_all_graph_animations

# Alias untuk kompatibilitas ke belakang
render_scroll_graph_animation = render_all_graph_animations
