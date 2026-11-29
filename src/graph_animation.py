"""
graph_animation.py – Modular Graph & Network Animations for GAT-DRL Aviation Dashboard
========================================================================================
Dedicated animation engine for all visualization graphs outside app.py:

1. Weighted Conflict Graph G = (V, E, W):
   - Simpul lingkaran penerbangan muncul DULUAN berurutan dari HIJAU ke MERAH
     mengikuti durasi delay (menit). Simpul hijau (on-time 0m) muncul pertama kali,
     disusul kuning/oranye, lalu merah (delay parah) dengan efek pop-in scale spring bounce.
     Label nomor penerbangan (callsign) ikut muncul bersama lingkaran.
   - SETELAH lingkaran terbentuk, garis jaringan koneksi konflik (edges) menggambar
     dirinya sendiri (stroke-dashoffset drawing) menghubungkan antar-simpul.

2. Vertical Bar Charts (Total Delay, Inference Speed, Delay Reduction Performance):
   - Masing-masing bar meluncur tumbuh tegak dari BAWAH ke ATAS (scaleY bottom-to-top).
   - Diurutkan dari kiri ke kanan (Unoptimized -> Genetic Algorithm -> GAT-PPO).
   - Terpicu otomatis saat di-scroll maupun saat pengguna memilih menu tab ("pas pilih menu").

3. Radar / Polar Spider Chart (Multi-Metric Radar Comparison):
   - Mekar mengembang dari TITIK TENGAH ke UJUNG LUAR (center-to-edge radial unroll).

4. Reward Convergence Curve (Tab 1):
   - Garis kurva pembelajaran membuka mulus menggambar dari KIRI ke KANAN sepanjang sumbu x.

5. Horizontal Stacked Bar Charts (Rincian Delay Tiap Penerbangan):
   - Muncul berurutan dari bar paling ATAS ke bar BAWAH (descending top-to-bottom).
   - Masing-masing bar memanjang tumbuh dari KIRI ke KANAN.
"""

import streamlit.components.v1 as components


def render_all_graph_animations():
    """
    Injeksi skrip animasi visualisasi grafik Plotly.
    Dijalankan secara reaktif saat grafik di-scroll maupun saat tab menu diklik.
    """
    graph_js = r"""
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

        function setupAllGraphAnimations() {
            const doc = getTargetDoc();

            const chartObserver = new IntersectionObserver((entries) => {
                entries.forEach((entry) => {
                    if (entry.isIntersecting) {
                        const chart = entry.target;
                        triggerChartAnimation(chart);
                    }
                });
            }, {
                root: null,
                threshold: 0.05,
                rootMargin: "0px 0px -20px 0px"
            });

            function getChartTitle(chart) {
                if (chart.layout && chart.layout.title) {
                    const t = chart.layout.title.text || chart.layout.title;
                    if (typeof t === 'string' && t.trim().length > 0) {
                        return t.replace(/<[^>]*>/g, '').trim().toLowerCase();
                    }
                }
                const titleEl = chart.querySelector('.infolayer .g-gtitle text, text.gtitle, .gtitle text, .gtitle');
                if (titleEl) {
                    return (titleEl.textContent || titleEl.innerText || "").replace(/<[^>]*>/g, '').trim().toLowerCase();
                }
                return "";
            }

            function getChartType(chart) {
                const title = getChartTitle(chart);

                if (title.includes("konflik") || title.includes("conflict")) {
                    return "conflict";
                }
                if (title.includes("radar") || chart.querySelector('.polarlayer .polar, .trace.scatterpolar')) {
                    return "radar";
                }
                if (title.includes("network delay") || title.includes("speed comparison") || title.includes("delay reduction")) {
                    return "vertical_bar";
                }
                if (title.includes("reward convergence")) {
                    return "line";
                }
                if (title.includes("rincian") || title.includes("akumulasi")) {
                    return "horizontal_bar";
                }
                if (chart.querySelector('.trace.bars')) {
                    return "vertical_bar";
                }
                if (chart.querySelector('.trace.scatter path.js-line')) {
                    return "line";
                }
                return "horizontal_bar";
            }

            // =========================================================================
            // 1. CONFLICT GRAPH G = (V, E, W):
            // Lingkaran muncul duluan dari IJO ke MERAH, lalu GARIS menggambar menghubungkan
            // =========================================================================
            function animateConflictGraph(chart) {
                const edgeLines = Array.from(chart.querySelectorAll('.trace:first-child path'));
                const nodeElements = Array.from(chart.querySelectorAll('.trace:nth-child(2) path.point, .scatterlayer path.point'));
                const textElements = Array.from(chart.querySelectorAll('.trace:nth-child(2) text'));

                if (nodeElements.length === 0) return;

                // Sembunyikan garis koneksi (edges) terlebih dahulu
                edgeLines.forEach((line) => {
                    const len = (line.getTotalLength && line.getTotalLength() > 0) ? line.getTotalLength() : 350;
                    line.dataset.lineLen = String(len);
                    line.style.strokeDasharray = len + ' ' + len;
                    line.style.strokeDashoffset = String(len);
                    line.style.opacity = '0';
                });

                // Sembunyikan simpul lingkaran penerbangan & teks (pertahankan posisi translate(x,y) asli Plotly)
                nodeElements.forEach((node) => {
                    const baseT = node.dataset.baseTransform || node.getAttribute('transform') || '';
                    if (baseT && !node.dataset.baseTransform) {
                        node.dataset.baseTransform = baseT;
                    }
                    node.style.transition = 'none';
                    node.style.transformOrigin = '0px 0px';
                    node.style.transform = baseT + ' scale(0)';
                    node.style.opacity = '0';
                });
                textElements.forEach((txt) => {
                    txt.style.transition = 'none';
                    txt.style.opacity = '0';
                });

                // Ambil data delay aktual dari Plotly marker
                const delays = (chart.data && chart.data[1] && chart.data[1].marker && Array.isArray(chart.data[1].marker.color))
                    ? chart.data[1].marker.color
                    : [];

                function getNodeScore(node, idx) {
                    if (delays.length > idx && typeof delays[idx] === 'number') {
                        return delays[idx];
                    }
                    const st = node.getAttribute('style') || '';
                    const m = st.match(/fill:\s*rgb\((\d+),\s*(\d+)/) || st.match(/rgb\((\d+),\s*(\d+)/);
                    if (m) {
                        return parseInt(m[1]) - parseInt(m[2]);
                    }
                    return 0;
                }

                // Susun dan urutkan simpul dari HIJAU (delay 0 / on-time) -> KUNING -> MERAH (delay parah)
                const items = nodeElements.map((node, i) => ({
                    node: node,
                    text: textElements[i] || null,
                    score: getNodeScore(node, i)
                }));
                items.sort((a, b) => a.score - b.score);

                // 1. Munculkan LINGKARAN DULUAN dari IJO ke MERAH dengan efek pop-in spring bounce
                setTimeout(() => {
                    items.forEach((item, idx) => {
                        const delay = Math.min(1700, idx * 24);
                        const baseT = item.node.dataset.baseTransform || item.node.getAttribute('transform') || '';

                        setTimeout(() => {
                            item.node.style.transformOrigin = '0px 0px';
                            item.node.style.transition = 'transform 0.45s cubic-bezier(0.34, 1.56, 0.64, 1), opacity 0.3s ease';
                            item.node.style.transform = baseT + ' scale(1)';
                            item.node.style.opacity = '0.85';

                            if (item.text) {
                                item.text.style.transition = 'opacity 0.35s ease 0.08s';
                                item.text.style.opacity = '1';
                            }
                        }, delay);
                    });
                }, 40);

                // 2. SETELAH lingkaran mulai terbentuk, GARIS KONEKSI menganimasikan diri menggambar dan menghubungkan simpul
                const linesStartDelay = Math.min(1100, items.length * 15);
                setTimeout(() => {
                    edgeLines.forEach((line, idx) => {
                        const lDelay = idx * 7;
                        setTimeout(() => {
                            line.style.transition = 'stroke-dashoffset 0.85s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.4s ease';
                            line.style.strokeDashoffset = '0';
                            line.style.opacity = '0.4';
                        }, lDelay);
                    });
                }, linesStartDelay);
            }

            // =========================================================================
            // 2. VERTICAL BAR CHART: Tumbuh Meluncur Melesat dari BAWAH ke ATAS
            // =========================================================================
            function animateVerticalBars(chart) {
                const bars = Array.from(chart.querySelectorAll('.trace.bars g.point path, .trace.bars path.point, .trace.bars path'));
                if (bars.length === 0) return;

                const textNodes = Array.from(chart.querySelectorAll('.bartext text, text.barpoint, .trace.bars text'));

                bars.forEach((bar) => {
                    bar.style.transition = 'none';
                    bar.style.transformBox = 'fill-box';
                    bar.style.transformOrigin = 'center bottom';
                    bar.style.transform = 'scaleY(0)';
                    bar.style.opacity = '0';
                });
                textNodes.forEach((txt) => {
                    txt.style.transition = 'none';
                    txt.style.opacity = '0';
                });

                // Urutkan bar dari kiri ke kanan (Unoptimized -> GA -> GAT-PPO)
                bars.sort((a, b) => a.getBoundingClientRect().left - b.getBoundingClientRect().left);

                setTimeout(() => {
                    bars.forEach((bar, idx) => {
                        const delay = idx * 130;

                        setTimeout(() => {
                            bar.style.transformBox = 'fill-box';
                            bar.style.transformOrigin = 'center bottom';
                            bar.style.transition = 'transform 0.85s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.35s ease';
                            bar.style.transform = 'scaleY(1)';
                            bar.style.opacity = '1';

                            if (textNodes[idx]) {
                                textNodes[idx].style.transition = 'opacity 0.45s ease 0.25s';
                                textNodes[idx].style.opacity = '1';
                            }
                        }, delay);
                    });
                }, 40);
            }

            // =========================================================================
            // 3. RADAR / POLAR CHART: Mekar dari TITIK TENGAH ke UJUNG LUAR (Center to Edge)
            // =========================================================================
            function animateRadarChart(chart) {
                const polarElements = chart.querySelectorAll('.polar, .polarlayer, .trace.scatterpolar, .trace.scatter');
                if (!polarElements || polarElements.length === 0) return;

                polarElements.forEach((el) => {
                    el.style.transformBox = 'fill-box';
                    el.style.transformOrigin = 'center center';
                    el.style.transform = 'scale(0)';
                    el.style.clipPath = 'circle(0% at 50% 50%)';
                    el.style.opacity = '0';
                });

                setTimeout(() => {
                    polarElements.forEach((el, idx) => {
                        setTimeout(() => {
                            el.style.transformBox = 'fill-box';
                            el.style.transformOrigin = 'center center';
                            el.style.transition = 'transform 0.95s cubic-bezier(0.16, 1, 0.3, 1), clip-path 0.95s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.45s ease';
                            el.style.transform = 'scale(1)';
                            el.style.clipPath = 'circle(75% at 50% 50%)';
                            el.style.opacity = '1';
                        }, idx * 120);
                    });
                }, 40);
            }

            // =========================================================================
            // 4. REWARD CONVERGENCE LINE: Menggambar dari KIRI ke KANAN sepanjang sumbu x
            // =========================================================================
            function animateLineChart(chart) {
                const lines = chart.querySelectorAll('.trace.scatter path.js-line, .lines path');
                if (!lines || lines.length === 0) return;

                lines.forEach((l) => {
                    const len = (l.getTotalLength && l.getTotalLength() > 0) ? l.getTotalLength() : 4500;
                    l.dataset.lineLen = String(len);
                    l.style.transition = 'none';
                    l.style.strokeDasharray = len + ' ' + len;
                    l.style.strokeDashoffset = String(len);
                    l.style.opacity = '0';
                });

                const plotArea = chart.querySelector('.scatterlayer') || chart.querySelector('.plot');
                if (plotArea) {
                    plotArea.style.transition = 'none';
                    plotArea.style.clipPath = 'inset(0 100% 0 0)';
                }

                setTimeout(() => {
                    if (plotArea) {
                        plotArea.style.transition = 'clip-path 1.5s cubic-bezier(0.16, 1, 0.3, 1)';
                        plotArea.style.clipPath = 'inset(0 0% 0 0)';
                    }

                    lines.forEach((l, idx) => {
                        const len = parseFloat(l.dataset.lineLen || (l.getTotalLength ? l.getTotalLength() : 4500));
                        const delay = idx * 160;

                        setTimeout(() => {
                            l.style.transition = 'stroke-dashoffset 1.4s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.3s ease';
                            l.style.strokeDashoffset = '0';
                            l.style.opacity = '1';
                        }, delay);
                    });
                }, 40);
            }

            // =========================================================================
            // 5. HORIZONTAL BAR CHART: Atas ke Bawah & Tumbuh dari Kiri ke Kanan
            // =========================================================================
            function animateHorizontalBars(chart) {
                const allBars = Array.from(chart.querySelectorAll('.trace.bars path, .trace.bars rect, .bars path'));
                if (allBars.length === 0) return;

                allBars.forEach((bar) => {
                    bar.style.transition = 'none';
                    bar.style.clipPath = 'inset(0 100% 0 0)';
                    bar.style.opacity = '0';
                });
                const textNodes = Array.from(chart.querySelectorAll('.bartext text, text.barpoint, .trace.bars text'));
                textNodes.forEach((txt) => {
                    txt.style.transition = 'none';
                    txt.style.opacity = '0';
                });

                allBars.sort((a, b) => a.getBoundingClientRect().top - b.getBoundingClientRect().top);

                const rows = [];
                let currentRow = [];
                let currentY = -9999;

                allBars.forEach((bar) => {
                    const rect = bar.getBoundingClientRect();
                    if (Math.abs(rect.top - currentY) > 6) {
                        if (currentRow.length > 0) rows.push(currentRow);
                        currentRow = [bar];
                        currentY = rect.top;
                    } else {
                        currentRow.push(bar);
                    }
                });
                if (currentRow.length > 0) rows.push(currentRow);

                setTimeout(() => {
                    rows.forEach((rowBars, rowIdx) => {
                        const delay = rowIdx * 75;

                        setTimeout(() => {
                            rowBars.forEach((bar) => {
                                bar.style.transition = 'clip-path 0.55s cubic-bezier(0.16, 1, 0.3, 1), opacity 0.35s ease';
                                bar.style.clipPath = 'inset(0 0% 0 0)';
                                bar.style.opacity = '1';
                            });

                            if (textNodes[rowIdx]) {
                                textNodes[rowIdx].style.transition = 'opacity 0.4s ease 0.15s';
                                textNodes[rowIdx].style.opacity = '1';
                            }
                        }, delay);
                    });
                }, 40);
            }

            // =========================================================================
            // TRIGGER & LIFECYCLE DISPATCHER
            // =========================================================================
            function triggerChartAnimation(chart) {
                const rect = chart.getBoundingClientRect();
                if (rect.width < 30 || rect.height < 30) return; // Belum terlihat di layar

                const now = Date.now();
                const lastRun = parseInt(chart.dataset.lastAnimRun || "0", 10);
                if (now - lastRun < 450) return;
                chart.dataset.lastAnimRun = String(now);

                const cType = getChartType(chart);
                const title = getChartTitle(chart);
                console.log('[ANIM ENGINE] Triggering:', cType, '| Title:', title);

                if (cType === "conflict") {
                    animateConflictGraph(chart);
                } else if (cType === "radar") {
                    animateRadarChart(chart);
                } else if (cType === "vertical_bar") {
                    animateVerticalBars(chart);
                } else if (cType === "line") {
                    animateLineChart(chart);
                } else {
                    animateHorizontalBars(chart);
                }
            }

            // =========================================================================
            // HOOK PLOTLY_AFTERPLOT: Menjamin Animasi Berjalan Saat Plotly Selesai Render
            // =========================================================================
            function bindChartHooks(chart) {
                if (typeof chart.on === 'function' && !chart.dataset.afterplotBound) {
                    chart.dataset.afterplotBound = "true";
                    chart.on('plotly_afterplot', () => {
                        triggerChartAnimation(chart);
                    });
                }
                chartObserver.observe(chart);
            }

            function scanCharts() {
                const charts = doc.querySelectorAll('[data-testid="stPlotlyChart"] .js-plotly-plot, .js-plotly-plot');
                charts.forEach((c) => {
                    bindChartHooks(c);
                });
            }

            // =========================================================================
            // RE-TRIGGER SAAT PENGGUNA MEMILIH MENU TAB ("PAS PILIH MENU")
            // =========================================================================
            function recheckAndAnimateVisibleCharts() {
                const charts = doc.querySelectorAll('[data-testid="stPlotlyChart"] .js-plotly-plot, .js-plotly-plot');
                charts.forEach((chart) => {
                    bindChartHooks(chart);
                    triggerChartAnimation(chart);
                });
            }

            doc.addEventListener('click', (e) => {
                const tabTarget = e.target.closest('[role="tab"], [data-baseweb="tab"], [data-testid="stTab"]');
                console.log('[ANIM ENGINE] Click detected on:', e.target.tagName, '| Tab target:', tabTarget ? tabTarget.innerText : 'null');
                if (tabTarget) {
                    setTimeout(recheckAndAnimateVisibleCharts, 120);
                    setTimeout(recheckAndAnimateVisibleCharts, 320);
                }
            });

            // Poller inisialisasi awal
            let attempts = 0;
            const poller = setInterval(() => {
                attempts++;
                scanCharts();
                if (attempts > 50) clearInterval(poller);
            }, 80);

            // Observer mutasi DOM untuk tab yang di-mount/unmount secara dinamis
            try {
                const mut = new MutationObserver(() => {
                    scanCharts();
                });
                mut.observe(doc.body, { childList: true, subtree: true });
            } catch(e) {}
        }

        setupAllGraphAnimations();
    })();
    </script>
    """
    components.html(graph_js, height=0)
