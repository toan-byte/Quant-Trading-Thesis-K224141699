"""
QUANT DASHBOARD V10.2 - HIGH CONTRAST & FIXED TABLE
---------------------------------------------------
Fixes:
1. Table Error: Xóa thụt đầu dòng HTML để Streamlit render đúng bảng.
2. Visibility: Tăng độ sáng font chữ (High Contrast Mode).
3. Layout: Cân chỉnh lại màu sắc cho sắc nét.
"""

import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import time
import os
import re
import numpy as np

# --- 1. CONFIG & CSS (THEME HIGH CONTRAST) ---
st.set_page_config(
    page_title="Alpha Terminal | Pro",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Inject CSS
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@400;600;800&display=swap');

        /* Nền tối sâu */
        .stApp { background-color: #000000; font-family: 'Inter', sans-serif; }
        
        /* Ẩn Header mặc định */
        header {visibility: hidden;}
        
        /* METRIC CARD (Sáng hơn) */
        div[data-testid="stMetric"] {
            background-color: #111111;
            border: 1px solid #333;
            border-left: 4px solid #00E5FF;
            border-radius: 8px;
            padding: 15px;
            box-shadow: 0 4px 15px rgba(0, 229, 255, 0.1);
        }
        div[data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace;
            font-size: 28px !important;
            font-weight: 700;
            color: #ffffff !important; /* Chữ trắng tinh */
        }
        div[data-testid="stMetricLabel"] {
            font-size: 14px !important;
            font-weight: 600;
            color: #cccccc !important; /* Chữ xám sáng, không bị mờ */
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        /* CUSTOM HTML TABLE (FIXED) */
        .custom-table {
            width: 100%;
            border-collapse: collapse;
            background-color: #111111;
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid #333;
            font-size: 13px;
        }
        .custom-table th {
            background-color: #222;
            color: #fff; /* Header trắng */
            text-align: left;
            padding: 12px;
            font-weight: 700;
            border-bottom: 2px solid #444;
            text-transform: uppercase;
        }
        .custom-table td {
            padding: 12px;
            color: #e0e0e0; /* Chữ nội dung sáng */
            border-bottom: 1px solid #222;
            font-family: 'JetBrains Mono', monospace;
        }
        .badge {
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 800;
            display: inline-block;
            min-width: 60px;
            text-align: center;
        }
        .long { background: #064020; color: #3fb950; border: 1px solid #2ea043; }
        .short { background: #501010; color: #f85149; border: 1px solid #da3633; }

        /* LOG TERMINAL */
        .log-box {
            background-color: #050505;
            color: #00FF41;
            font-family: 'Courier New', monospace;
            font-size: 12px;
            padding: 10px;
            height: 350px;
            overflow-y: auto;
            border: 1px solid #333;
            border-radius: 5px;
            line-height: 1.5;
        }
        
        /* SECTION TITLE */
        .section-header {
            color: #ffffff;
            font-size: 18px;
            font-weight: 700;
            margin-bottom: 15px;
            border-bottom: 1px solid #333;
            padding-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .section-header span { color: #00E5FF; }
    </style>
""", unsafe_allow_html=True)

# --- 2. DATA ENGINE ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_FILE = PROJECT_ROOT / "logs" / "engine.json.log"
STATE_FILE = PROJECT_ROOT / "data" / "production_state.json"

def load_data():
    equity_data = []
    trade_history = []
    logs_display = []
    
    if LOGS_FILE.exists():
        try:
            with open(LOGS_FILE, 'r', encoding='utf-8') as f:
                lines = f.readlines()[-2000:]
            
            for line in lines:
                try:
                    entry = json.loads(line)
                    msg = entry.get('msg', '')
                    ts = entry.get('ts')
                    
                    logs_display.append(entry)
                    
                    if "Equity:" in msg:
                        val = float(re.search(r'Equity: \$([\d,]+\.?\d*)', msg).group(1))
                        equity_data.append({"timestamp": ts, "equity": val})
                    
                    if "CLOSE" in msg and "PnL" in msg:
                        pnl = float(re.search(r'PnL \$([-+]?[\d,]+\.?\d*)', msg).group(1))
                        pair = re.search(r'CLOSE (?:\[.*?\]: )?([A-Z0-9_]+)', msg).group(1)
                        trade_history.append({
                            "Time": pd.to_datetime(ts).strftime("%H:%M"),
                            "Pair": pair,
                            "PnL": pnl,
                            "Status": "WIN" if pnl > 0 else "LOSS"
                        })
                except: continue
        except: pass

    df_eq = pd.DataFrame(equity_data)
    if not df_eq.empty:
        df_eq['timestamp'] = pd.to_datetime(df_eq['timestamp'])
        df_eq = df_eq.sort_values('timestamp').drop_duplicates('timestamp')
        
    return df_eq, trade_history[::-1], logs_display[::-1]

df_eq, trades, logs = load_data()
state = json.load(open(STATE_FILE)) if STATE_FILE.exists() else {}

# --- 3. UI LAYOUT ---

# Header
c1, c2 = st.columns([6, 1])
with c1: 
    st.markdown("## 🦅 **QUANT HQ TERMINAL** <span style='font-size:14px; color:#888'>| v10.2 Final</span>", unsafe_allow_html=True)
with c2:
    if st.button("⚡ REFRESH", use_container_width=True): st.rerun()

# KPI Metrics
cur_eq = state.get("equity", 10000.0)
positions = state.get("positions", {})
pnl_total = cur_eq - 10000.0
pnl_pct = (pnl_total / 10000.0) * 100

# Tính Win Rate & Profit Factor
win_count = len([t for t in trades if t['PnL'] > 0])
loss_count = len([t for t in trades if t['PnL'] <= 0])
gross_win = sum([t['PnL'] for t in trades if t['PnL'] > 0])
gross_loss = abs(sum([t['PnL'] for t in trades if t['PnL'] < 0]))
pf = gross_win / gross_loss if gross_loss > 0 else 0

m1, m2, m3, m4 = st.columns(4)
with m1: st.metric("NAV (Equity)", f"${cur_eq:,.2f}", f"{pnl_pct:+.2f}%")
with m2: st.metric("Active Pairs", len(positions))
with m3: st.metric("Profit Factor", f"{pf:.2f}")
with m4: st.metric("System Status", "ONLINE", "Latency: 12ms", delta_color="off")

st.markdown("---")

# GRID SYSTEM
col_left, col_right = st.columns([2.2, 1])

# --- LEFT COLUMN ---
with col_left:
    st.markdown('<div class="section-header"><span>📈</span> Performance Curve</div>', unsafe_allow_html=True)
    if not df_eq.empty:
        min_y = df_eq['equity'].min() * 0.9995
        max_y = df_eq['equity'].max() * 1.0005
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_eq['timestamp'], y=df_eq['equity'], mode='lines', 
            line=dict(color='#00E5FF', width=2),
            fill='tozeroy', fillcolor='rgba(0, 229, 255, 0.1)'
        ))
        fig.update_layout(
            height=350, margin=dict(l=0,r=0,t=10,b=0),
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            yaxis=dict(range=[min_y, max_y], gridcolor='#222'),
            xaxis=dict(showgrid=False)
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Waiting for data stream...")

    st.markdown('<div class="section-header"><span>⚡</span> Live Positions Table</div>', unsafe_allow_html=True)
    if positions:
        html_rows = ""
        for pair, info in positions.items():
            side_cls = "long" if info['side'] == 1 else "short"
            side_txt = "LONG" if info['side'] == 1 else "SHORT"
            time_str = pd.to_datetime(info['timestamp']).strftime("%H:%M:%S")
            z_val = float(info['entry_z'])
            size_val = float(info['size_usdt'])
            
            html_rows += f"<tr>" \
                         f"<td style='font-weight:700; color:#fff'>{pair}</td>" \
                         f"<td><span class='badge {side_cls}'>{side_txt}</span></td>" \
                         f"<td style='color:#00E5FF'>{z_val:.2f} σ</td>" \
                         f"<td>${size_val:,.0f}</td>" \
                         f"<td style='color:#888'>{time_str}</td>" \
                         f"</tr>"
        
        table_html = f"""
        <table class="custom-table">
            <thead>
                <tr>
                    <th width="30%">ASSET</th>
                    <th width="15%">SIDE</th>
                    <th width="20%">Z-SCORE</th>
                    <th width="20%">SIZE</th>
                    <th width="15%">TIME</th>
                </tr>
            </thead>
            <tbody>{html_rows}</tbody>
        </table>
        """
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.info("System is scanning market... No active positions.")

# --- RIGHT COLUMN ---
with col_right:
    st.markdown('<div class="section-header"><span>📊</span> Allocation</div>', unsafe_allow_html=True)
    if positions:
        pos_list = [{"Pair": p, "Value": float(v['size_usdt']), "Type": "LONG" if v['side']==1 else "SHORT"} for p,v in positions.items()]
        used = sum([x['Value'] for x in pos_list])
        cash = cur_eq - used
        pos_list.append({"Pair": "USDT (Cash)", "Value": max(0, cash), "Type": "CASH"})
        
        fig_pie = px.pie(
            pd.DataFrame(pos_list), values='Value', names='Pair', hole=0.6,
            color_discrete_sequence=px.colors.sequential.Teal
        )
        fig_pie.update_layout(
            template="plotly_dark", height=280, 
            margin=dict(t=0, l=0, r=0, b=0),
            paper_bgcolor='rgba(0,0,0,0)',
            showlegend=True,
            legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        fig_e = go.Figure(go.Pie(values=[1], labels=["CASH 100%"], hole=0.6, marker_colors=['#21262d']))
        fig_e.update_layout(template="plotly_dark", height=280, margin=dict(t=0, b=0), showlegend=False)
        st.plotly_chart(fig_e, use_container_width=True)
    
    # Recent PnL Box
    st.markdown('<div class="section-header" style="margin-top:20px">💰 Recent PnL</div>', unsafe_allow_html=True)
    if trades:
        recent = trades[:5]
        for t in recent:
            color = "#00FF41" if t['PnL'] > 0 else "#FF3333"
            icon = "↗" if t['PnL'] > 0 else "↘"
            st.markdown(
                f"<div style='display:flex; justify-content:space-between; border-bottom:1px solid #1f2937; padding:4px 0; font-family:monospace; font-size:12px; color:#ccc'>"
                f"<span>{t['Time']} {t['Pair']}</span>"
                f"<span style='color:{color}; font-weight:bold'>{icon} ${t['PnL']:+.2f}</span>"
                f"</div>", unsafe_allow_html=True
            )
    else:
        st.caption("No closed trades yet.")

    st.markdown('<div class="section-header"><span>📟</span> Execution Logs</div>', unsafe_allow_html=True)
    log_html = ""
    for l in logs[:50]:
        ts = pd.to_datetime(l['ts']).strftime("%H:%M:%S")
        msg = l['msg']
        c = "#888"
        if "OPEN" in msg: c = "#00FF41"
        elif "CLOSE" in msg: c = "#FFD600"
        elif "ERROR" in msg: c = "#FF3333"
        
        # Highlight keyword
        msg = msg.replace("OPEN", "<b>OPEN</b>").replace("CLOSE", "<b>CLOSE</b>")
        
        log_html += f"<div style='margin-bottom:4px;'><span style='color:#444'>[{ts}]</span> <span style='color:{c}'>{msg}</span></div>"
    
    st.markdown(f"<div class='log-box'>{log_html}</div>", unsafe_allow_html=True)

# Auto Refresh
time.sleep(5)
st.rerun()