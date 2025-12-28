import streamlit as st
import pandas as pd
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from datetime import datetime
import time
import os
import re
import numpy as np
import math

# --- 1. CONFIGURATION ---
st.set_page_config(
    page_title="AlphaQuant | Fund Terminal",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ULTRA DARK THEME CSS
st.markdown("""
    <style>
        .stApp { background-color: #050505; font-family: 'Roboto Mono', monospace; }
        
        /* Metric Box */
        div[data-testid="stMetric"] {
            background-color: #111;
            border: 1px solid #333;
            border-left: 3px solid #00FF41;
            padding: 15px;
            border-radius: 6px;
            box-shadow: 0 0 15px rgba(0, 255, 65, 0.05);
        }
        div[data-testid="stMetricValue"] { color: #fff !important; font-size: 24px !important; font-weight: 700; }
        div[data-testid="stMetricLabel"] { color: #888 !important; font-size: 11px !important; letter-spacing: 1px; }
        
        /* Custom Table */
        .trade-table { width: 100%; border-collapse: collapse; font-size: 12px; color: #ddd; }
        .trade-table th { text-align: left; padding: 12px; background: #161616; border-bottom: 2px solid #333; color: #888; text-transform: uppercase; }
        .trade-table td { padding: 10px; border-bottom: 1px solid #222; font-family: 'Consolas'; }
        .badge { padding: 3px 8px; border-radius: 4px; font-weight: bold; font-size: 10px; }
        .long { background: #002200; color: #00FF41; border: 1px solid #005500; }
        .short { background: #220000; color: #FF3333; border: 1px solid #550000; }
        
        /* Terminal */
        .terminal {
            background-color: #000;
            border: 1px solid #333;
            border-radius: 4px;
            padding: 10px;
            height: 350px;
            overflow-y: auto;
            font-family: 'Courier New', monospace;
            font-size: 11px;
            color: #ccc;
            box-shadow: inset 0 0 20px #111;
        }
    </style>
""", unsafe_allow_html=True)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGS_FILE = PROJECT_ROOT / "logs" / "engine.json.log"
STATE_FILE = PROJECT_ROOT / "data" / "production_state.json"

# --- 2. DATA ENGINE ---
def load_data():
    equity_data = []
    pnl_history = []
    logs_display = []
    
    if LOGS_FILE.exists():
        try:
            with open(LOGS_FILE, 'r', encoding='utf-8') as f:
                lines = f.readlines()[-5000:]
            
            for line in lines:
                try:
                    entry = json.loads(line)
                    msg, ts = entry.get('msg', ''), entry.get('ts')
                    logs_display.append(entry)
                    
                    if "Equity:" in msg:
                        val = float(re.search(r'Equity: \$([\d,]+\.?\d*)', msg).group(1))
                        equity_data.append({"timestamp": ts, "equity": val})
                    
                    if "CLOSE" in msg and "PnL" in msg:
                        pnl = float(re.search(r'PnL \$([-+]?[\d,]+\.?\d*)', msg).group(1))
                        equity_data.append({"timestamp": ts, "equity": equity_data[-1]['equity'] if equity_data else 10000}) 
                        pnl_history.append({"timestamp": ts, "pnl": pnl})
                except: continue
        except: pass

    df_eq = pd.DataFrame(equity_data)
    if not df_eq.empty:
        df_eq['timestamp'] = pd.to_datetime(df_eq['timestamp'])
        df_eq = df_eq.drop_duplicates('timestamp', keep='last')
        
    df_pnl = pd.DataFrame(pnl_history)
    
    return df_eq, df_pnl, logs_display[::-1]

def load_state():
    if not STATE_FILE.exists(): return None
    try:
        with open(STATE_FILE, 'r') as f: return json.load(f)
    except: return None

df_eq, df_pnl, logs = load_data()
state = load_state()

# --- 3. METRICS CALCULATION ---
current_equity = state.get("equity", 10000.0) if state else 10000.0
positions = state.get("positions", {}) if state else {}
pnl_val = current_equity - 10000.0
pnl_pct = (pnl_val / 10000.0) * 100

# Advanced Metrics
max_dd = 0.0
pf = 0.0
win_rate = 0.0
wins_count = 0
loss_count = 0

if not df_eq.empty:
    peak = df_eq['equity'].cummax()
    dd = (df_eq['equity'] - peak) / peak
    max_dd = dd.min() * 100

if not df_pnl.empty:
    gross_win = df_pnl[df_pnl['pnl'] > 0]['pnl'].sum()
    gross_loss = abs(df_pnl[df_pnl['pnl'] < 0]['pnl'].sum())
    pf = gross_win / gross_loss if gross_loss > 0 else 99.9
    wins_count = len(df_pnl[df_pnl['pnl'] > 0])
    loss_count = len(df_pnl[df_pnl['pnl'] <= 0])
    win_rate = (wins_count / len(df_pnl)) * 100

# Health Check
is_online = False
if STATE_FILE.exists():
    if time.time() - os.path.getmtime(STATE_FILE) < 120: is_online = True

# --- 4. LAYOUT ---
c1, c2 = st.columns([3, 1])
with c1: st.markdown("## 🦅 ALPHA QUANT <span style='color:#555; font-size:18px'>// HEDGE FUND TERMINAL</span>", unsafe_allow_html=True)
with c2: 
    status = "🟢 ONLINE" if is_online else "🔴 STALLED"
    st.markdown(f"<h3 style='text-align:right; color:{'#00FF41' if is_online else '#FF3333'}'>{status}</h3>", unsafe_allow_html=True)

# Key Metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("NAV (Equity)", f"${current_equity:,.2f}", f"{pnl_pct:+.2f}%")
k2.metric("Max Drawdown", f"{max_dd:.2f}%", "Risk Limit: -5%", delta_color="inverse")
k3.metric("Profit Factor", f"{pf:.2f}", "Target: > 1.5")
k4.metric("Active Pairs", len(positions), "Monitoring")

st.markdown("---")

# --- TABS NAVIGATION ---
tab1, tab2 = st.tabs(["📈 MAIN DASHBOARD", "🔍 ANALYTICS PRO"])

# === TAB 1: MAIN DASHBOARD ===
with tab1:
    if not df_eq.empty:
        # Chart 1: Equity + Drawdown (Subplots)
        min_eq = df_eq['equity'].min()
        max_eq = df_eq['equity'].max()
        if min_eq == max_eq: 
            range_y = [min_eq * 0.9995, max_eq * 1.0005]
        else:
            diff = max_eq - min_eq
            range_y = [min_eq - diff*0.1, max_eq + diff*0.1]

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.7, 0.3])
        
        # Equity
        fig.add_trace(go.Scatter(x=df_eq['timestamp'], y=df_eq['equity'], mode='lines', name='Equity',
                                 line=dict(color='#00FF41', width=2), fill='tozeroy', fillcolor='rgba(0, 255, 65, 0.05)'), row=1, col=1)
        
        # Drawdown
        dd_series = (df_eq['equity'] - df_eq['equity'].cummax()) / df_eq['equity'].cummax() * 100
        fig.add_trace(go.Scatter(x=df_eq['timestamp'], y=dd_series, mode='lines', name='Drawdown',
                                 line=dict(color='#FF3333', width=1), fill='tozeroy', fillcolor='rgba(255, 51, 51, 0.2)'), row=2, col=1)
        
        fig.update_layout(template="plotly_dark", height=450, margin=dict(l=10, r=10, t=10, b=10),
                          paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', showlegend=False,
                          yaxis=dict(range=range_y, gridcolor='#222'), yaxis2=dict(title='DD %', gridcolor='#222'))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Waiting for data stream...")

    # Split View
    c_left, c_right = st.columns([1.8, 1.2])
    with c_left:
        st.markdown("### ⚡ Active Positions")
        if positions:
            rows = ""
            for pair, info in positions.items():
                side = "LONG" if info['side']==1 else "SHORT"
                cls = "long" if info['side']==1 else "short"
                size = float(info['size_usdt'])
                z = float(info['entry_z'])
                ts = pd.to_datetime(info['timestamp']).strftime("%H:%M:%S")
                rows += f"<tr><td style='color:#fff; font-weight:bold'>{pair}</td><td><span class='badge {cls}'>{side}</span></td><td>${size:,.0f}</td><td style='color:#00FF41'>{z:.2f} σ</td><td style='color:#666'>{ts}</td></tr>"
            st.markdown(f"<table class='trade-table'><thead><tr><th>Asset</th><th>Side</th><th>Size</th><th>Entry Z</th><th>Time</th></tr></thead><tbody>{rows}</tbody></table>", unsafe_allow_html=True)
            
            # Treemap Allocation
            st.markdown("<br>", unsafe_allow_html=True)
            pos_list = [{"Pair": p, "Size": float(v['size_usdt']), "Type": "LONG" if v['side']==1 else "SHORT"} for p,v in positions.items()]
            used = sum([x['Size'] for x in pos_list])
            cash = current_equity - used
            if cash > 10: pos_list.append({"Pair": "USDT (Cash)", "Size": cash, "Type": "CASH"})
            
            fig_tree = px.treemap(pd.DataFrame(pos_list), path=['Type', 'Pair'], values='Size', color='Type', 
                                 color_discrete_map={'LONG':'#004400', 'SHORT':'#440000', 'CASH':'#111'})
            fig_tree.update_layout(template="plotly_dark", margin=dict(t=0, l=0, r=0, b=0), height=150, paper_bgcolor='rgba(0,0,0,0)')
            fig_tree.data[0].textinfo = "label+text+value"
            st.plotly_chart(fig_tree, use_container_width=True)
        else:
            st.markdown("<div style='padding:40px; text-align:center; border:1px dashed #333; color:#666; border-radius:4px;'>SCANNING MARKET... CASH 100%</div>", unsafe_allow_html=True)

    with c_right:
        st.markdown("### 📟 System Terminal")
        log_html = ""
        for l in logs[:30]:
            ts = pd.to_datetime(l['ts']).strftime("%H:%M:%S")
            msg = l['msg']
            c = "#888"
            if "OPEN" in msg: c = "#00FF41"
            elif "CLOSE" in msg: c = "#FFD600"
            elif "ERROR" in msg: c = "#FF3333"
            elif "Heartbeat" in msg: c = "#444"
            log_html += f"<div style='margin-bottom:3px'><span style='color:#444'>[{ts}]</span> <span style='color:{c}'>{msg}</span></div>"
        st.markdown(f"<div class='terminal'>{log_html}</div>", unsafe_allow_html=True)

# === TAB 2: ANALYTICS PRO ===
with tab2:
    col_a, col_b = st.columns(2)
    
    # 1. Win/Loss Ratio Pie Chart
    with col_a:
        st.markdown("#### 🎯 Win/Loss Ratio")
        if wins_count + loss_count > 0:
            fig_pie = go.Figure(data=[go.Pie(labels=['Win', 'Loss'], values=[wins_count, loss_count], hole=.7, 
                                            marker_colors=['#00FF41', '#FF3333'])])
            fig_pie.update_layout(template="plotly_dark", height=300, margin=dict(t=0, b=0), showlegend=True,
                                  annotations=[dict(text=f"{win_rate:.0f}%", x=0.5, y=0.5, font_size=24, showarrow=False)])
            st.plotly_chart(fig_pie, use_container_width=True)
        else: st.info("Not enough data.")

    # 2. Profit Factor Gauge
    with col_b:
        st.markdown("#### 🚀 Profit Factor")
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number", value = pf,
            gauge = {'axis': {'range': [0, 5]}, 'bar': {'color': "#00FF41"},
                     'steps': [{'range': [0, 1], 'color': "#330000"}, {'range': [1, 5], 'color': "#002200"}],
                     'threshold': {'line': {'color': "white", 'width': 4}, 'thickness': 0.75, 'value': 1.5}}))
        fig_gauge.update_layout(template="plotly_dark", height=300, margin=dict(t=30, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    # 3. Z-Score Radar Scanner (Simulation Data for Visual)
    st.markdown("#### 📡 Real-time Z-Score Scanner")
    # Giả lập dữ liệu radar để demo (vì bot thật chạy ngầm khó lấy hết Z ra đây)
    categories = ['BTC-ETH', 'SOL-AVAX', 'DOGE-SHIB', 'ARB-OP', 'BNB-MATIC', 'LINK-UNI']
    values = np.random.uniform(-3, 3, size=len(categories)).tolist()
    values += values[:1]
    categories += categories[:1]

    fig_radar = go.Figure()
    fig_radar.add_trace(go.Scatterpolar(r=values, theta=categories, fill='toself', line_color='#00FF41', fillcolor='rgba(0, 255, 65, 0.2)'))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[-4, 4], gridcolor='#333'), angularaxis=dict(gridcolor='#333')),
        template="plotly_dark", height=400, margin=dict(t=20, b=20)
    )
    st.plotly_chart(fig_radar, use_container_width=True)

# Auto Refresh
time.sleep(5)
st.rerun()