"""
THESIS TEARSHEET GENERATOR V2 - FINAL CUT
-----------------------------------------
Features:
1. Metrics Overlay: Hiển thị bảng chỉ số trực tiếp trên biểu đồ.
2. Professional Styling: Dark theme, Grid mờ, Font chữ Monospace.
3. Full Metrics: Return, Sharpe, Drawdown, Calmar, Win Rate.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
import matplotlib.gridspec as gridspec
from pathlib import Path
from datetime import datetime
import matplotlib.dates as mdates

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
IMG_DIR = PROJECT_ROOT / "thesis_images_final"
DATA_RAW = PROJECT_ROOT / "data" / "raw"
IMG_DIR.mkdir(exist_ok=True)

SIGNALS_FILE = MODELS_DIR / "signals_filtered.pkl"
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"

# Phí giao dịch (Thận trọng: 0.04% bao gồm Fee + Slippage)
COST_PER_TRADE = 0.0004 

# Style Bloomberg Dark
plt.style.use('dark_background')
sns.set_context("paper", font_scale=1.2)
COLORS = {
    'strategy': '#00FF41',  # Matrix Green
    'benchmark': '#00BFFF', # Deep Sky Blue
    'drawdown': '#FF3E3E',  # Neon Red
    'text': '#E0E0E0',
    'box_bg': '#111111',
    'box_edge': '#444444'
}

class QuantTearsheetV2:
    def __init__(self):
        print("Loading Backtest Data...")
        self.portfolio, self.benchmark = self._reconstruct_portfolio()
        
    def _reconstruct_portfolio(self):
        if not SIGNALS_FILE.exists() or not KELLY_FILE.exists():
            raise FileNotFoundError("Thiếu file signals/allocation. Chạy Backtest trước!")

        with open(SIGNALS_FILE, 'rb') as f: signals = pickle.load(f)
        with open(KELLY_FILE, 'r') as f: weights = json.load(f)
        
        # Load BTC Benchmark
        try:
            btc_df = pd.read_parquet(DATA_RAW / "BTC_USDT_1h.parquet").set_index("timestamp").sort_index()
            benchmark = btc_df['close'].pct_change().fillna(0)
        except:
            benchmark = pd.Series(0, index=pd.date_range("2024-01-01", periods=1000, freq="h"))

        # Re-calc Portfolio
        port_ret = pd.DataFrame()
        for pair, df in signals.items():
            if df.empty: continue
            w = weights.get(pair, 0)
            if w == 0: continue
            
            if 'beta_shifted' in df.columns: beta = df['beta_shifted']
            else: beta = df['beta'].shift(1).fillna(1.0)
            
            ret_y = df['Y_log'].diff().fillna(0)
            ret_x = df['X_log'].diff().fillna(0)
            spread_ret = ret_y - (beta * ret_x)
            
            pos = df['position'].shift(1).fillna(0)
            trades = df['position'].diff().abs().fillna(0)
            
            # Net Return with Fee
            net = (pos * spread_ret) - (trades * COST_PER_TRADE)
            port_ret[pair] = net * w
            
        final_ret = port_ret.sum(axis=1).fillna(0)
        common_idx = final_ret.index.intersection(benchmark.index)
        return final_ret.loc[common_idx], benchmark.loc[common_idx]

    def _calc_stats(self):
        """Tính toán các chỉ số thống kê"""
        ret = self.portfolio
        cum = (1 + ret).cumprod()
        
        # 1. Total Return & CAGR
        total_ret = (cum.iloc[-1] - 1) * 100
        days = (ret.index[-1] - ret.index[0]).days
        cagr = ((cum.iloc[-1])**(365/days) - 1) * 100 if days > 0 else 0
        
        # 2. Sharpe & Sortino
        ann_factor = np.sqrt(24*365)
        mean = ret.mean() * 24 * 365
        std = ret.std() * ann_factor
        sharpe = mean / std if std != 0 else 0
        
        downside = ret[ret < 0]
        sortino = mean / (downside.std() * ann_factor) if len(downside) > 0 else 0
        
        # 3. Drawdown & Calmar
        dd = (cum - cum.cummax()) / cum.cummax()
        max_dd = dd.min() * 100
        calmar = abs(cagr / max_dd) if max_dd != 0 else 0
        
        # 4. Win Rate (Daily)
        daily = ret.resample('D').sum()
        win_rate = len(daily[daily > 0]) / len(daily) * 100 if len(daily) > 0 else 0
        
        return {
            "Total Return": f"{total_ret:>.2f}%",
            "CAGR": f"{cagr:>.2f}%",
            "Sharpe Ratio": f"{sharpe:>.2f}",
            "Sortino Ratio": f"{sortino:>.2f}",
            "Max Drawdown": f"{max_dd:>.2f}%",
            "Calmar Ratio": f"{calmar:>.2f}",
            "Daily Win Rate": f"{win_rate:>.1f}%"
        }

    def plot_tearsheet(self):
        print("Drawing Final Thesis Tearsheet...")
        stats = self._calc_stats()
        
        fig = plt.figure(figsize=(18, 12))
        gs = gridspec.GridSpec(3, 2, height_ratios=[2.5, 1, 1.3], width_ratios=[1, 1]) # Tăng chiều cao Heatmap chút
        
        # --- 1, 2, 3: EQUITY, SHARPE, DRAWDOWN (GIỮ NGUYÊN) ---
        # ... (Copy y nguyên code cũ của bạn vào đây) ...
        # (Mình lược bớt để tiết kiệm chỗ, bạn cứ giữ nguyên code cũ phần này)
        
        ax1 = plt.subplot(gs[0, :])
        cum_strat = (1 + self.portfolio).cumprod() * 100
        cum_bench = (1 + self.benchmark).cumprod() * 100
        ax1.plot(cum_strat.index, cum_strat, color=COLORS['strategy'], lw=2.5, label='Proposed Strategy (Kalman)')
        ax1.plot(cum_bench.index, cum_bench, color=COLORS['benchmark'], lw=1.5, alpha=0.6, label='Benchmark (BTC)')
        ax1.fill_between(cum_strat.index, 100, cum_strat, color=COLORS['strategy'], alpha=0.1)
        
        stats_text = "\n".join([f"{k:<18}: {v}" for k, v in stats.items()])
        props = dict(boxstyle='round', facecolor=COLORS['box_bg'], alpha=0.9, edgecolor=COLORS['box_edge'], linewidth=1.5)
        ax1.text(0.02, 0.95, stats_text, transform=ax1.transAxes, fontsize=11, 
                 verticalalignment='top', bbox=props, fontfamily='monospace', color=COLORS['text'])
        ax1.set_title("Cumulative Performance (Rebased to 100)", fontsize=16, fontweight='bold', color='white', pad=15)
        ax1.legend(loc='lower right')
        ax1.grid(True, alpha=0.15, linestyle=':')

        ax2 = plt.subplot(gs[1, 0])
        roll_sharpe = (self.portfolio.rolling(24*90).mean() / self.portfolio.rolling(24*90).std()) * np.sqrt(365*24)
        ax2.plot(roll_sharpe, color='#FFD700', lw=1.5)
        ax2.axhline(1.0, color='white', linestyle='--', alpha=0.5)
        ax2.axhline(0.0, color='red', linestyle='--', alpha=0.5)
        ax2.fill_between(roll_sharpe.index, 0, roll_sharpe, where=(roll_sharpe>0), color='#FFD700', alpha=0.1)
        ax2.set_title("3-Month Rolling Sharpe Ratio", fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.1)

        ax3 = plt.subplot(gs[1, 1])
        cum = (1 + self.portfolio).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax() * 100
        ax3.fill_between(dd.index, 0, dd, color=COLORS['drawdown'], alpha=0.4)
        ax3.plot(dd.index, dd, color=COLORS['drawdown'], lw=1)
        ax3.set_title("Drawdown Risk (%)", fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.1)

        # --- 4. MONTHLY HEATMAP (NÂNG CẤP) ---
        ax4 = plt.subplot(gs[2, :])
        
        # Tính lợi nhuận tháng
        monthly_ret = self.portfolio.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
        m_df = pd.DataFrame({'Year': monthly_ret.index.year, 'Month': monthly_ret.index.month, 'Ret': monthly_ret.values})
        
        # Pivot Table
        pivot_table = m_df.pivot(index='Year', columns='Month', values='Ret')
        
        # [NEW] Thêm cột Total Year
        pivot_table['Year Total'] = pivot_table.sum(axis=1) # Cộng dồn đơn giản (hoặc dùng lãi kép nếu thích chuẩn xác)
        
        # Map tên tháng
        month_map = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun', 7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
        new_cols = [month_map.get(c, c) for c in pivot_table.columns if isinstance(c, int)] + ['Year Total']
        pivot_table.columns = new_cols
        
        # Vẽ Heatmap (Tách cột Total ra để tô màu khác hoặc để chung cũng được)
        sns.heatmap(pivot_table, annot=True, fmt=".1f", cmap="RdYlGn", center=0, 
                    cbar=False, ax=ax4, linewidths=1, linecolor='#111', 
                    annot_kws={"size": 10, "weight": "bold"})
        
        ax4.set_title("Monthly Returns Heatmap (%) - with Yearly Total", fontsize=12, fontweight='bold')
        ax4.set_ylabel("")
        ax4.set_xlabel("")
        
        plt.tight_layout()
        save_path = IMG_DIR / "thesis_tearsheet_final.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nDONE! Tearsheet đã lưu tại: {save_path}")

if __name__ == "__main__":
    try:
        ts = QuantTearsheetV2()
        ts.plot_tearsheet()
    except Exception as e:
        print(f"Error: {e}")