import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import sys
import pickle
import logging
from pathlib import Path

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
IMG_DIR = PROJECT_ROOT / "thesis_images_final"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Import module Backtester
sys.path.append(str(PROJECT_ROOT / "src"))
try:
    from backtest_pro import Backtester
except ImportError:
    print("Error: Cannot import BacktesterPro. Check path.")
    sys.exit(1)

COST_PER_TRADE = 0.0004 
INITIAL_CAPITAL = 10000.0

# Style
plt.style.use('dark_background')

# --- STRATEGY CLASSES ---

def run_buy_hold(price_series):
    """Mua và nắm giữ"""
    ret = price_series.pct_change().fillna(0)
    # Giả định mua full tiền
    equity = INITIAL_CAPITAL * (1 + ret).cumprod()
    return equity

def run_bollinger_mean_reversion(price_series, window=20, std_dev=2):
    """Chiến thuật Bollinger cổ điển"""
    ma = price_series.rolling(window).mean()
    std = price_series.rolling(window).std()
    upper = ma + std * std_dev
    lower = ma - std * std_dev
    
    pos = 0
    equity = [INITIAL_CAPITAL]
    cash = INITIAL_CAPITAL
    holdings = 0
    prices = price_series.values
    
    for i in range(1, len(prices)):
        p = prices[i]
        # Logic: Mua thấp bán cao
        if pos == 0 and p < lower.iloc[i]:
            holdings = cash / p * (1 - COST_PER_TRADE)
            cash = 0
            pos = 1
        elif pos == 1 and p > ma.iloc[i]:
            cash = holdings * p * (1 - COST_PER_TRADE)
            holdings = 0
            pos = 0
            
        nav = cash + (holdings * p)
        equity.append(nav)
        
    return pd.Series(equity, index=price_series.index)

def run_sma_trend(price_series, short_w=50, long_w=200):
    """Chiến thuật SMA Crossover (Trend Following)"""
    sma_s = price_series.rolling(short_w).mean()
    sma_l = price_series.rolling(long_w).mean()
    
    pos = 0
    equity = [INITIAL_CAPITAL]
    cash = INITIAL_CAPITAL
    holdings = 0
    prices = price_series.values
    
    for i in range(1, len(prices)):
        p = prices[i]
        # Logic: Golden Cross
        if pos == 0 and sma_s.iloc[i] > sma_l.iloc[i]:
            holdings = cash / p * (1 - COST_PER_TRADE)
            cash = 0
            pos = 1
        elif pos == 1 and sma_s.iloc[i] < sma_l.iloc[i]:
            cash = holdings * p * (1 - COST_PER_TRADE)
            holdings = 0
            pos = 0
            
        nav = cash + (holdings * p)
        equity.append(nav)

    return pd.Series(equity, index=price_series.index)

# --- MAIN ANALYSIS ---

def main():
    print("INITIALIZING BENCHMARK ARENA...")
    
    # 1. LẤY KẾT QUẢ "CHÍNH CHỦ" CỦA BOT (PROPOSED MODEL)
    pkl_path = MODELS_DIR / "signals_filtered.pkl"
    if not pkl_path.exists():
        print("No signals file. Run SignalGen first.")
        return

    with open(pkl_path, 'rb') as f:
        signals = pickle.load(f)
    
    # Chạy lại Backtester để lấy Equity Curve chuẩn xác nhất
    print("   -> Re-running Backtester Pro to get Equity Curve...")
    bt = Backtester(signals)
    bt.run_backtest() 
    bot_equity = bt.portfolio_curve
    
    # 2. LẤY DỮ LIỆU BENCHMARK (BTC/BNB)
    # Ta sẽ dùng BNB vì trong danh mục của bạn BONK-BNB chiếm tỷ trọng lớn
    benchmark_sym = "BNB_USDT" 
    bench_file = DATA_PROCESSED / f"{benchmark_sym}_1h_features.parquet"
    
    if not bench_file.exists():
        # Fallback to BTC
        benchmark_sym = "BTC_USDT"
        bench_file = DATA_PROCESSED / f"{benchmark_sym}_1h_features.parquet"

    print(f"   -> Loading Benchmark Data: {benchmark_sym}...")
    df_bench = pd.read_parquet(bench_file).set_index('timestamp')['close']
    
    # Align thời gian (Cắt dữ liệu Benchmark cho khớp với Bot)
    common_idx = bot_equity.index.intersection(df_bench.index)
    if len(common_idx) == 0:
        print("Error: No overlapping data.")
        return
        
    bot_equity = bot_equity.loc[common_idx]
    df_bench = df_bench.loc[common_idx]

    # 3. CHẠY CÁC CHIẾN LƯỢC ĐỐI CHỨNG
    print("   -> Simulating Benchmark Strategies...")
    bh_equity = run_buy_hold(df_bench)
    bb_equity = run_bollinger_mean_reversion(df_bench)
    sma_equity = run_sma_trend(df_bench)

    # 4. VẼ BIỂU ĐỒ (VISUALIZATION)
    print("Rendering Professional Chart...")
    
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1])
    
    # -- Ax1: Performance --
    ax1 = plt.subplot(gs[0])
    # Chuẩn hóa về % để dễ so sánh (Bắt đầu từ 0%)
    norm_bot = (bot_equity / INITIAL_CAPITAL - 1) * 100
    norm_bh = (bh_equity / INITIAL_CAPITAL - 1) * 100
    norm_bb = (bb_equity / INITIAL_CAPITAL - 1) * 100
    norm_sma = (sma_equity / INITIAL_CAPITAL - 1) * 100
    
    ax1.plot(norm_bot.index, norm_bot, color='#00FF41', lw=2.5, label='PROPOSED (Kalman + Kelly)')
    ax1.plot(norm_bh.index, norm_bh, color='gray', lw=1.5, alpha=0.6, label=f'Buy & Hold ({benchmark_sym})')
    ax1.plot(norm_bb.index, norm_bb, color='#FF0055', lw=1.5, alpha=0.8, linestyle='--', label='Bollinger Bands (Mean Rev)')
    ax1.plot(norm_sma.index, norm_sma, color='#00BFFF', lw=1.5, alpha=0.8, linestyle='-.', label='SMA Trend (50/200)')
    
    ax1.set_title("STRATEGY PERFORMANCE BENCHMARK", fontsize=16, fontweight='bold', color='white', pad=20)
    ax1.set_ylabel("Cumulative Return (%)", fontsize=12)
    ax1.legend(loc='upper left', fontsize=10, frameon=True, facecolor='#111')
    ax1.grid(color='#333', linestyle=':')

    # -- Ax2: Drawdown Comparison --
    ax2 = plt.subplot(gs[1], sharex=ax1)
    
    def calc_dd(eq):
        peak = eq.cummax()
        return (eq - peak) / peak * 100
    
    dd_bot = calc_dd(bot_equity)
    dd_bh = calc_dd(bh_equity)
    
    ax2.fill_between(dd_bot.index, 0, dd_bot, color='#00FF41', alpha=0.2, label='Proposed Drawdown')
    ax2.plot(dd_bh.index, dd_bh, color='gray', lw=1, alpha=0.5, label='Market Drawdown')
    
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc='lower left')
    ax2.grid(color='#333', linestyle=':')

    # -- Ax3: Metrics Table --
    ax3 = plt.subplot(gs[2])
    ax3.axis('off')
    
    def get_metrics(eq):
        ret = (eq.iloc[-1] / INITIAL_CAPITAL - 1) * 100
        dd = calc_dd(eq).min()
        # Sharpe
        daily_ret = eq.pct_change().dropna()
        sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(24*365) if daily_ret.std() != 0 else 0
        return f"{ret:.1f}%", f"{sharpe:.2f}", f"{dd:.1f}%"

    rows = [
        ['Proposed (Kalman)', *get_metrics(bot_equity)],
        [f'Buy & Hold ({benchmark_sym})', *get_metrics(bh_equity)],
        ['Bollinger Bands', *get_metrics(bb_equity)],
        ['SMA Trend', *get_metrics(sma_equity)]
    ]
    
    table = ax3.table(cellText=rows, colLabels=['Strategy', 'Total Return', 'Sharpe Ratio', 'Max DD'], 
                      loc='center', cellLoc='center')
    
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)
    
    # Style Table
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor('#444')
        if row == 0:
            cell.set_text_props(weight='bold', color='#ddd')
            cell.set_facecolor('#222')
        elif row == 1: # Highlight Kalman
            cell.set_text_props(weight='bold', color='#00FF41')
            cell.set_facecolor('#001a05')
        else:
            cell.set_text_props(color='#ccc')
            cell.set_facecolor('#111')

    plt.tight_layout()
    save_path = IMG_DIR / "final_benchmark_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nSUCCESS! Benchmark Chart saved to: {save_path}")

if __name__ == "__main__":
    main()