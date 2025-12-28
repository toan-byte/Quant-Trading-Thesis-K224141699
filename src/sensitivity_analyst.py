"""
SENSITIVITY ANALYSIS ULTRA - THESIS EDITION
-------------------------------------------
1. Stress-Test: Kiểm tra sức chịu đựng của chiến lược với các mức phí khác nhau.
2. Visualization: Vẽ biểu đồ 2 trục (Returns vs Sharpe) chuẩn đẹp.
"""

import pandas as pd
import numpy as np
import pickle
import logging
import json
import matplotlib.pyplot as plt
from pathlib import Path

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
SIGNALS_FILE = MODELS_DIR / "signals_filtered.pkl"
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"

# Các kịch bản phí (Fee + Slippage)
FEE_SCENARIOS = [0.0004, 0.0006, 0.0008, 0.0010, 0.0012]

# Logging
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger("SensitivityUltra")

def plot_sensitivity_ultra(results_list):
    print("\nGenerating Ultra-High Quality Chart...")
    plt.style.use('dark_background')
    fig, ax1 = plt.subplots(figsize=(13, 7))
    fig.patch.set_facecolor('#0e1117')
    ax1.set_facecolor('#0e1117')

    # Trích xuất dữ liệu
    fees = [r['fee_pct'] for r in results_list]
    returns = [r['total_return'] for r in results_list]
    sharpes = [r['sharpe'] for r in results_list]
    
    # Chuyển đổi fees thành string label cho đẹp trục X
    fee_labels = [f"{f:.2f}%" for f in fees]

    # --- TRỤC 1: TOTAL RETURN (BAR CHART) ---
    color_ret = '#00e676' # Neon Green
    ax1.set_xlabel('Transaction Cost (Fee + Slippage)', fontsize=12, fontweight='bold', color='#cccccc')
    ax1.set_ylabel('Total Return (%)', color=color_ret, fontsize=12, fontweight='bold')
    
    # Vẽ cột
    bars = ax1.bar(range(len(fees)), returns, color=color_ret, alpha=0.3, width=0.5, 
                   edgecolor=color_ret, linewidth=1.5, label='Total Return')
    
    # Thêm số liệu % trên đầu mỗi cột
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
                 f'{height:.1f}%', ha='center', va='bottom', color=color_ret, fontweight='bold', fontsize=10)

    ax1.tick_params(axis='y', labelcolor=color_ret)
    ax1.set_xticks(range(len(fees)))
    ax1.set_xticklabels(fee_labels)

    # --- TRỤC 2: SHARPE RATIO (LINE CHART) ---
    ax2 = ax1.twinx()
    color_sharpe = '#ffea00' # Amber/Yellow
    ax2.set_ylabel('Sharpe Ratio', color=color_sharpe, fontsize=12, fontweight='bold')
    
    # Vẽ đường Sharpe
    ax2.plot(range(len(fees)), sharpes, color=color_sharpe, marker='o', linewidth=3, 
             markersize=10, markerfacecolor='#0e1117', markeredgewidth=2, label='Sharpe Ratio')
    
    # Thêm số liệu Sharpe cạnh mỗi điểm
    for i, txt in enumerate(sharpes):
        offset = 15 if i % 2 == 0 else -15 # So le để đỡ dính chữ
        ax2.annotate(f'{txt:.2f}', (i, sharpes[i]), textcoords="offset points", 
                     xytext=(0, offset), ha='center', color=color_sharpe, fontweight='bold', fontsize=11)

    ax2.tick_params(axis='y', labelcolor=color_sharpe)

    # --- CÁC ĐƯỜNG NGƯỠNG THAM CHIẾU ---
    # Ngưỡng Sharpe = 1.0 (Investment Grade)
    ax2.axhline(1.0, color='white', linestyle='--', alpha=0.4, lw=1)
    ax2.text(0, 1.02, "  Investment Grade Threshold (Sharpe > 1.0)", color='white', alpha=0.5, fontsize=9, style='italic')

    # --- HOÀN THIỆN ---
    plt.title('STRATEGY ROBUSTNESS: PERFORMANCE DECAY VS. COSTS', fontsize=18, fontweight='bold', pad=25, color='white')
    ax1.grid(True, alpha=0.1, linestyle='--')
    
    # Legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper right', frameon=True, facecolor='#1a1c23', fontsize=10)

    plt.tight_layout()
    
    # Lưu file
    out_path = LOGS_DIR / "sensitivity_final_thesis.png"
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to: {out_path}")
    plt.close()

def run_stress_test():
    if not SIGNALS_FILE.exists() or not KELLY_FILE.exists():
        logger.error("Thiếu file signals hoặc allocation. Chạy Backtest trước!")
        return

    # 1. Load Signals & Weights gốc
    with open(SIGNALS_FILE, 'rb') as f:
        signals = pickle.load(f)
        
    with open(KELLY_FILE, 'r') as f:
        weights = json.load(f)

    # Lọc ra các cặp có trong danh mục đầu tư (Weight > 0)
    active_pairs = [p for p, w in weights.items() if w > 0]
    
    print("\n" + "="*85)
    print(f"STRESS TEST REPORT (Portfolio: {len(active_pairs)} Pairs)")
    print("="*85)
    print(f"{'FEE (%)':<10} | {'RETURN':<10} | {'SHARPE':<8} | {'MDD':<10} | {'WIN RATE':<10} | {'STATUS'}")
    print("-" * 85)

    base_sharpe = 0
    all_results = [] # Lưu kết quả để vẽ

    for i, fee in enumerate(FEE_SCENARIOS):
        # Reset Portfolio Curve
        portfolio_returns = pd.DataFrame()
        
        # Duyệt qua đúng danh mục gốc
        for pair in active_pairs:
            df = signals.get(pair)
            if df is None or df.empty: continue
            
            # --- TÍNH PNL VỚI PHÍ MỚI ---
            if 'beta_shifted' in df.columns:
                hedge_ratio = df['beta_shifted']
            else:
                hedge_ratio = df['beta'].shift(1).fillna(1.0)

            ret_y = df['Y_log'].diff().fillna(0)
            ret_x = df['X_log'].diff().fillna(0)
            spread_ret = ret_y - (hedge_ratio * ret_x)
            
            prev_pos = df['position'].shift(1).fillna(0)
            strat_ret = prev_pos * spread_ret
            
            trades = df['position'].diff().abs().fillna(0)
            costs = trades * fee 
            
            net_ret = strat_ret - costs
            
            # Áp dụng trọng số
            w = weights.get(pair, 0.0)
            portfolio_returns[pair] = net_ret * w

        # --- TỔNG HỢP PORTFOLIO ---
        port_ret_series = portfolio_returns.sum(axis=1)
        
        # Tính Stats
        cum = (1 + port_ret_series).cumprod()
        total_ret = (cum.iloc[-1] - 1) * 100
        
        mean = port_ret_series.mean()
        std = port_ret_series.std()
        sharpe = (mean / std) * np.sqrt(24*365) if std != 0 else 0
        
        dd = (cum - cum.cummax()) / cum.cummax()
        max_dd = dd.min() * 100
        
        # Tính Win Rate
        daily_ret = port_ret_series.resample('D').sum()
        win_days = len(daily_ret[daily_ret > 0])
        total_days = len(daily_ret[daily_ret != 0])
        win_rate = (win_days / total_days * 100) if total_days > 0 else 0

        # Đánh giá Status
        status = "ROBUST"
        if i == 0: base_sharpe = sharpe
        
        if total_ret < 0: status = "BROKEN"
        elif sharpe < 1.0: status = "RISKY"
        elif sharpe < base_sharpe * 0.7: status = "DEGRADING"

        # In kết quả Text
        print(f"{fee*100:<9.2f}% | {total_ret:>8.2f}% | {sharpe:>8.2f} | {max_dd:>9.2f}% | {win_rate:>8.1f}% | {status}")
        
        # Lưu vào list để vẽ
        all_results.append({
            'fee_pct': fee * 100,
            'total_return': total_ret,
            'sharpe': sharpe
        })

    print("-" * 85)
    
    # --- VẼ BIỂU ĐỒ ---
    plot_sensitivity_ultra(all_results)

if __name__ == "__main__":
    run_stress_test()