

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from pathlib import Path

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
IMG_DIR = PROJECT_ROOT / "thesis_images_final"
SIGNALS_FILE = MODELS_DIR / "signals_filtered.pkl"
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"
IMG_DIR.mkdir(exist_ok=True)

plt.style.use('dark_background')
sns.set_context("paper", font_scale=1.2)

def exact_pnl_calc(signals, weights, leverage, kelly_fraction, randomize=False):
    scale_factor = (leverage / 3.0) * (kelly_fraction / 0.5)
    weighted_returns = pd.DataFrame()

    for pair, df in signals.items():
        if df.empty or pair not in weights: continue
        w_base = weights[pair]
        if w_base <= 0: continue

        beta = df['beta_shifted'] if 'beta_shifted' in df.columns else df['beta'].shift(1).fillna(1.0)
        ret_y = df['Y_log'].diff().fillna(0)
        ret_x = df['X_log'].diff().fillna(0)
        spread_ret = ret_y - (beta * ret_x)
        
        pos = df['position'].shift(1).fillna(0)

        # --- RANDOMIZATION LOGIC ---
        if randomize:
            # Shuffle nhưng vẫn giữ index để align với market data
            pos_arr = pos.values.copy()
            np.random.shuffle(pos_arr)
            pos = pd.Series(pos_arr, index=pos.index)

        gross = pos * spread_ret
        
        # Tính phí
        trades = pos.diff().abs().fillna(0)
        costs = trades * 0.0004 
        
        net_ret = gross - costs
        
        w_final = w_base * scale_factor
        weighted_returns[pair] = net_ret * w_final

    if weighted_returns.empty: return 0, 0, 0
    
    port_ret = weighted_returns.sum(axis=1)
    
    # Sharpe
    ann_ret = port_ret.mean() * 24 * 365
    ann_std = port_ret.std() * np.sqrt(24 * 365)
    sharpe = ann_ret / ann_std if ann_std > 0 else 0
    
    # Total Ret
    cum = (1 + port_ret).cumprod()
    total_ret = (cum.iloc[-1] - 1) * 100
    
    return sharpe, total_ret, 0 

def run_comprehensive_test():
    print("Loading Signals...")
    if not SIGNALS_FILE.exists(): return
    with open(SIGNALS_FILE, 'rb') as f: signals = pickle.load(f)
    with open(KELLY_FILE, 'r') as f: weights = json.load(f)

    # 1. HEATMAP
    print("Running Heatmap (Sensitivity)...")
    lev_range = [1.0, 2.0, 3.0, 4.0, 5.0]
    kelly_range = [0.2, 0.4, 0.5, 0.6, 0.8]
    matrix_ret = np.zeros((len(lev_range), len(kelly_range)))
    
    for i, lev in enumerate(lev_range):
        for j, kel in enumerate(kelly_range):
            _, ret, _ = exact_pnl_calc(signals, weights, lev, kel, randomize=False)
            matrix_ret[i, j] = ret
            
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix_ret, xticklabels=kelly_range, yticklabels=lev_range, 
                annot=True, fmt=".0f", cmap="viridis", ax=ax)
    ax.set_title("Robustness: Total Return Sensitivity (%)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Kelly Fraction")
    ax.set_ylabel("Target Leverage")
    plt.savefig(IMG_DIR / "robustness_heatmap.png")
    plt.close()

    # 2. PLACEBO TEST
    print("Running Placebo Test (Random Shuffle)...")
    real_sharpe, _, _ = exact_pnl_calc(signals, weights, 3.0, 0.5, randomize=False)
    
    random_sharpes = []
    # Chạy 100 lần mô phỏng
    for i in range(100):
        if i % 20 == 0: print(f"Sim {i}/100...")
        s, _, _ = exact_pnl_calc(signals, weights, 3.0, 0.5, randomize=True)
        random_sharpes.append(s)
        
    p_val = np.mean(np.array(random_sharpes) >= real_sharpe)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.histplot(random_sharpes, kde=True, ax=ax, color='#555', label='Random Placebo (Luck)')
    ax.axvline(real_sharpe, color='#00FF41', lw=3, ls='--', label=f'Real Strategy (Skill): {real_sharpe:.2f}')
    
    # Annotate P-Value
    verdict = "Statistically Significant (Skill)" if p_val < 0.05 else "Not Significant (Luck)"
    ax.set_title(f"Placebo Test Results\nP-Value: {p_val:.4f} -> {verdict}", fontsize=14, fontweight='bold')
    ax.legend()
    
    plt.savefig(IMG_DIR / "placebo_test_pro.png")
    print(f"\nDONE! P-Value: {p_val}. Images saved to {IMG_DIR}")

if __name__ == "__main__":
    run_comprehensive_test()