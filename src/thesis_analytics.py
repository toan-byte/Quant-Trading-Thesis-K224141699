import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from pathlib import Path
import sys
import pickle
import json
from sklearn.linear_model import LinearRegression
from itertools import product
from numba import jit

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
IMG_DIR = PROJECT_ROOT / "thesis_images_final"
SIGNALS_FILE = MODELS_DIR / "signals_filtered.pkl"
PAIRS_FILE = MODELS_DIR / "optimized_pairs.json"

IMG_DIR.mkdir(parents=True, exist_ok=True)

# Import Kalman
sys.path.append(str(PROJECT_ROOT / "src"))
try:
    from kalman_filter import KalmanFilterReg
except ImportError:
    print("Warning: Kalman module not found.")

# STYLE SETTINGS (DARK MODE)
plt.style.use('dark_background')
sns.set_context("paper", font_scale=1.3)
COLORS = {
    'main': '#00FF41',      # Matrix Green (Proposed)
    'bench1': '#A9A9A9',    # Gray (OLS)
    'bench2': '#FF0055',    # Neon Red (Buy&Hold)
    'grid': '#2A2A2A',      # Dark Grid
    'hist': '#00BFFF',      # Deep Sky Blue
    'fill_pos': 'green',
    'fill_neg': 'red'
}

# --- NUMBA HELPER (Tốc độ cao) ---
@jit(nopython=True)
def fast_backtest(z_scores, entry, exit):
    n = len(z_scores)
    pos = np.zeros(n, dtype=np.int8)
    curr = 0
    # Cast to float to prevent Numba type errors
    entry_f = float(entry)
    exit_f = float(exit)
    
    for i in range(1, n):
        z = z_scores[i]
        if curr == 0:
            if z < -entry_f: curr = 1
            elif z > entry_f: curr = -1
        elif curr == 1:
            if z > -exit_f: curr = 0
        elif curr == -1:
            if z < exit_f: curr = 0
        pos[i] = curr
    return pos

class UltimateQuantReport:
    def __init__(self, pair_name):
        self.pair_name = pair_name
        print(f"Initializing Analysis for {pair_name}...")
        self.data = self._load_data()
        self.params = self._load_params()
        
        self.strategies = pd.DataFrame()
        self.spread = None
        self.spread_std = None
        
        if self.data is not None:
            self._run_strategies()
            self.returns = self.strategies['Proposed (Kalman)']
        else:
            print("Data load failed.")

    def _load_params(self):
        """Đọc tham số tối ưu từ file JSON"""
        if not PAIRS_FILE.exists():
            print(" Warning: optimized_pairs.json not found. Using defaults.")
            return {'z_entry': 2.0, 'z_exit': 0.0}
            
        with open(PAIRS_FILE, 'r') as f:
            data = json.load(f)
        for p in data:
            if p['pair'] == self.pair_name:
                return p['optimized_params']
        
        print(f"Warning: Params for {self.pair_name} not found. Using defaults.")
        return {'z_entry': 2.0, 'z_exit': 0.0}

    def _load_data(self):
        try:
            y_sym, x_sym = self.pair_name.split("-")
            
            # Đọc file và drop duplicates ngay lập tức
            df_y = pd.read_parquet(DATA_PROCESSED / f"{y_sym}_1h_features.parquet")
            df_y = df_y.drop_duplicates(subset=['timestamp']).set_index("timestamp").sort_index()
            
            df_x = pd.read_parquet(DATA_PROCESSED / f"{x_sym}_1h_features.parquet")
            df_x = df_x.drop_duplicates(subset=['timestamp']).set_index("timestamp").sort_index()
            
            # Xử lý thêm: Loại bỏ index bị trùng nếu có (Double check)
            df_y = df_y[~df_y.index.duplicated(keep='first')]
            df_x = df_x[~df_x.index.duplicated(keep='first')]
            
            data = pd.concat([
                np.log(df_y['close']).rename('Y'),
                np.log(df_x['close']).rename('X'),
                df_y['close'].rename('Price_Y')
            ], axis=1, join='inner').dropna()
            
            return data
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

    def _run_strategies(self):
        # 1. Proposed: Kalman Filter (Chuẩn Logic Backtester)
        kf = KalmanFilterReg(delta=1e-3)
        res_kf = kf.process_history(self.data['Y'], self.data['X'])
        
        self.spread = res_kf['spread']
        self.spread_std = res_kf['spread_std'].replace(0, 1e-9)
        z_kf = self.spread / self.spread_std
        
        # Lấy tham số tối ưu
        entry = float(self.params['z_entry'])
        exit = float(self.params['z_exit'])
        
        pos_kf = fast_backtest(z_kf.values, entry, exit)
        
        # PnL Calculation (Beta Shifted - Quan trọng)
        ret_y = self.data['Y'].diff().fillna(0)
        ret_x = self.data['X'].diff().fillna(0)
        beta_shift = res_kf['beta'].shift(1).fillna(1.0)
        spread_ret = ret_y - (beta_shift * ret_x)
        
        gross_ret = pd.Series(pos_kf).shift(1).fillna(0).values * spread_ret
        turnover = np.abs(np.diff(np.append([0], pos_kf)))
        ret_kf = gross_ret - (turnover * 0.0004) # Cost 0.04%
        
        # 2. Benchmark 1: OLS (Static Beta)
        model = LinearRegression().fit(self.data[['X']], self.data['Y'])
        spread_ols = self.data['Y'] - model.coef_[0] * self.data['X']
        z_ols = (spread_ols - spread_ols.mean()) / spread_ols.std()
        pos_ols = fast_backtest(z_ols.values, 2.0, 0.0) # Tham số chuẩn OLS
        
        # OLS PnL
        spread_ret_ols = ret_y - (model.coef_[0] * ret_x)
        ret_ols = pd.Series(pos_ols).shift(1).fillna(0).values * spread_ret_ols
        
        # 3. Benchmark 2: Buy & Hold
        ret_bh = self.data['Price_Y'].pct_change().fillna(0).values

        self.strategies = pd.DataFrame({
            'Proposed (Kalman)': ret_kf,
            'Traditional (OLS)': ret_ols,
            'Buy & Hold': ret_bh
        }, index=self.data.index)

    def _calc_metrics(self, ret_series):
        ann_factor = np.sqrt(24*365)
        mean = ret_series.mean() * 24 * 365
        std = ret_series.std() * ann_factor
        sharpe = mean / std if std != 0 else 0
        
        downside = ret_series[ret_series < 0]
        sortino = (mean / (downside.std() * ann_factor)) if len(downside) > 0 else 0
        
        cum = (1 + ret_series).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        max_dd = dd.min()
        calmar = (cum.iloc[-1] - 1) / abs(max_dd) if max_dd != 0 else 0
        return sharpe, sortino, max_dd, calmar

    # --- PLOTTING SECTION ---

    def plot_performance_comparison(self):
        print("   -> Chart 1: Performance Comparison")
        cum_ret = (1 + self.strategies).cumprod() - 1
        
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(cum_ret.index, cum_ret['Proposed (Kalman)']*100, color=COLORS['main'], linewidth=2.5, label='Proposed (Kalman)')
        ax.plot(cum_ret.index, cum_ret['Traditional (OLS)']*100, color=COLORS['bench1'], linestyle='--', alpha=0.8, label='Traditional (OLS)')
        ax.plot(cum_ret.index, cum_ret['Buy & Hold']*100, color=COLORS['bench2'], alpha=0.5, label='Buy & Hold')
        
        stats_text = []
        for col in self.strategies.columns:
            s, sort, mdd, cal = self._calc_metrics(self.strategies[col])
            stats_text.append(f"{col}:\n  Sharpe: {s:.2f} | Sortino: {sort:.2f}\n  MDD: {mdd*100:.1f}% | Calmar: {cal:.2f}")
        
        props = dict(boxstyle='round', facecolor='#111', alpha=0.8, edgecolor='#555')
        ax.text(0.02, 0.95, "\n\n".join(stats_text), transform=ax.transAxes, fontsize=9, verticalalignment='top', bbox=props, fontfamily='monospace')
        
        ax.set_title(f"Cumulative Performance: {self.pair_name}", fontsize=16, fontweight='bold', color='white', pad=20)
        ax.set_ylabel("Return (%)")
        ax.grid(color=COLORS['grid'], linestyle=':', alpha=0.5)
        ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.65))
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "1_performance_comparison.png", dpi=200)
        plt.close()

    def plot_optimization_heatmap(self):
        print("   -> Chart 2: Optimization Heatmap")
        entries = np.arange(1.5, 4.5, 0.25)
        exits = np.arange(-0.5, 0.6, 0.1)
        sharpe_matrix = np.zeros((len(entries), len(exits)))
        
        # --- [FIX] Dùng .values để ép về Numpy Array, tránh lỗi lệch Index ---
        ret_y = self.data['Y'].diff().fillna(0).values
        ret_x = self.data['X'].diff().fillna(0).values
        
        kf = KalmanFilterReg(delta=1e-3)
        res_kf = kf.process_history(self.data['Y'], self.data['X'])
        
        # Beta shift và fillna
        beta_shift = res_kf['beta'].shift(1).fillna(1.0).values
        
        # Tính toán trên Array (Safe)
        spread_ret = ret_y - (beta_shift * ret_x)
        
        z_vals = (res_kf['spread'] / res_kf['spread_std'].replace(0, 1e-9)).fillna(0).values
        
        # ... (Phần vòng lặp for phía dưới giữ nguyên) ...
        for i, e in enumerate(entries):
            for j, x in enumerate(exits):
                if e <= x: continue
                pos = fast_backtest(z_vals, e, x)
                
                # Tính Sharpe nhanh (Dùng Numpy)
                # Shift position: pos[t] tác động lên return[t+1]
                # Thêm 0 vào đầu để shift, bỏ phần tử cuối
                pos_shifted = np.concatenate(([0], pos[:-1]))
                
                gross = pos_shifted * spread_ret
                
                # Tính Cost (Turnover)
                trades = np.abs(np.diff(np.concatenate(([0], pos))))
                cost = trades * 0.0004
                
                net = gross - cost
                
                if np.std(net) == 0: s = 0
                else: s = np.mean(net) / np.std(net) * np.sqrt(24*365)
                sharpe_matrix[i, j] = s

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(sharpe_matrix, xticklabels=np.round(exits, 1), yticklabels=np.round(entries, 2),
                    annot=False, cmap="viridis", ax=ax)
        ax.invert_yaxis()
        ax.set_title("Sharpe Ratio Optimization Surface", fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel("Exit Z-Score")
        ax.set_ylabel("Entry Z-Score")
        plt.tight_layout()
        plt.savefig(IMG_DIR / "2_optimization_heatmap.png", dpi=200)
        plt.close()

    def plot_monte_carlo(self, n_sims=1000):
        print("   -> Chart 3: Monte Carlo Simulation")
        returns = self.returns.values
        horizon = 24 * 365 
        sims = []
        
        for _ in range(n_sims):
            sample = np.random.choice(returns, size=horizon, replace=True)
            path = (1 + sample).cumprod()
            sims.append(path)
            
        fig, ax = plt.subplots(figsize=(12, 6))
        for s in sims[:200]: 
            ax.plot(s, color='cyan', alpha=0.03, lw=0.5)
            
        sim_arr = np.array(sims)
        p95 = np.percentile(sim_arr, 95, axis=0)
        p50 = np.percentile(sim_arr, 50, axis=0)
        p05 = np.percentile(sim_arr, 5, axis=0)
        
        ax.plot(p95, color=COLORS['main'], linestyle='--', linewidth=1.5, label="95% Best Case")
        ax.plot(p50, color='white', linewidth=2.5, label="Median Expectation")
        ax.plot(p05, color=COLORS['bench2'], linestyle='--', linewidth=1.5, label="5% Worst Case")
        
        ax.axhline(1, color='gray', linestyle=':', label="Break-even")
        ax.set_title("Bootstrapped Monte Carlo (Historical Resampling)", fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel("Portfolio Growth")
        ax.legend(loc='upper left')
        plt.tight_layout()
        plt.savefig(IMG_DIR / "3_monte_carlo.png", dpi=200)
        plt.close()

    def plot_stability_analysis(self):
        print("   -> Chart 4: Stability & Drawdown")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [1, 1]})
        
        # Rolling Sharpe
        window = 24 * 30
        roll_mean = self.returns.rolling(window).mean()
        roll_std = self.returns.rolling(window).std()
        roll_sharpe = (roll_mean / roll_std) * np.sqrt(24 * 365)
        
        ax1.plot(roll_sharpe.index, roll_sharpe, color='#00E5FF', linewidth=1.5)
        ax1.axhline(1.0, color=COLORS['main'], linestyle='--', alpha=0.5, label="Sharpe=1.0")
        ax1.fill_between(roll_sharpe.index, 0, roll_sharpe, where=(roll_sharpe >= 0), color=COLORS['fill_pos'], alpha=0.1)
        ax1.fill_between(roll_sharpe.index, 0, roll_sharpe, where=(roll_sharpe < 0), color=COLORS['fill_neg'], alpha=0.1)
        ax1.set_title("Strategy Stability: 30-Day Rolling Sharpe Ratio", fontsize=12, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(color=COLORS['grid'], linestyle=':')

        # Underwater Plot
        cum_ret = (1 + self.returns).cumprod()
        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max * 100
        
        ax2.fill_between(drawdown.index, drawdown, 0, color='#FF3E3E', alpha=0.4)
        ax2.plot(drawdown.index, drawdown, color='#FF3E3E', linewidth=0.8)
        ax2.set_title("Drawdown Analysis (Underwater Plot)", fontsize=12, fontweight='bold')
        ax2.set_ylabel("Drawdown (%)")
        ax2.grid(color=COLORS['grid'], linestyle=':')
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "4_stability.png", dpi=200)
        plt.close()

    def plot_distribution(self):
        print("   -> Chart 5: Distribution")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Histogram
        clean_ret = self.returns[self.returns != 0] # Bỏ các điểm 0
        sns.histplot(clean_ret, kde=True, ax=ax1, color=COLORS['hist'], bins=50, stat="density", edgecolor=None)
        
        mu, std = stats.norm.fit(clean_ret)
        xmin, xmax = ax1.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        p = stats.norm.pdf(x, mu, std)
        ax1.plot(x, p, 'r--', linewidth=2, label="Normal Dist")
        ax1.set_title("Returns Distribution vs Normal", fontsize=12, fontweight='bold')
        ax1.legend()
        
        # Q-Q Plot
        stats.probplot(clean_ret, dist="norm", plot=ax2)
        ax2.get_lines()[0].set_markerfacecolor(COLORS['hist'])
        ax2.get_lines()[0].set_markeredgecolor(COLORS['hist'])
        ax2.get_lines()[0].set_markersize(5)
        ax2.get_lines()[1].set_color('red')
        ax2.set_title("Q-Q Plot: Assessing Fat Tails", fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "5_distribution.png", dpi=200)
        plt.close()

    def plot_portfolio_visuals(self):
        if not SIGNALS_FILE.exists():
            print("No signals file found. Skipping portfolio charts.")
            return

        print("   -> Chart 6 & 7: Portfolio Analytics")
        with open(SIGNALS_FILE, 'rb') as f:
            signals = pickle.load(f)

        returns_df = pd.DataFrame()
        
        for pair, df in signals.items():
            if df.empty: continue
            
            ret_y = df['Y_log'].diff().fillna(0)
            ret_x = df['X_log'].diff().fillna(0)
            
            if 'beta_shifted' in df.columns: 
                beta = df['beta_shifted']
            else: 
                beta = df['beta'].shift(1).fillna(1.0)
                
            gross = df['position'].shift(1).fillna(0) * (ret_y - beta * ret_x)
            cost = df['position'].diff().abs().fillna(0) * 0.0004
            returns_df[pair] = gross - cost
            
        returns_df = returns_df.fillna(0)
        if returns_df.empty: return

        # --- Chart 6: Efficient Frontier ---
        mean_ret = returns_df.mean() * 24 * 365
        cov_matrix = returns_df.cov() * 24 * 365
        num_ports = 5000
        results = np.zeros((3, num_ports))
        
        for i in range(num_ports):
            w = np.random.random(len(returns_df.columns))
            w /= np.sum(w)
            pret = np.sum(mean_ret * w)
            pvol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
            results[0,i] = pvol
            results[1,i] = pret
            results[2,i] = pret / pvol if pvol != 0 else 0

        w_eq = np.ones(len(returns_df.columns)) / len(returns_df.columns)
        my_ret = np.sum(mean_ret * w_eq)
        my_vol = np.sqrt(np.dot(w_eq.T, np.dot(cov_matrix, w_eq)))

        plt.figure(figsize=(10, 7))
        plt.scatter(results[0,:], results[1,:], c=results[2,:], cmap='viridis', marker='o', s=15, alpha=0.6)
        plt.colorbar(label='Sharpe Ratio')
        plt.scatter(my_vol, my_ret, marker='*', color='red', s=500, label='Current Portfolio')
        
        plt.title('Efficient Frontier Simulation', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Annualized Risk (Volatility)')
        plt.ylabel('Annualized Return')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(IMG_DIR / "6_efficient_frontier.png", dpi=200)
        plt.close()

        # --- Chart 7: Correlation Cluster ---
        corr = returns_df.corr()
        try:
            g = sns.clustermap(corr, method='ward', cmap='vlag', annot=False, center=0, 
                               figsize=(12, 12), linewidths=0.5, linecolor='#111')
            g.fig.suptitle('Portfolio Correlation Structure', fontsize=16, fontweight='bold', color='gray', y=0.98)
            plt.savefig(IMG_DIR / "7_correlation_cluster.png", dpi=200, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Skipping ClusterMap: {e}")

if __name__ == "__main__":
    # Chọn cặp tốt nhất từ kết quả Optimizer để làm case study
    BEST_PAIR = "1000BONK_USDT-BNB_USDT" 
    
    try:
        report = UltimateQuantReport(BEST_PAIR)
        report.plot_performance_comparison()    # 1
        report.plot_optimization_heatmap()      # 2
        report.plot_monte_carlo()               # 3
        report.plot_stability_analysis()        # 4
        report.plot_distribution()              # 5
        report.plot_portfolio_visuals()         # 6 & 7
        
        print(f"\nSUCCESS! 7 Charts saved in: {IMG_DIR}")
    except Exception as e:
        print(f"Error: {e}")