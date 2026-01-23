import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from pathlib import Path
import sys
import pickle
import json
from matplotlib.ticker import FuncFormatter

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
IMG_DIR = PROJECT_ROOT / "thesis_images_portfolio_v8"
SIGNALS_FILE = MODELS_DIR / "signals_filtered.pkl"
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"

IMG_DIR.mkdir(parents=True, exist_ok=True)

# Phí (Khớp với Backtest)
COST_PER_TRADE = 0.0004 

# STYLE SETTINGS (DARK MODE - THESIS GRADE)
plt.style.use('dark_background')
sns.set_context("paper", font_scale=1.3)
COLORS = {
    'main': '#00FF41',      # Matrix Green (Portfolio)
    'bench1': '#00E5FF',    # Cyan (Benchmark BTC/BNB)
    'bench2': '#FF0055',    # Red (Risk/Drawdown)
    'grid': '#2A2A2A',      # Dark Grid
    'hist': '#00BFFF',      # Deep Sky Blue
    'fee': '#FF3E3E',       
    'turnover': '#FFFF00'   
}

class PortfolioThesisReport:
    def __init__(self):
        print("Initializing PORTFOLIO Analysis V8.1 (Fix Index Error)...")
        self.signals = self._load_signals()
        self.weights = self._load_weights()
        
        self.portfolio_ret = None
        self.benchmark_ret = None
        self.weighted_turnover = None
        self.individual_rets = pd.DataFrame() 
        
        self._construct_portfolio()

    def _load_signals(self):
        if not SIGNALS_FILE.exists():
            raise FileNotFoundError(f"Missing {SIGNALS_FILE}")
        with open(SIGNALS_FILE, 'rb') as f:
            return pickle.load(f)

    def _load_weights(self):
        if not KELLY_FILE.exists():
            print("Warning: kelly_allocation.json not found. Using Equal Weight.")
            return None
        with open(KELLY_FILE, 'r') as f:
            return json.load(f)

    def _calculate_pair_pnl(self, df):
        """Tính lại PnL chuẩn xác từ Position trong file signal"""
        # Align Time Index chặt chẽ
        if 'timestamp' in df.columns:
            df = df.set_index('timestamp')
        df.index = pd.to_datetime(df.index)
        
        # 1. Return các chân
        ret_y = df['Y_log'].diff().fillna(0)
        ret_x = df['X_log'].diff().fillna(0)
        
        # 2. Beta
        if 'beta_shifted' in df.columns:
            beta = df['beta_shifted']
        else:
            beta = df['beta'].shift(1).fillna(1.0)
            
        # 3. Gross PnL
        prev_pos = df['position'].shift(1).fillna(0)
        raw_pnl = prev_pos * (ret_y - beta * ret_x)
        
        # 4. Cost
        turnover = df['position'].diff().abs().fillna(0)
        net_pnl = raw_pnl - (turnover * COST_PER_TRADE)
        
        return net_pnl, ret_x, turnover

    def _construct_portfolio(self):
        print("   -> Constructing Weighted Portfolio from Signals...")
        
        # Dùng biến tạm None để khởi tạo sau
        port_ret_series = None
        bench_ret_series = None
        total_turnover_series = None
        
        valid_pairs = []
        
        # 1. Lọc và Align dữ liệu
        for pair, df in self.signals.items():
            # Check weight
            if self.weights and pair not in self.weights: continue
            if self.weights and self.weights[pair] <= 0: continue
            
            # Tính PnL (Đã fix index bên trong hàm)
            net, mkt, turnover = self._calculate_pair_pnl(df)
            
            # --- FIX QUAN TRỌNG: Khởi tạo Series tổng với Index chuẩn ---
            if port_ret_series is None:
                port_ret_series = pd.Series(0.0, index=net.index)
                bench_ret_series = pd.Series(0.0, index=net.index)
                total_turnover_series = pd.Series(0.0, index=net.index)
                # Đảm bảo index là Datetime
                port_ret_series.index = pd.to_datetime(port_ret_series.index)
            
            # Reindex để cộng dồn (tránh lệch giờ)
            net = net.reindex(port_ret_series.index).fillna(0)
            mkt = mkt.reindex(port_ret_series.index).fillna(0)
            turnover = turnover.reindex(port_ret_series.index).fillna(0)
            
            self.individual_rets[pair] = net
            valid_pairs.append(pair)
            
            # Lấy weight
            w = 1.0
            if self.weights:
                w = self.weights[pair]
            
            # Cộng dồn vào Portfolio
            port_ret_series += net * w
            bench_ret_series += mkt * w 
            total_turnover_series += turnover * w

        if port_ret_series is None:
            raise ValueError("No valid pairs found to construct portfolio!")

        # Normalize nếu dùng weights (để tổng về 1.0)
        if self.weights:
            total_w = sum([self.weights[p] for p in valid_pairs])
            if total_w > 0:
                port_ret_series /= total_w
                bench_ret_series /= total_w
        
        self.portfolio_ret = port_ret_series.fillna(0)
        self.benchmark_ret = bench_ret_series.fillna(0)
        self.weighted_turnover = total_turnover_series.fillna(0)
        
        # Double check index type
        self.portfolio_ret.index = pd.to_datetime(self.portfolio_ret.index)
        
        # Fill NaN cho individual returns
        self.individual_rets = self.individual_rets.reindex(self.portfolio_ret.index).fillna(0)

    # --- PLOTTING ---

    def plot_performance_comparison(self):
        print("   -> Chart 1: Portfolio Performance")
        cum_port = (1 + self.portfolio_ret).cumprod()
        cum_bench = (1 + self.benchmark_ret).cumprod()
        
        # Rebase 100
        cum_port = cum_port / cum_port.iloc[0] * 100
        cum_bench = cum_bench / cum_bench.iloc[0] * 100
        
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(cum_port.index, cum_port, color=COLORS['main'], lw=2.5, label='Proposed Portfolio (Kalman)')
        ax.plot(cum_bench.index, cum_bench, color=COLORS['bench1'], lw=1.5, alpha=0.7, label='Benchmark Index (Weighted Market)')
        
        # Metrics
        total = (cum_port.iloc[-1]/100 - 1) * 100
        dd = (cum_port / cum_port.cummax() - 1).min() * 100
        sharpe = (self.portfolio_ret.mean() / self.portfolio_ret.std()) * np.sqrt(24*365)
        
        info = f"Total Return: {total:.2f}%\nMax Drawdown: {dd:.2f}%\nSharpe Ratio: {sharpe:.2f}"
        props = dict(boxstyle='round', facecolor='#111', alpha=0.9)
        ax.text(0.02, 0.95, info, transform=ax.transAxes, bbox=props, verticalalignment='top', fontfamily='monospace')
        
        ax.set_title("Portfolio Cumulative Performance", fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel("Rebased Equity (Start=100)")
        ax.legend(loc='lower right')
        ax.grid(color=COLORS['grid'], linestyle=':')
        plt.tight_layout()
        plt.savefig(IMG_DIR / "1_portfolio_performance.png", dpi=200)
        plt.close()

    def plot_monthly_heatmap(self):
        """Thay thế Optimization Heatmap bằng Monthly Heatmap"""
        print("   -> Chart 2: Monthly Returns Heatmap")
        
        # --- FIX: Ensure DatetimeIndex & Use 'ME' ---
        try:
            # Pandas 2.2+ use 'ME', older use 'M'. Try 'ME' first.
            m_ret = self.portfolio_ret.resample('ME').apply(lambda x: (1 + x).prod() - 1) * 100
        except:
            # Fallback for older pandas
            m_ret = self.portfolio_ret.resample('M').apply(lambda x: (1 + x).prod() - 1) * 100
            
        if m_ret.empty: return

        years = m_ret.index.year.unique()
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        
        data = pd.DataFrame(index=years, columns=range(1, 13))
        for d, v in m_ret.items():
            data.loc[d.year, d.month] = v
            
        data = data.astype(float)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(data, annot=True, fmt=".1f", cmap="RdYlGn", center=0, ax=ax, cbar=False,
                    linewidths=0.5, linecolor='#111')
        ax.set_xticklabels(months)
        ax.set_title("Portfolio Monthly Returns (%)", fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel("")
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "2_monthly_heatmap.png", dpi=200)
        plt.close()

    def plot_monte_carlo(self, n_sims=1000):
        print("   -> Chart 3: Portfolio Monte Carlo")
        returns = self.portfolio_ret.values
        horizon = 24 * 365
        sims = []
        
        for _ in range(n_sims):
            sample = np.random.choice(returns, size=horizon, replace=True)
            path = (1 + sample).cumprod()
            sims.append(path)
            
        fig, ax = plt.subplots(figsize=(12, 6))
        for s in sims[:200]: ax.plot(s, color='cyan', alpha=0.03, lw=0.5)
        
        sim_arr = np.array(sims)
        p95, p50, p05 = np.percentile(sim_arr, [95, 50, 5], axis=0)
        
        ax.plot(p95, color=COLORS['main'], ls='--', lw=1.5, label="95% Best Case")
        ax.plot(p50, color='white', lw=2.5, label="Median Expectation")
        ax.plot(p05, color=COLORS['bench2'], ls='--', lw=1.5, label="5% Worst Case")
        
        ax.set_title("Portfolio Monte Carlo Simulation", fontsize=16, fontweight='bold', pad=20)
        ax.legend()
        plt.tight_layout()
        plt.savefig(IMG_DIR / "3_portfolio_monte_carlo.png", dpi=200)
        plt.close()

    def plot_stability_analysis(self):
        print("   -> Chart 4: Portfolio Stability")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # Rolling Sharpe
        roll_sharpe = self.portfolio_ret.rolling(30*24).apply(lambda x: (x.mean()/x.std())*np.sqrt(24*365) if x.std()!=0 else 0)
        ax1.plot(roll_sharpe.index, roll_sharpe, color='#FFD700', lw=1.5)
        ax1.axhline(1, color='gray', ls='--')
        ax1.axhline(0, color='red', ls='--')
        ax1.fill_between(roll_sharpe.index, 0, roll_sharpe, alpha=0.2, color='#FFD700')
        ax1.set_title("30-Day Rolling Sharpe Ratio", fontsize=12, fontweight='bold')
        
        # Drawdown
        cum = (1 + self.portfolio_ret).cumprod()
        dd = (cum / cum.cummax() - 1) * 100
        ax2.fill_between(dd.index, 0, dd, color=COLORS['bench2'], alpha=0.5)
        ax2.plot(dd.index, dd, color=COLORS['bench2'], lw=1)
        ax2.set_title("Portfolio Drawdown (%)", fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "4_portfolio_stability.png", dpi=200)
        plt.close()

    def plot_distribution(self):
        print("   -> Chart 5: Portfolio Distribution")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        ret = self.portfolio_ret[self.portfolio_ret != 0]
        sns.histplot(ret, kde=True, ax=ax1, color=COLORS['hist'], bins=60)
        ax1.set_title("Return Distribution", fontsize=12)
        
        stats.probplot(ret, dist="norm", plot=ax2)
        ax2.get_lines()[0].set_color(COLORS['hist'])
        ax2.get_lines()[1].set_color('red')
        ax2.set_title("Q-Q Plot (Fat Tails)", fontsize=12)
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "5_portfolio_distribution.png", dpi=200)
        plt.close()

    def plot_efficient_frontier(self):
        print("   -> Chart 6: Efficient Frontier (From Components)")
        if self.individual_rets.empty: return
        
        mean_ret = self.individual_rets.mean() * 24 * 365
        cov_matrix = self.individual_rets.cov() * 24 * 365
        
        num_ports = 5000
        results = np.zeros((3, num_ports))
        
        for i in range(num_ports):
            w = np.random.random(len(self.individual_rets.columns))
            w /= np.sum(w)
            p_ret = np.sum(mean_ret * w)
            p_vol = np.sqrt(np.dot(w.T, np.dot(cov_matrix, w)))
            results[0,i] = p_vol
            results[1,i] = p_ret
            results[2,i] = p_ret / p_vol if p_vol != 0 else 0
            
        # Current Portfolio
        curr_ret = self.portfolio_ret.mean() * 24 * 365
        curr_vol = self.portfolio_ret.std() * np.sqrt(24*365)
        
        plt.figure(figsize=(10, 7))
        plt.scatter(results[0,:], results[1,:], c=results[2,:], cmap='viridis', s=10, alpha=0.5)
        plt.colorbar(label='Sharpe Ratio')
        plt.scatter(curr_vol, curr_ret, marker='*', color='red', s=400, label='Current Allocation')
        
        plt.title('Efficient Frontier: Pairs Allocation', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Risk (Volatility)')
        plt.ylabel('Return')
        plt.legend()
        plt.tight_layout()
        plt.savefig(IMG_DIR / "6_portfolio_frontier.png", dpi=200)
        plt.close()

    def plot_correlation_cluster(self):
        print("   -> Chart 7: Portfolio Correlation")
        if self.individual_rets.empty: return
        
        corr = self.individual_rets.corr()
        try:
            g = sns.clustermap(corr, method='ward', cmap='vlag', center=0, 
                               figsize=(12, 12), linewidths=0.5, linecolor='#111')
            g.fig.suptitle('Portfolio Correlation Structure', fontsize=16, fontweight='bold', y=0.98)
            plt.savefig(IMG_DIR / "7_portfolio_correlation.png", dpi=200)
            plt.close()
        except: pass

    def plot_turnover_analysis(self):
        print("   -> Chart 8: Aggregate Turnover Analysis")
        
        daily_turnover = self.weighted_turnover
        cum_fees = (daily_turnover * COST_PER_TRADE * 100).cumsum()
        
        cum_net_ret = ((1 + self.portfolio_ret).cumprod() - 1) * 100
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios':[1, 2]})
        
        # Subplot 1: Daily Activity
        ax1.bar(daily_turnover.index, daily_turnover, color=COLORS['turnover'], width=0.05, alpha=0.7)
        ax1.set_title("Daily Portfolio Turnover (Volume)", fontsize=12, fontweight='bold')
        ax1.grid(color=COLORS['grid'], ls=':')
        
        # Subplot 2: Profit vs Fee
        ax2.plot(cum_net_ret.index, cum_net_ret, color=COLORS['main'], lw=2.5, label='Net Profit')
        ax2.plot(cum_fees.index, cum_fees, color=COLORS['fee'], lw=2, ls='--', label='Cumulative Fees')
        ax2.fill_between(cum_fees.index, 0, cum_fees, color=COLORS['fee'], alpha=0.15)
        
        total_fee = cum_fees.iloc[-1]
        total_net = cum_net_ret.iloc[-1]
        gross = total_net + total_fee
        
        txt = f"Gross: {gross:.1f}% | Fee: -{total_fee:.1f}% | Net: {total_net:.1f}%"
        props = dict(boxstyle='round', facecolor='#222', alpha=0.9)
        ax2.text(0.02, 0.95, txt, transform=ax2.transAxes, bbox=props, verticalalignment='top', fontfamily='monospace')
        
        ax2.set_title("Profitability vs Cost", fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(color=COLORS['grid'], ls=':')
        
        plt.tight_layout()
        plt.savefig(IMG_DIR / "8_portfolio_turnover.png", dpi=200)
        plt.close()

if __name__ == "__main__":
    try:
        report = PortfolioThesisReport()
        report.plot_performance_comparison() 
        report.plot_monthly_heatmap()        
        report.plot_monte_carlo()            
        report.plot_stability_analysis()     
        report.plot_distribution()           
        report.plot_efficient_frontier()     
        report.plot_correlation_cluster()    
        report.plot_turnover_analysis()      

        print(f"\nSUCCESS! 8 Charts for FULL PORTFOLIO saved in: {IMG_DIR}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()