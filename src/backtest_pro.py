import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
import pickle
from pathlib import Path
from datetime import datetime, timezone

# --- CONFIG ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs" # Log ra thư mục gốc

# THAM SỐ VỐN
INITIAL_CAPITAL = 10000.0 
COST_PER_TRADE = 0.0004    # 0.04% (0.02% Maker Fee + 0.02% Slippage)
TARGET_LEVERAGE = 1.0      # Đòn bẩy mục tiêu

# THAM SỐ LỌC (FILTERING)
MIN_SHARPE_THRESHOLD = -10 
MIN_TRADE_COUNT = 2
MIN_AVG_PROFIT_PER_TRADE_THRESHOLD = COST_PER_TRADE * 1.1

# THAM SỐ KELLY
USE_KELLY = True         
KELLY_FRACTION = 0.2     

# VISUALIZATION
OOS_DATE_STR = "2024-06-01" # Mốc vẽ đường kẻ trên biểu đồ

# Output Files
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"

# Logging Setup
logger = logging.getLogger("BacktesterV4")
logging.basicConfig(level=logging.INFO, format='%(message)s')
# Thêm File Handler
fh = logging.FileHandler(LOGS_DIR / "backtest.json.log", encoding='utf-8')
logger.addHandler(fh)

for p in [MODELS_DIR, LOGS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

class Backtester:
    def __init__(self, signals):
        self.signals = signals
        self.results = {}
        self.portfolio_curve = pd.Series(dtype=float)
    def plot_equity_pro(self):
        """Vẽ biểu đồ chuyên nghiệp cho Đồ án"""
        plt.style.use('dark_background')
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        
        df_plot = pd.DataFrame({'equity': self.portfolio_curve}, index=self.portfolio_curve.index)
        peak = df_plot['equity'].cummax()
        df_plot['drawdown'] = (df_plot['equity'] - peak) / peak * 100
        
        oos_dt = pd.Timestamp(OOS_DATE_STR, tz='UTC')
        train_mask = df_plot.index < oos_dt
        test_mask = df_plot.index >= oos_dt

        # Equity Curve
        ax1.plot(df_plot.index[train_mask], df_plot['equity'][train_mask], color='#00ff9d', lw=2, label='In-Sample (Train)')
        if test_mask.any():
            ax1.plot(df_plot.index[test_mask], df_plot['equity'][test_mask], color='#ffab00', lw=2.5, label='Out-of-Sample (Test)')
            ax1.axvspan(df_plot.index[test_mask][0], df_plot.index[test_mask][-1], color='#ffab00', alpha=0.05)

        ax1.axvline(oos_dt, color='white', linestyle='--', alpha=0.6, label='OOS Cutoff')
        ax1.set_ylabel('Portfolio Value ($)', fontsize=12, color='gray')
        ax1.grid(True, alpha=0.1, ls=':')
        ax1.legend(loc='upper left', frameon=True, facecolor='#121212')

        # Drawdown
        ax2.fill_between(df_plot.index, 0, df_plot['drawdown'], color='#ff3a3a', alpha=0.4, label='Drawdown %')
        ax2.plot(df_plot.index, df_plot['drawdown'], color='#ff3a3a', lw=0.7, alpha=0.8)
        ax2.set_ylabel('Drawdown (%)', fontsize=12, color='gray')
        ax2.grid(True, alpha=0.1, ls=':')

        # Title Info
        total_ret = (df_plot['equity'].iloc[-1] / INITIAL_CAPITAL - 1) * 100
        daily_ret = df_plot['equity'].pct_change()
        sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(24*365) if daily_ret.std() != 0 else 0
        mdd = df_plot['drawdown'].min()

        title_str = f"FINAL PORTFOLIO EQUITY CURVE\nNet Return: {total_ret:.2f}% | Sharpe: {sharpe:.2f} | Max DD: {mdd:.2f}%"
        plt.suptitle(title_str, fontsize=16, fontweight='bold', color='white', y=0.97)

        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        plt.xticks(rotation=30)
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.94])
        out_path = LOGS_DIR / "final_equity_thesis_ready.png"
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        logger.info(f"Chart saved to {out_path}")

    def filter_stats(self, stats):
        debug_msg = []
        if stats['total_trades'] < MIN_TRADE_COUNT:
            debug_msg.append(f"Ít lệnh ({stats['total_trades']})")
        if stats['sharpe'] < 0:
            debug_msg.append(f"Sharpe âm ({stats['sharpe']:.2f})")
            
        reason = "Chấp nhận (God Mode)" 
        if debug_msg:
            reason += f" - Cảnh báo: {', '.join(debug_msg)}"
        return True, reason

    def calculate_kelly_weight(self, mean, var):
        if var == 0 or mean <= 0: return 0.0
        return mean / var

    def run_backtest(self):
        logger.info("=" * 65)
        logger.info(f"STARTING BACKTEST V4.1 (Fee: {COST_PER_TRADE*100}%)")
        logger.info(f"OOS Cutoff: {OOS_DATE_STR}")
        logger.info("=" * 65)
        summary_stats = []
        valid_pairs_returns = pd.DataFrame()
        pair_metrics_for_kelly = {}
        all_pair_stats = []

        # --- BƯỚC 1: TÍNH PNL TỪNG CẶP ---
        for pair, df in self.signals.items():
            df.index = pd.to_datetime(df.index)
            if df.empty: continue

            # Tính Returns của từng chân (Leg)
            df['ret_y'] = df['Y_log'].diff().fillna(0)
            df['ret_x'] = df['X_log'].diff().fillna(0)
            
            # [QUAN TRỌNG] Beta Hedging Logic
            # Dùng beta_shifted (đã tính ở SignalGen) để đảm bảo không nhìn tương lai
            if 'beta_shifted' in df.columns:
                hedge_ratio = df['beta_shifted']
            else:
                # Fallback nếu file cũ chưa có cột này
                hedge_ratio = df['beta'].shift(1).fillna(1.0)

            # Vị thế nến trước
            prev_pos = df['position'].shift(1).fillna(0)
            
            # Spread Return = RetY - Beta * RetX
            spread_ret = df['ret_y'] - (hedge_ratio * df['ret_x'])
            
            # Strategy Return (Gross)
            df['strategy_ret'] = prev_pos * spread_ret 
            
            # Trừ phí (Cost)
            trades = df['position'].diff().abs().fillna(0)
            costs = trades * COST_PER_TRADE
            
            # Net Return
            df['net_ret'] = df['strategy_ret'] - costs
            
            # Tính Stats
            stats = self.calculate_stats(df)
            stats['pair'] = pair
            all_pair_stats.append(stats)

            # Lọc cặp
            is_passed, reason = self.filter_stats(stats)
            
            if is_passed:
                valid_pairs_returns[pair] = df['net_ret']
                summary_stats.append(stats)
                
                # Metric cho Kelly (Mean/Var của nến 1H)
                pair_metrics_for_kelly[pair] = {
                    'mean': df['net_ret'].mean(),
                    'var': df['net_ret'].var()
                }
                logger.info(f"{pair:<20} | Sharpe: {stats['sharpe']:.2f} | Trades: {stats['total_trades']}")
            else:
                # logger.info(f"{pair:<20} | {reason}")
                pass

        if valid_pairs_returns.empty:
            logger.error("KHÔNG CÓ CẶP NÀO ĐẠT CHUẨN! Hãy giảm phí hoặc nới lỏng bộ lọc.")
            return

        # --- BƯỚC 2: PHÂN BỔ VỐN (KELLY) ---
        final_weights = {}
        
        # Cấu hình Ràng buộc (Constraints)
        MAX_WEIGHT_CAP = 0.30  # Tối đa 30% cho 1 cặp (Tránh tất tay)
        MIN_WEIGHT_FLOOR = 0.05 # Tối thiểu 5% (Nếu thấp hơn thì bỏ luôn cho đỡ tốn công quản lý)
        KELLY_MULTIPLIER = 0.5 # Half-Kelly (Tiêu chuẩn an toàn của Quỹ)

        if USE_KELLY:
            logger.info("Calculating Constrained Kelly Weights...")
            
            raw_weights = {}
            total_score = 0
            
            # 1. Tính toán trọng số thô dựa trên Sharpe/Variance
            for pair, metrics in pair_metrics_for_kelly.items():
                mean = metrics['mean']
                var = metrics['var']
                
                if var == 0 or mean <= 0:
                    w = 0
                else:
                    # Công thức Kelly: f = mean / variance
                    w = (mean / var) * KELLY_MULTIPLIER
                
                raw_weights[pair] = w
            
            # 2. Chuẩn hóa (Normalize) để tổng trọng số = TARGET_LEVERAGE (thường là 1.0)
            sum_raw = sum(raw_weights.values())
            
            if sum_raw == 0:
                logger.warning("Kelly calculated 0 exposure. Fallback to Equal Weight.")
                # Fallback nếu Kelly ra 0 hết
                count = len(valid_pairs_returns.columns)
                w = min(MAX_WEIGHT_CAP, TARGET_LEVERAGE / count) if count > 0 else 0
                for p in valid_pairs_returns.columns: final_weights[p] = w
            else:
                # Scale các trọng số để tổng = 1.0 (hoặc leverage mục tiêu)
                scale_factor = TARGET_LEVERAGE / sum_raw
                
                for pair, w_raw in raw_weights.items():
                    # Scale lên
                    w_final = w_raw * scale_factor
                    
                    # 3. ÁP DỤNG RÀNG BUỘC (CONSTRAINTS) - CHUẨN QUANT
                    if w_final > MAX_WEIGHT_CAP:
                        w_final = MAX_WEIGHT_CAP # Cắt trần
                    elif w_final < MIN_WEIGHT_FLOOR:
                        w_final = 0.0 # Bỏ qua cặp quá nhỏ
                        
                    final_weights[pair] = w_final
                
                # (Optional) Re-normalize lại lần nữa nếu sau khi cắt trần tổng < 1
                # Nhưng an toàn nhất là cứ để < 1 (giữ tiền mặt)
        
        else:
            # --- EQUAL WEIGHT (Fallback) ---
            logger.info("Using Equal Weight Allocation...")
            count = len(valid_pairs_returns.columns)
            w = min(MAX_WEIGHT_CAP, TARGET_LEVERAGE / count) if count > 0 else 0
            for pair in valid_pairs_returns.columns:
                final_weights[pair] = w

        # Lưu file allocation
        with open(KELLY_FILE, 'w') as f:
            json.dump(final_weights, f, indent=4)
        
        # In bảng phân bổ đẹp
        logger.info("-" * 55)
        logger.info(f"{'PAIR':<20} | {'MODE':<8} | {'WEIGHT':<8} | {'LEVERAGE'}")
        logger.info("-" * 55)
        for pair, w in final_weights.items():
            mode_str = "KELLY" if USE_KELLY else "EQUAL"
            logger.info(f"{pair:<20} | {mode_str:<8} | {w*100:>5.1f}%   | {w:.2f}x")
        logger.info("-" * 55)

        # --- BƯỚC 3: PORTFOLIO SIMULATION ---
        weighted_returns = valid_pairs_returns.copy()
        for pair in weighted_returns.columns:
            weighted_returns[pair] = weighted_returns[pair] * final_weights[pair]
            
        portfolio_ret = weighted_returns.sum(axis=1)
        self.portfolio_curve = INITIAL_CAPITAL * (1 + portfolio_ret).cumprod()
        
        self.print_report(portfolio_ret, all_pair_stats, final_weights)
        total_ret = (self.portfolio_curve.iloc[-1] / INITIAL_CAPITAL) - 1
        daily_ret = portfolio_ret.mean()
        sharpe = (daily_ret / portfolio_ret.std()) * np.sqrt(24*365) if portfolio_ret.std() != 0 else 0
        peak = self.portfolio_curve.cummax()
        mdd = ((self.portfolio_curve - peak) / peak).min()

        logger.info(f"\nFINAL RESULT: Sharpe: {sharpe:.2f} | Return: {total_ret*100:.2f}% | MDD: {mdd*100:.2f}%")
        
        self.plot_equity_pro()

    def calculate_stats(self, df):
        total_trades = df['position'].diff().abs().sum() / 2
        if total_trades < 1:
            return {'sharpe': 0, 'total_trades': 0, 'total_return': 0, 'max_drawdown': 0}

        mean_ret = df['net_ret'].mean()
        std_ret = df['net_ret'].std()
        # Annualize Sharpe (24h * 365d)
        sharpe = (mean_ret / std_ret) * np.sqrt(24 * 365) if std_ret != 0 else 0

        cum = (1 + df['net_ret']).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        
        return {
            'sharpe': sharpe,
            'total_trades': int(total_trades),
            'total_return': cum.iloc[-1] - 1,
            'max_drawdown': dd.min()
        }

    def print_report(self, returns, all_stats, weights):
        total_ret = (self.portfolio_curve.iloc[-1] / INITIAL_CAPITAL) - 1
        sharpe = np.mean(returns) / np.std(returns) * np.sqrt(365*24) if np.std(returns) != 0 else 0
        
        peak = self.portfolio_curve.cummax()
        mdd = ((self.portfolio_curve - peak) / peak).min()

        print("\n" + "=" * 60)
        print(f"PORTFOLIO PERFORMANCE SUMMARY")
        print("=" * 60)
        print(f"Final Equity:   ${self.portfolio_curve.iloc[-1]:,.2f}")
        print(f"Total Return:   {total_ret * 100:.2f}%")
        print(f"Sharpe Ratio:   {sharpe:.2f}")
        print(f"Max Drawdown:   {mdd * 100:.2f}%")
        print("=" * 60)
        

# --- RUNNER ---
if __name__ == "__main__":
    
    pkl_path = MODELS_DIR / "signals_filtered.pkl"
    try:
        with open(pkl_path, 'rb') as f:
            signals = pickle.load(f)
        
        bt = Backtester(signals)
        bt.run_backtest()
    except FileNotFoundError:
        print(f"File not found: {pkl_path}")