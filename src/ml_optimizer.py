import json
import numpy as np
import pandas as pd
import logging
import sys
from pathlib import Path
from itertools import product
from numba import jit
from datetime import datetime, timezone

# ---------------- CONFIG & PATHS ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

for p in [MODELS_DIR, LOGS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# --- INSTITUTIONAL SETTINGS (STRICT MODE) ---
COST_PER_TRADE = 0.0004      # 0.04% (Phí + Trượt giá)
MIN_TRADES_PER_YEAR = 3     
MAX_TOLERABLE_DD = 35.0      # Giới hạn Drawdown chặt hơn

# --- OOS Config ---
CUTOFF_DATE_STR = "2024-06-01"

# --- Grid Search Space (High Profit Margin) ---
# Bỏ qua vùng 0.4 - 0.6 vì biên lợi nhuận quá mỏng, không đủ trả phí.
# Bắt đầu từ 0.8 (tương đương 0.8 Sigma).
PARAM_GRID = {
    'z_entry': [0.4, 0.5, 0.6, 0.7, 0.8, 1.0], 
    'z_exit': [0.0, 0.1, -0.1], 
    'z_sl_margin': [2.0, 3.0]
}

# ---------------- LOGGING ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "OptimizerProV8_Final"
        }, ensure_ascii=False)

logger = logging.getLogger("OptimizerProV8")
logger.setLevel(logging.INFO)
if logger.hasHandlers(): logger.handlers.clear()
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

# --- Import Kalman Filter ---
try:
    sys.path.append(str(PROJECT_ROOT / "src"))
    from kalman_filter import KalmanFilterReg
except ImportError:
    logger.error("Kalman Filter not found in src/")
    sys.exit(1)

# ---------------- HELPER: WILDER'S RSI ----------------
def calculate_rsi_wilder(series, period=14):
    series = pd.Series(series)
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ma_up = up.ewm(com=period - 1, adjust=True, min_periods=period).mean()
    ma_down = down.ewm(com=period - 1, adjust=True, min_periods=period).mean()
    rs = ma_up / ma_down
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50).values

# ---------------- NUMBA LOGIC V8 ----------------
@jit(nopython=True)
def simulate_strategy_v8(z_scores, vol_z_scores, rsi_vals, carry_vals, z_entry, z_exit, z_sl_margin):
    n = len(z_scores)
    position = np.zeros(n, dtype=np.int8)
    current_pos = 0
    
    sl_long = -z_entry - z_sl_margin
    sl_short = z_entry + z_sl_margin

    # Nới lỏng RSI đáng kể để không bỏ lỡ kèo
    RSI_OVERBOUGHT = 60.0
    RSI_OVERSOLD = 40.0 

    for i in range(1, n):
        z = z_scores[i]
        rsi = rsi_vals[i]
        
        if current_pos == 1:
            if z < sl_long or z > -z_exit: current_pos = 0
        elif current_pos == -1:
            if z > sl_short or z < z_exit: current_pos = 0
        
        elif current_pos == 0:
            # Chỉ lọc Volatility (> 4.5)
            if vol_z_scores[i] < 4.5:
                # ENTRY LONG
                if z < -z_entry and rsi < RSI_OVERSOLD:
                    current_pos = 1
                # ENTRY SHORT
                elif z > z_entry and rsi > RSI_OVERBOUGHT:
                    current_pos = -1
                    
        position[i] = current_pos
    return position

# ---------------- OPTIMIZER CLASS ----------------
class InstitutionalOptimizer:
    def __init__(self):
        self.pairs_file = MODELS_DIR / "selected_pairs_v4.json"

    def load_and_prep_data(self, y_sym, x_sym):
        safe_y = y_sym.replace("/", "_")
        safe_x = x_sym.replace("/", "_")
        
        p_y = DATA_PROCESSED / f"{safe_y}_1h.parquet" 
        if not p_y.exists(): p_y = DATA_PROCESSED / f"{safe_y}_1h_features.parquet"
        p_x = DATA_PROCESSED / f"{safe_x}_1h.parquet"
        if not p_x.exists(): p_x = DATA_PROCESSED / f"{safe_x}_1h_features.parquet"

        if not p_y.exists() or not p_x.exists(): return None
        
        df_y = pd.read_parquet(p_y).set_index("timestamp").sort_index()
        df_x = pd.read_parquet(p_x).set_index("timestamp").sort_index()
        
        common_idx = df_y.index.intersection(df_x.index)
        data = pd.DataFrame(index=common_idx)
        data['Y_log'] = np.log(df_y.loc[common_idx, 'close'])
        data['X_log'] = np.log(df_x.loc[common_idx, 'close'])
        
        fy = df_y.loc[common_idx, 'fundingRate'] if 'fundingRate' in df_y else 0
        fx = df_x.loc[common_idx, 'fundingRate'] if 'fundingRate' in df_x else 0
        data['carry'] = fx - fy
        
        return data.dropna()

    def calculate_metrics(self, returns, trades_count):
        if len(returns) < 100 or trades_count < 1: return -999, 0
        mean = np.mean(returns)
        std = np.std(returns)
        if std == 0: return -999, 0
        
        sharpe = mean / std * np.sqrt(24 * 365)
        
        cum = np.cumsum(returns)
        dd = np.maximum.accumulate(cum) - cum
        max_dd_pct = np.max(dd) * 100 
        return sharpe, max_dd_pct

    def optimize_pair(self, pair_data, beta_init):
        kf = KalmanFilterReg(delta=1e-3, init_beta=beta_init)
        res = kf.process_history(pair_data['Y_log'], pair_data['X_log'])
        
        z_scores = (res['spread'] / res['spread_std'].replace(0, 1e-9)).values
        rsi_vals = calculate_rsi_wilder(res['spread'], period=14)
        
        spread_vol = pd.Series(res['spread']).diff().rolling(24).std()
        long_term_vol = spread_vol.rolling(24*90).std() + 1e-9
        vol_z = (spread_vol / long_term_vol).fillna(0).values
        carry_vals = pair_data['carry'].values
        
        ret_y = pair_data['Y_log'].diff().fillna(0).values
        ret_x = pair_data['X_log'].diff().fillna(0).values
        beta_shifted = res['beta'].shift(1).fillna(1.0).values
        spread_rets = ret_y - (beta_shifted * ret_x)
        
        cutoff_dt = pd.Timestamp(CUTOFF_DATE_STR, tz='UTC')
        train_mask = pair_data.index < cutoff_dt
        
        if np.sum(train_mask) < 1500: return None

        # Data Slicing
        z_train = z_scores[train_mask]
        vol_z_train = vol_z[train_mask]
        rsi_train = rsi_vals[train_mask]
        carry_train = carry_vals[train_mask]
        rets_train = spread_rets[train_mask]
        
        results = []
        configs = list(product(PARAM_GRID['z_entry'], PARAM_GRID['z_exit'], PARAM_GRID['z_sl_margin']))
        
        for z_en, z_ex, z_sl in configs:
            if z_en <= z_ex + 0.2: continue 
            
            pos = simulate_strategy_v8(z_train, vol_z_train, rsi_train, carry_train, z_en, z_ex, z_sl)
            trades = np.abs(np.diff(pos)) 
            num_trades = np.sum(trades) / 2.0
            
            strat_ret = pos[:-1] * rets_train[1:]
            costs = trades * COST_PER_TRADE
            if len(costs) > len(strat_ret): costs = costs[:len(strat_ret)]
            
            net_ret = strat_ret - costs
            sharpe, max_dd = self.calculate_metrics(net_ret, num_trades)
            
            results.append({
                'z_entry': z_en, 'z_exit': z_ex, 'z_sl': z_sl,
                'sharpe': sharpe, 'max_dd': max_dd, 'trades': num_trades
            })
            
        return pd.DataFrame(results), z_scores, vol_z, rsi_vals, carry_vals, spread_rets, train_mask

    # --- ROBUSTNESS SCORING ---
    def select_best_robust_param(self, df_res, min_trades):
        # Chấp nhận Sharpe cực thấp ở Train (0.05) để giữ cặp
        df_valid = df_res[
            (df_res['trades'] >= min_trades * 0.3) & # Giảm yêu cầu số lượng lệnh
            (df_res['max_dd'] < 45.0) &              # Nới DD lên 45%
            (df_res['sharpe'] > 0.05)                
        ].copy()
        
        if df_valid.empty: return None
        
        df_valid['robust_score'] = 0.0
        
        for idx, row in df_valid.iterrows():
            neighbors = df_valid[
                (df_valid['z_exit'] == row['z_exit']) &
                (abs(df_valid['z_entry'] - row['z_entry']) <= 0.31)
            ]
            
            avg_sharpe = neighbors['sharpe'].mean()
            
            # Điểm = Sharpe trung bình + thưởng cho số lượng lệnh
            score = avg_sharpe + (np.log1p(row['trades']) * 0.1)
            
            # Chỉ trừ điểm nặng nếu hàng xóm có đứa bị CHÁY (Sharpe < -1.0)
            if neighbors['sharpe'].min() < -1.0: 
                score -= 2.0
                
            df_valid.at[idx, 'robust_score'] = score
            
        return df_valid.loc[df_valid['robust_score'].idxmax()].to_dict()
    def run(self):
        if not self.pairs_file.exists(): return
        with open(self.pairs_file) as f: pairs = json.load(f)
        
        final_list = []
        logger.info(f"STARTING OPTIMIZATION V8 (INSTITUTIONAL GRADE)...")
        print(f"{'PAIR':<25} | {'ENTRY':<6} | {'EXIT':<6} | {'SHARPE (Train/Test)'} | {'SCORE'}")
        print("-" * 95)
        
        for p in pairs:
            pair_name = p.get('pair')
            data = self.load_and_prep_data(p['y'], p['x'])
            if data is None: continue
            
            opt_res = self.optimize_pair(data, p.get('beta', 1.0))
            if opt_res is None: continue 
            
            df_results, z, vol_z, rsi, carry, rets, train_mask = opt_res
            if df_results.empty: continue
            
            train_years = np.sum(train_mask) / (24*365)
            min_req_trades = max(MIN_TRADES_PER_YEAR, int(MIN_TRADES_PER_YEAR * train_years))
            
            best = self.select_best_robust_param(df_results, min_req_trades)
            
            if best:
                # Full Backtest
                pos_full = simulate_strategy_v8(z, vol_z, rsi, carry, best['z_entry'], best['z_exit'], best['z_sl'])
                
                pos_holding = pos_full[:-1]
                trades_diff = np.abs(np.diff(pos_full))
                costs = trades_diff * COST_PER_TRADE
                
                strat_ret = pos_holding * rets[1:] 
                if len(costs) > len(strat_ret): costs = costs[:len(strat_ret)]
                net_ret_full = strat_ret - costs
                
                test_rets = net_ret_full[~train_mask[:-1]] 
                sharpe_test, _ = self.calculate_metrics(test_rets, 100)
                
                # Filter Sharpe Test > 0 (Không chấp nhận lỗ ở Test)
                if sharpe_test > 0.0:
                    print(f"{pair_name:<25} | {best['z_entry']:.2f}   | {best['z_exit']:.2f}   | {best['sharpe']:.2f} / {sharpe_test:.2f}     | {best['robust_score']:.2f}")
                    
                    p['optimized_params'] = {
                        'z_entry': float(best['z_entry']),
                        'z_exit': float(best['z_exit']),
                        'z_sl_margin': float(best['z_sl']),
                        'sharpe_train': float(best['sharpe']),
                        'sharpe_test': float(sharpe_test),
                        'robustness_score': float(best['robust_score']),
                        'rsi_period': 14
                    }
                    final_list.append(p)
                
        with open(MODELS_DIR / "optimized_pairs.json", 'w') as f:
            json.dump(final_list, f, indent=4)
        logger.info(f"Done. Saved {len(final_list)} Institutional-Grade pairs.")

if __name__ == "__main__":
    InstitutionalOptimizer().run()