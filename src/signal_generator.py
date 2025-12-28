"""
Signal Generator Pro V3.0 - FINAL THESIS EDITION
------------------------------------------------
Upgrades:
1. Export CSV debug cho top pairs (Giảng viên check).
2. Thống kê tần suất lệnh (Trades/Month) để đảm bảo ý nghĩa thống kê.
3. Fix Beta Shift & Numba Logic chuẩn.
"""

import json
import pandas as pd
import numpy as np
import logging
import sys
import pickle
from pathlib import Path
from numba import jit
from datetime import datetime, timezone

# ---------------- CONFIG & PATHS ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"
DEBUG_DIR = PROJECT_ROOT / "data" / "debug_signals" # Thư mục lưu CSV để check

for p in [MODELS_DIR, LOGS_DIR, DEBUG_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Ngưỡng chấp nhận cặp
MIN_SHARPE_TEST_THRESHOLD = -10 
MAX_FR_ZSCORE = 5.0 
FR_LIMIT = float(MAX_FR_ZSCORE)
MIN_TRADES_PER_MONTH = 2.0 # Cảnh báo nếu ít hơn 2 lệnh/tháng

# ---------------- LOGGING ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "SignalGenPro"
        }
        return json.dumps(log_obj, ensure_ascii=False)

logger = logging.getLogger("SignalGenPro")
logger.setLevel(logging.INFO)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)
fh = logging.FileHandler(LOGS_DIR / "signal_gen.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# ---------------- IMPORT KALMAN ----------------
try:
    sys.path.append(str(PROJECT_ROOT / "src"))
    from kalman_filter import KalmanFilterReg
except ImportError:
    logger.error("KalmanFilterReg module not found in src/")
    sys.exit(1)

# ---------------- NUMBA LOGIC ----------------
@jit(nopython=True)
def calculate_position_fast(z_scores, y_fr_z, x_fr_z, z_entry, z_exit, z_sl_margin, max_fr):
    n = len(z_scores)
    position = np.zeros(n, dtype=np.int8)
    current_pos = 0
    
    sl_long_thresh = -z_entry - z_sl_margin
    sl_short_thresh = z_entry + z_sl_margin

    for i in range(1, n):
        z = z_scores[i]
        
        # STOPLOSS
        if current_pos == 1 and z < sl_long_thresh: current_pos = 0 
        elif current_pos == -1 and z > sl_short_thresh: current_pos = 0 
        
        # ENTRY
        elif current_pos == 0:
            if z < -z_entry:
                if (y_fr_z[i] < max_fr) and (x_fr_z[i] > -max_fr):
                    current_pos = 1
            elif z > z_entry:
                if (y_fr_z[i] > -max_fr) and (x_fr_z[i] < max_fr):
                    current_pos = -1
        # EXIT            
        elif current_pos == 1 and z > -z_exit: current_pos = 0
        elif current_pos == -1 and z < z_exit: current_pos = 0
            
        position[i] = current_pos
    return position

# ---------------- CORE CLASS ----------------
class SignalGeneratorPro:
    def __init__(self):
        self.pairs_file = MODELS_DIR / "optimized_pairs.json"
        
    def load_data(self, symbol):
        path = DATA_PROCESSED / f"{symbol}_1h_features.parquet"
        if not path.exists(): return None
        return pd.read_parquet(path).set_index("timestamp").sort_index()

    def generate_signals(self):
        if not self.pairs_file.exists():
            logger.error(f"Optimized pairs file not found: {self.pairs_file}")
            return {}
            
        with open(self.pairs_file, 'r') as f:
            all_pairs = json.load(f)
            
        # Sắp xếp cặp theo Sharpe Train giảm dần để ưu tiên xuất CSV cặp xịn nhất
        all_pairs.sort(key=lambda x: x.get('optimized_params', {}).get('sharpe_train', -999), reverse=True)

        pairs_to_use = [
            p for p in all_pairs 
            if p.get('optimized_params', {}).get('sharpe_test', -999) >= MIN_SHARPE_TEST_THRESHOLD
        ]
            
        signals_store = {}
        logger.info(f"Processing {len(pairs_to_use)} candidate pairs...")
        
        for i, p in enumerate(pairs_to_use):
            pair_name = p.get('pair') or p.get('pair_name')
            y_sym = p.get('y') or p.get('asset_y')
            x_sym = p.get('x') or p.get('asset_x')
            params = p['optimized_params'] 
            
            # Load Data
            df_y = self.load_data(y_sym)
            df_x = self.load_data(x_sym)
            if df_y is None or df_x is None: continue

            try:
                data = pd.concat([
                    np.log(df_y['close']).rename('Y_log'),
                    np.log(df_x['close']).rename('X_log'),
                    df_y['fr_zscore'].rename('Y_fr_z'),
                    df_x['fr_zscore'].rename('X_fr_z'),
                    df_y['close'].rename('Y_close'), 
                    df_x['close'].rename('X_close'),
                    # Lấy thêm Liquidity để check thủ công nếu cần
                    df_y['liquidity_score'].rename('Y_liq'),
                    df_x['liquidity_score'].rename('X_liq')
                ], axis=1, join='inner').dropna()
            except Exception as e:
                logger.warning(f"Align error {pair_name}: {e}")
                continue

            # Kalman Filter
            beta_init = p.get('beta') or p.get('hedge_ratio') or 1.0
            kf = KalmanFilterReg(delta=1e-3, init_beta=beta_init)
            kf_res = kf.process_history(data['Y_log'], data['X_log'])
            
            data['beta'] = kf_res['beta']
            data['spread'] = kf_res['spread']
            data['z_score'] = data['spread'] / kf_res['spread_std'].replace(0, 1e-9)
            
            # Generate Position
            pos_arr = calculate_position_fast(
                data['z_score'].values,
                data['Y_fr_z'].values,
                data['X_fr_z'].values,
                float(params['z_entry']),
                float(params['z_exit']),
                float(params['z_sl_margin']),
                FR_LIMIT
            )
            
            data['position'] = pos_arr
            data['beta_shifted'] = data['beta'].shift(1).fillna(1.0)
            
            # --- [NEW] STATS CHECK (Frequency Analysis) ---
            num_trades = np.sum(np.abs(np.diff(pos_arr))) / 2.0
            months = (data.index[-1] - data.index[0]).days / 30.0
            trades_per_month = num_trades / months if months > 0 else 0
            
            logger.info(f"{pair_name}: {num_trades:.0f} trades (~{trades_per_month:.1f}/month). Sharpe Train: {params['sharpe_train']:.2f}")
            
            if trades_per_month < MIN_TRADES_PER_MONTH:
                logger.warning(f"{pair_name} has very low frequency ({trades_per_month:.1f}/mo). Consider relaxing Z-Entry.")

            # --- [NEW] EXPORT CSV FOR TOP 3 PAIRS ---
            if i < 3: # Chỉ lưu 3 cặp tốt nhất để đỡ tốn ổ cứng
                debug_file = DEBUG_DIR / f"{pair_name}_debug.csv"
                # Chỉ lưu các cột cần thiết để nhẹ file
                cols_to_save = ['Y_close', 'X_close', 'z_score', 'position', 'beta', 'Y_fr_z', 'X_fr_z']
                data[cols_to_save].to_csv(debug_file)
                logger.info(f"Saved DEBUG CSV for {pair_name} -> {debug_file}")

            signals_store[pair_name] = data
            
        return signals_store

# ---------------- RUNNER ----------------
if __name__ == "__main__":
    gen = SignalGeneratorPro()
    signals = gen.generate_signals()
    
    OUTPUT_PATH = MODELS_DIR / "signals_filtered.pkl"
    if signals:
        with open(OUTPUT_PATH, 'wb') as f:
            pickle.dump(signals, f)
        logger.info(f"FINAL: {len(signals)} pairs processed. Saved to {OUTPUT_PATH}")
    else:
        logger.error("No signals generated! Check your optimizer results.")