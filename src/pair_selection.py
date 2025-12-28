import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from itertools import combinations
from pathlib import Path
from sklearn.linear_model import LinearRegression
from datetime import datetime, timezone

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_PATH = PROJECT_ROOT / "logs" # Đưa ra log gốc

# Tạo thư mục nếu chưa có
for p in [MODEL_DIR, LOG_PATH]:
    p.mkdir(parents=True, exist_ok=True)

# --- TIÊU CHÍ LỌC (FILTER THRESHOLDS) ---
MIN_LOG_LIQUIDITY = 15.0    # Lọc coin rác thanh khoản thấp
MAX_PAIRS = 100             # Giới hạn số cặp tối đa để ML chạy cho nhanh
P_VALUE_THRESHOLD = 0.15    # Cointegration p-value < 0.2 (Khá chặt)
HURST_THRESHOLD = 0.70      # < 0.5 là Mean Reverting, < 0.75 là chấp nhận được
MIN_OVERLAP_HOURS = 720 # Cần ít nhất 1 tháng dữ liệu chung
MAX_HALF_LIFE = 336
MIN_HALF_LIFE = 6.0

# --- OOS CONFIG ---
CUTOFF_DATE_STR = "2024-06-01" # Mốc cắt dữ liệu Train/Test

# ---------------- LOGGING (JSON FORMAT) ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "PairSelector"
        }
        if record.exc_info:
            log_obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, ensure_ascii=False)

logger = logging.getLogger("PairSelector")
logger.setLevel(logging.INFO)

# Console
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

# File
fh = logging.FileHandler(LOG_PATH / "pair_selection.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# ---------------- MATH FUNCTIONS ----------------
def calculate_half_life(spread):
    """Tính Half-life của Mean Reversion"""
    spread_lag = spread.shift(1).dropna()
    spread_ret = spread.diff().dropna()
    
    idx = spread_lag.index.intersection(spread_ret.index)
    spread_lag = spread_lag.loc[idx]
    spread_ret = spread_ret.loc[idx]
    
    if len(spread_lag) < 100: return np.inf

    try:
        model = LinearRegression()
        X = spread_lag.values.reshape(-1, 1)
        y = spread_ret.values.reshape(-1, 1)
        model.fit(X, y)
        theta = -model.coef_[0][0]
        
        if theta <= 0: return np.inf 
        return np.log(2) / theta
    except:
        return np.inf

def calculate_hurst(series):
    """Tính Hurst Exponent"""
    try:
        lags = range(2, 100)
        # Tính độ lệch chuẩn của sai số theo các lag khác nhau
        tau = [np.sqrt(np.std(np.subtract(series[lag:], series[:-lag]))) for lag in lags]
        # Hồi quy tuyến tính log-log
        poly = np.polyfit(np.log(lags), np.log(tau), 1)
        return poly[0] * 2.0
    except:
        return 1.0 # Random walk default

def test_cointegration_ols(Y, X):
    """Kiểm định Engle-Granger Cointegration"""
    # 1. Align Data
    df_temp = pd.concat([Y, X], axis=1).dropna()
    if df_temp.empty or len(df_temp) < MIN_OVERLAP_HOURS:
        return 1.0, 0.0, 0.0, None

    Y_clean = df_temp.iloc[:, 0]
    X_clean = df_temp.iloc[:, 1]

    # 2. OLS Regression: Y = alpha + beta*X + epsilon
    X_const = sm.add_constant(X_clean)
    try:
        model = sm.OLS(Y_clean, X_const).fit()
        alpha = model.params.iloc[0]
        beta = model.params.iloc[1]
        
        # 3. Tính Spread (Residuals)
        spread = Y_clean - beta * X_clean - alpha
        
        # 4. ADF Test trên Spread
        # autolag='AIC' để tự chọn độ trễ tối ưu
        adf_result = adfuller(spread, autolag='AIC')
        p_val = adf_result[1]
        
        return p_val, beta, alpha, spread
    except Exception:
        return 1.0, 0.0, 0.0, None

# ---------------- CORE CLASS ----------------
class PairSelectorV5:
    def __init__(self):
        self.universe_prices = {} # { "BTC_USDT": Series(log_price) }
        
    def load_data(self):
        logger.info(f"Loading data from {PROCESSED_PATH}...")
        files = list(PROCESSED_PATH.glob("*_features.parquet"))
        
        if not files:
            logger.error("No data files found! Run feature_eng.py first.")
            return

        loaded = 0
        for f in files:
            symbol = f.stem.replace("_1h_features", "")
            try:
                df = pd.read_parquet(f)
                
                # Filter coin rác thanh khoản kém
                if 'liquidity_score' in df.columns:
                    if df['liquidity_score'].mean() < MIN_LOG_LIQUIDITY:
                        continue
                
                # Lấy Log Price (Đã tính ở Feature Eng hoặc tính lại cho chắc)
                # Ưu tiên dùng log_close có sẵn, nếu không thì tính
                if 'log_close' in df.columns:
                    log_price = df['log_close']
                else:
                    log_price = np.log(df['close'])
                
                # Set index timestamp để align
                log_price.index = pd.to_datetime(df['timestamp'])
                
                # Remove duplicates
                log_price = log_price[~log_price.index.duplicated(keep='first')]
                
                self.universe_prices[symbol] = log_price
                loaded += 1
            except Exception as e:
                logger.warning(f"Skipping {symbol}: {e}")
                
        logger.info(f"Successfully loaded {loaded} symbols for analysis.")

    def run_selection(self):
        symbols = list(self.universe_prices.keys())
        if len(symbols) < 2:
            logger.error("Not enough symbols to form pairs.")
            return

        combos = list(combinations(symbols, 2))
        logger.info(f"Scanning {len(combos)} potential pairs...")
        
        # === [OOS CONFIG] ===
        cutoff_dt = pd.Timestamp(CUTOFF_DATE_STR, tz="UTC")
        logger.info(f"Using OOS Cutoff Date: {CUTOFF_DATE_STR}. Selection based on In-Sample data only.")

        results = []
        
        for asset_y, asset_x in combos:
            series_y = self.universe_prices[asset_y]
            series_x = self.universe_prices[asset_x]
            
            # === [OOS SPLIT] CẮT DỮ LIỆU TRAIN ===
            # Chỉ chọn cặp dựa trên quá khứ (In-Sample)
            y_train = series_y[series_y.index < cutoff_dt]
            x_train = series_x[series_x.index < cutoff_dt]
            
            # --- FIX 1: Check Empty sau khi cắt ---
            if y_train.empty or x_train.empty: continue

            # Intersection Index (Chỉ lấy đoạn giao nhau trên tập Train)
            common_idx = y_train.index.intersection(x_train.index)
            
            if len(common_idx) < MIN_OVERLAP_HOURS:
                continue # Bỏ qua nếu dữ liệu chung quá ít
            
            # Align
            y_aligned = y_train.loc[common_idx]
            x_aligned = x_train.loc[common_idx]
            
            # Test Cointegration (Chỉ chạy trên tập Train)
            p_val, beta, alpha, spread = test_cointegration_ols(y_aligned, x_aligned)
            
            if spread is None: continue
            
            # Filter Level 1: P-Value (Quan trọng nhất)
            if p_val > P_VALUE_THRESHOLD:
                continue
                
            # Filter Level 2: Hurst
            hurst = calculate_hurst(spread.values)
            if hurst > HURST_THRESHOLD:
                continue
                
            # Filter Level 3: Half-Life
            half_life = calculate_half_life(spread)
            if half_life < MIN_HALF_LIFE or half_life > MAX_HALF_LIFE:
                continue
                
            results.append({
                "pair": f"{asset_y}-{asset_x}",
                "y": asset_y,
                "x": asset_x,
                "beta": float(beta),
                "alpha": float(alpha),
                "p_value": float(p_val),
                "hurst": float(hurst),
                "half_life": float(half_life),
                "overlap_days": int(len(common_idx) / 24)
            })

        # Sort by P-Value (Càng nhỏ càng tốt - Mean Reverting càng mạnh)
        results.sort(key=lambda x: x['p_value'])
        
        # Chọn Top N cặp tốt nhất
        selected_pairs = results[:MAX_PAIRS]
        
        self.save_outputs(selected_pairs)

    def save_outputs(self, pairs):
        if not pairs:
            logger.warning("No pairs passed the selection criteria!")
            return

        # 1. Save JSON cho ML Optimizer (Bắt buộc)
        json_path = MODEL_DIR / "selected_pairs_v4.json"
        with open(json_path, "w") as f:
            json.dump(pairs, f, indent=4)
        logger.info(f"Saved {len(pairs)} pairs to {json_path}")

        # 2. Save CSV Report cho User (Để bạn check)
        csv_path = Path("data/logs/pair_selection_report.csv") # Giữ nguyên đường dẫn cũ để bạn dễ tìm
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        
        df_res = pd.DataFrame(pairs)
        df_res.to_csv(csv_path, index=False)
        logger.info(f"Saved readable report to {csv_path}")
        
        # Print Preview
        print(f"\n{'PAIR':<20} | {'P-VAL':<8} | {'HURST':<6} | {'HL(h)':<6}")
        print("-" * 50)
        for p in pairs[:10]: # Print top 10
            print(f"{p['pair']:<20} | {p['p_value']:.4f}   | {p['hurst']:.2f}   | {p['half_life']:.1f}")

if __name__ == "__main__":
    selector = PairSelectorV5()
    selector.load_data()
    selector.run_selection()