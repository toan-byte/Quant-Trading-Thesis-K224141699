"""
Signal Generator V6.0 - RSI & EXIT ENHANCED
-------------------------------------------
Updates:
1. RSI Trend Filter: Thêm tham số RSI vào logic vào lệnh.
2. Exit Strategy: Chốt lời sớm (z_exit) và Cắt lỗ cứng (z_sl_margin).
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

# ================= CONFIG & PATHS =================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

for p in [MODELS_DIR, LOGS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# ================= LOGGING =================
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "SignalGenV6"
        }, ensure_ascii=False)

logger = logging.getLogger("SignalGenV6")
logger.setLevel(logging.INFO)
if logger.hasHandlers(): logger.handlers.clear()
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

try:
    sys.path.append(str(PROJECT_ROOT / "src"))
    from kalman_filter import KalmanFilterReg
except ImportError:
    logger.error("KalmanFilterReg not found")
    sys.exit(1)

# ================= NUMBA CORE LOGIC (V6.0 - RSI ENHANCED) =================
@jit(nopython=True)
def calculate_position_institutional_v6(
    z_scores,
    vol_z_scores,
    z_activity_scores,
    rsi_vals,       # [NEW] Chuỗi RSI
    carry_vals,
    z_entry_base,
    z_exit,
    z_sl_margin
):
    n = len(z_scores)
    position = np.zeros(n, dtype=np.float32)
    current_pos = 0.0
    last_trade = -100

    # Logic Entry (Đã có RSI nên không cần nhân 1.2 nữa)
    z_entry_strict = z_entry_base 

    # Logic SL Hard Thresholds
    sl_long = -z_entry_strict - z_sl_margin
    sl_short = z_entry_strict + z_sl_margin
    
    # RSI Thresholds
    RSI_OVERBOUGHT = 60.0
    RSI_OVERSOLD = 40.0

    for i in range(1, n):
        if i - last_trade < 6:
            position[i] = current_pos
            continue

        z = z_scores[i]
        vol_z = vol_z_scores[i]
        z_act = z_activity_scores[i]
        rsi = rsi_vals[i]
        carry = carry_vals[i]
        
        prev_pos = current_pos

        # ----- 1. EXIT LOGIC (THOÁT LỆNH) -----
        if current_pos != 0.0:
            # A. Panic Volatility Exit
            if vol_z > 4.0:
                current_pos = 0.0
            
            # B. Exit Chiến thuật (TP / SL)
            elif current_pos > 0: # Đang Long
                # Take Profit: Về gần mean (z > -z_exit) (vd: > -0.2)
                if z > -z_exit: current_pos = 0.0 
                # Stop Loss: Thủng đáy (z < sl_long)
                elif z < sl_long: current_pos = 0.0 
                
            elif current_pos < 0: # Đang Short
                # Take Profit: Về gần mean (z < z_exit) (vd: < 0.2)
                if z < z_exit: current_pos = 0.0
                # Stop Loss: Thủng đỉnh (z > sl_short)
                elif z > sl_short: current_pos = 0.0

        # ----- 2. ENTRY LOGIC (VÀO LỆNH) -----
        elif current_pos == 0:
            if vol_z < 4.0: # Nới lỏng Volatility Filter lên 4.0
                
                # LONG: Giá thấp + RSI vừa phải (<= 40)
                if z < -z_entry_strict and rsi < RSI_OVERSOLD:
                    # Giữ điều kiện Funding >= 0 (Cái này quan trọng để Carry xanh)
                    if carry >= 0: 
                        current_pos = 1
                
                # SHORT: Giá cao + RSI vừa phải (>= 60)
                elif z > z_entry_strict and rsi > RSI_OVERBOUGHT:
                    if carry <= 0:
                        current_pos = -1

        if current_pos != prev_pos:
            last_trade = i

        position[i] = current_pos

    return position


# ================= CORE CLASS =================
class SignalGeneratorPro:
    def __init__(self):
        self.pairs_file = MODELS_DIR / "optimized_pairs.json"

    def load_data(self, symbol):
        safe_sym = symbol.replace("/", "_")
        path = DATA_PROCESSED / f"{safe_sym}_1h_features.parquet"
        if not path.exists(): path = DATA_PROCESSED / f"{safe_sym}_1h.parquet"
        if not path.exists(): return None
        return pd.read_parquet(path).set_index("timestamp").sort_index()

    def calculate_rsi(self, series, period=14):
        """Hàm tính RSI chuẩn Wilder (EMA) - Đồng bộ với Optimizer V8"""
        series = pd.Series(series)
        delta = series.diff()
        
        # Tách Tăng/Giảm
        up = delta.clip(lower=0)
        down = -1 * delta.clip(upper=0)
        
        # Sử dụng Alpha = 1/period (tương đương Wilder's Smoothing)
        # Đây là cách tính RSI chuẩn của các chỉ báo kỹ thuật
        ma_up = up.ewm(com=period - 1, adjust=True, min_periods=period).mean()
        ma_down = down.ewm(com=period - 1, adjust=True, min_periods=period).mean()
        
        rs = ma_up / ma_down
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.fillna(50) # Fill 50 cho đoạn đầu

    def generate_signals(self):
        if not self.pairs_file.exists(): return {}
        with open(self.pairs_file, "r") as f: all_pairs = json.load(f)

        signals_store = {}
        logger.info(f"Generating V6 signals (RSI + Smart Exit) for {len(all_pairs)} pairs...")

        for p in all_pairs:
            pair = p.get("pair")
            params = p.get("optimized_params", {})

            df_y = self.load_data(p.get("y"))
            df_x = self.load_data(p.get("x"))
            if df_y is None or df_x is None: continue

            # Align Data
            data = pd.concat([
                np.log(df_y["close"]).rename("Y_log"),
                np.log(df_x["close"]).rename("X_log"),
                df_y["fundingRate"].rename("Y_fr") if "fundingRate" in df_y else pd.Series(0, index=df_y.index),
                df_x["fundingRate"].rename("X_fr") if "fundingRate" in df_x else pd.Series(0, index=df_x.index),
                df_y["close"].rename("Y_close"),
                df_x["close"].rename("X_close"),
            ], axis=1).dropna()
            
            if len(data) < 500: continue

            # Kalman Filter
            kf = KalmanFilterReg(delta=1e-3, init_beta=p.get("beta", 1.0))
            kf_res = kf.process_history(data["Y_log"], data["X_log"])
            data["beta"] = kf_res["beta"]
            data["spread"] = kf_res["spread"]
            data["z_score"] = data["spread"] / (kf_res["spread_std"] + 1e-9)

            # Features Calculation
            # 1. Volatility Z
            spread_vol = data["spread"].diff().rolling(24).std()
            long_term_vol = data["spread"].diff().rolling(24 * 90).std() + 1e-9
            data["vol_z"] = (spread_vol / long_term_vol).fillna(0)

            # 2. Activity Z
            data["z_activity"] = data["z_score"].rolling(24).std().fillna(0)

            # 3. [NEW] RSI Calculation
            data["rsi"] = self.calculate_rsi(data["spread"], period=14).fillna(50)

            # 4. Carry
            data["carry"] = data["X_fr"] - data["Y_fr"]

            # Generate Position
            # Lấy tham số Exit/SL từ file optimize, nếu chưa có thì dùng default an toàn
            opt_entry = float(params.get('z_entry', 2.0))
            opt_exit = float(params.get('z_exit', 0.2)) # [IMPORTANT] Default TP
            opt_sl = float(params.get('z_sl_margin', 4.0))

            pos = calculate_position_institutional_v6(
                data["z_score"].values,
                data["vol_z"].values,
                data["z_activity"].values,
                data["rsi"].values, 
                data["carry"].values,
                z_entry_base=opt_entry,
                z_exit=opt_exit,
                z_sl_margin=opt_sl
            )

            data["position"] = pos
            data["beta_shifted"] = data["beta"].shift(1).fillna(1.0)
            
            trades = np.sum(np.abs(np.diff(pos))) / 2
            logger.info(f"{pair:<25}: {trades:>3.0f} trades | Entry:{opt_entry} | Exit:{opt_exit} | SL:{opt_sl}")
            signals_store[pair] = data

        return signals_store

if __name__ == "__main__":
    gen = SignalGeneratorPro()
    signals = gen.generate_signals()
    
    out = MODELS_DIR / "signals_filtered.pkl"
    if signals:
        with open(out, "wb") as f: pickle.dump(signals, f)
        logger.info(f"SAVED {len(signals)} V6 SIGNALS -> {out}")