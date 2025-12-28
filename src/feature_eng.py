import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
LOG_PATH = PROJECT_ROOT / "logs" # Đã sửa để lưu ra thư mục logs gốc

for p in [PROCESSED_PATH, LOG_PATH]:
    p.mkdir(parents=True, exist_ok=True)

# Window settings (Timeframe = 1H) - GIỮ NGUYÊN
WIN_ZSCORE = 168        # 1 tuần (Price Spread baseline)
WIN_VOLATILITY = 24     # 24 giờ
WIN_FR_LONG = 720       # 30 ngày (Funding Rate Baseline)
WIN_OU = 168            # 1 tuần (Single Asset OU Params)
WIN_OI_MOMENTUM = 24    # 24 giờ
WIN_LS_MOMENTUM = 12    # 12 giờ

# ---------------- LOGGING (JSON FORMAT) ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "FeatureEng"
        }
        if record.exc_info:
            log_obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, ensure_ascii=False)

logger = logging.getLogger("FeatureEng")
logger.setLevel(logging.INFO)

# Console Handler
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

# File Handler (Lưu log JSON ra file chung với Data Loader)
fh = logging.FileHandler(LOG_PATH / "feature_eng.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# ---------------- CORE LOGIC ----------------

def calculate_ou_params_vectorized(series, window):
    """
    Ước lượng tham số OU cho Single Asset. (Logic cũ giữ nguyên)
    """
    x = series.shift(1)
    y = series
    
    cov_xy = y.rolling(window).cov(x)
    var_x = x.rolling(window).var()
    mean_x = x.rolling(window).mean()
    mean_y = y.rolling(window).mean()
    
    # Clip Beta để tránh lỗi chia cho 0 hoặc log số âm
    beta = (cov_xy / (var_x + 1e-9)).clip(0.001, 0.999)
    alpha = mean_y - (beta * mean_x)
    
    preds = alpha + beta * x
    residuals = y - preds
    sigma_eps = residuals.rolling(window).std()

    theta = -np.log(beta)
    mu = alpha / (1 - beta + 1e-9)
    
    # Sigma OU chuẩn lý thuyết
    term = (2 * theta) / (1 - beta**2 + 1e-9)
    sigma_ou = sigma_eps * np.sqrt(term.clip(0, None))
    
    return theta, mu, sigma_ou

def process_single_file(file_path):
    symbol = file_path.stem.replace("_1h", "") # raw filename format
    
    result_meta = {
        "symbol": symbol,
        "status": "FAILED",
        "rows": 0,
        "error": None
    }

    try:
        df = pd.read_parquet(file_path)
        if df.empty:
            result_meta["error"] = "Empty DataFrame"
            return result_meta
        
        # Check Length
        min_required = max(WIN_ZSCORE, WIN_OU, WIN_FR_LONG) + 24
        if len(df) < min_required:
            result_meta["error"] = f"Not enough data ({len(df)} < {min_required})"
            return result_meta

        df = df.sort_values("timestamp").reset_index(drop=True)
        
        # ======================================================
        # 0. DATA GUARD
        # ======================================================
        for col, default_val in [('open_interest', 0.0), ('ls_ratio', 1.0)]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                df[col] = df[col].replace(0, np.nan).ffill().bfill()
            else:
                df[col] = default_val

        if 'fundingRate' in df.columns:
            df['fundingRate'] = pd.to_numeric(df['fundingRate'], errors='coerce').ffill().fillna(0.0)
        else:
            df['fundingRate'] = 0.0

        # ======================================================
        # 1. BASE FEATURES
        # ======================================================
        safe_close = df["close"].replace(0, np.nan).ffill()
        df["log_close"] = np.log(safe_close)
        df["log_ret"] = np.log(safe_close / safe_close.shift(1)).fillna(0)
        df["volatility_24h"] = df["log_ret"].rolling(WIN_VOLATILITY).std().shift(1).fillna(0)
        df["dollar_volume"] = df["close"] * df["volume"]

        # ======================================================
        # 2. DUAL METRIC SYSTEM
        # ======================================================
        # Funding Z-Score
        fr_mean = df["fundingRate"].rolling(WIN_FR_LONG).mean()
        fr_std = df["fundingRate"].rolling(WIN_FR_LONG).std().replace(0, 1e-9)
        df["fr_zscore"] = ((df["fundingRate"] - fr_mean) / fr_std).clip(-4.0, 4.0).fillna(0)

        # Liquidity
        liq_avg = df["dollar_volume"].rolling(24).mean().replace(0, np.nan).ffill().bfill()
        df["liquidity_score"] = np.log1p(liq_avg).fillna(0)

        # OI & LS Features
        df["oi_trend_24h"] = df["open_interest"].pct_change(WIN_OI_MOMENTUM).shift(1).fillna(0)
        
        oi_safe = df["open_interest"].replace(0, np.nan).ffill()
        oi_log_change = np.log(oi_safe / oi_safe.shift(1)).fillna(0)
        df["oi_volatility_24h"] = oi_log_change.rolling(WIN_OI_MOMENTUM).std().shift(1).fillna(0)

        df["log_ls_ratio"] = np.log(df["ls_ratio"])
        df["ls_momentum_12h"] = df["log_ls_ratio"].rolling(WIN_LS_MOMENTUM).mean().shift(1).fillna(0)
        df = df.drop(columns=["log_ls_ratio"])
        
        # ======================================================
        # 3. MEAN REVERSION (Restored Z-Score Logic - PRESERVED)
        # ======================================================
        # Logic tính spread so với MA tuần (Mean Reversion basis)
        ma_weekly_log = df["log_close"].rolling(WIN_ZSCORE).mean()
        df["spread"] = df["log_close"] - ma_weekly_log
        
        # --- ĐOẠN QUAN TRỌNG BẠN YÊU CẦU GIỮ ---
        spread_mean = df["spread"].rolling(WIN_ZSCORE).mean()
        spread_std = df["spread"].rolling(WIN_ZSCORE).std().replace(0, 1e-6)
        df["z_score_price"] = (df["spread"] - spread_mean) / spread_std
        # ---------------------------------------
        
        # OU Parameters (Vectorized)
        theta, mu, sigma_ou = calculate_ou_params_vectorized(df["spread"], WIN_OU)
        df["ou_theta"] = theta.fillna(0)
        df["ou_mu"] = mu.fillna(0)
        df["ou_sigma"] = sigma_ou.fillna(0)

        # ======================================================
        # 4. CLEANUP & SAVE
        # ======================================================
        # Cắt bỏ phần warm-up data (NaN)
        df = df.iloc[min_required:].reset_index(drop=True)
        
        output_cols = [
            "timestamp", "open", "high", "low", "close", "volume", 
            "fundingRate",          
            "volatility_24h",       
            "fr_zscore",            
            "liquidity_score",      
            "open_interest",        
            "ls_ratio",             
            "oi_trend_24h",         
            "oi_volatility_24h",    
            "ls_momentum_12h",      
            "ou_theta", "ou_mu", "ou_sigma",
            "z_score_price" # Cột quan trọng
        ]
        
        final_cols = [c for c in output_cols if c in df.columns]
        df_out = df[final_cols].copy()

        # Final Guard: Chuyển float64 -> float32 để tiết kiệm bộ nhớ và xử lý Inf/NaN
        numeric_cols = df_out.select_dtypes(include=[np.number]).columns
        for c in numeric_cols:
            if c != "timestamp":
                # Replace Inf with NaN, then Fillna with 0
                df_out[c] = df_out[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
                df_out[c] = df_out[c].astype("float32")

        out_file = PROCESSED_PATH / f"{symbol}_1h_features.parquet"
        df_out.to_parquet(out_file, index=False)
        
        # Update Meta
        result_meta["status"] = "SUCCESS"
        result_meta["rows"] = len(df_out)
        result_meta["last_z"] = float(df_out['z_score_price'].iloc[-1]) if 'z_score_price' in df_out.columns else 0.0
        result_meta["start_date"] = str(df_out['timestamp'].min())
        result_meta["end_date"] = str(df_out['timestamp'].max())
        
        return result_meta

    except Exception as e:
        result_meta["error"] = str(e)
        return result_meta

def main():
    logger.info("STARTING FEATURE ENGINEERING V4.3 (LOGGING ENHANCED)")
    logger.info(f"Input: {RAW_PATH}")
    logger.info(f"Output: {PROCESSED_PATH}")
    
    files = list(RAW_PATH.glob("*.parquet"))
    if not files:
        logger.error("No raw data found! Run data_loader.py first.")
        return

    # Metadata dictionary to store summary
    features_metadata = {}

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(process_single_file, files))
        
    # Process results and save metadata
    success_count = 0
    for res in results:
        symbol = res["symbol"]
        features_metadata[symbol] = res
        
        if res["status"] == "SUCCESS":
            success_count += 1
            logger.info(f"Processed {symbol}: {res['rows']} rows. Last Z: {res['last_z']:.2f}")
        else:
            logger.error(f"Failed {symbol}: {res['error']}")

    # Save Metadata JSON
    meta_path = PROCESSED_PATH / "features_metadata.json"
    try:
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(features_metadata, f, indent=4, ensure_ascii=False)
        logger.info(f"Metadata saved to {meta_path}")
    except Exception as e:
        logger.error(f"Failed to save metadata: {e}")
        
    logger.info(f"FEATURE ENGINEERING COMPLETED. Success: {success_count}/{len(files)}")

if __name__ == "__main__":
    main()