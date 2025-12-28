import os
from pathlib import Path

# --- PATHS ---
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# --- TRADING PARAMS ---
TIMEFRAME = "1h"
TRADING_FEE = 0.0005  # 0.05% (Binance Taker VIP0)
SLIPPAGE = 0.0005     # 0.05% trượt giá dự kiến

# --- STRATEGY PARAMS ---
ZSCORE_ENTRY = 2.0
ZSCORE_EXIT = 0.0
STOP_LOSS_PCT = 0.15  # Cắt lỗ nếu spread chạy ngược 15% (bảo hiểm cháy tài khoản)

# --- FILTERS ---
# Chỉ trade nếu Funding Rate Z-Score nằm trong khoảng này (tránh thị trường quá nóng)
MAX_FR_ZSCORE = 2.5 
MIN_LIQUIDITY_LOG = 15.0