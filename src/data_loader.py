import os
import time
import json
import random
import shutil
import logging
import pandas as pd
import numpy as np
import ccxt
import cloudscraper
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw"
CHECKPOINT_PATH = PROJECT_ROOT / "data" / "checkpoints"
# Đưa log ra thư mục gốc như bạn yêu cầu
LOG_PATH = PROJECT_ROOT / "logs" 

for p in [DATA_PATH, CHECKPOINT_PATH, LOG_PATH]:
    p.mkdir(parents=True, exist_ok=True)

SYMBOLS = [
    # --- TOP TIER (The Giants) ---
    "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "TRX/USDT", "LINK/USDT", "AVAX/USDT", "DOT/USDT", "LTC/USDT",
    "BCH/USDT", "UNI/USDT", "MATIC/USDT", "NEAR/USDT", "APT/USDT", "ICP/USDT",
    
    # --- LAYER 2 & SCALING ---
    "OP/USDT", "ARB/USDT", "STRK/USDT", "IMX/USDT", "LDO/USDT", "STX/USDT",
    "MANTLE/USDT", "ZK/USDT", "MANTA/USDT", "METIS/USDT",
    
    # --- MEME COIN (Volatility Sources) ---
    "SHIB/USDT", "PEPE/USDT", "1000BONK/USDT", "1000FLOKI/USDT", "WIF/USDT",
    "MEME/USDT", "PEOPLE/USDT", "BOME/USDT", "1000SATS/USDT", "NOT/USDT",
    
    # --- AI & DATA ---
    "RNDR/USDT", "FET/USDT", "WLD/USDT", "GRT/USDT", "FIL/USDT", "AR/USDT",
    "ARKM/USDT", "OCEAN/USDT", "AGIX/USDT", "TAO/USDT",
    
    # --- DEFI & INFRA ---
    "AAVE/USDT", "MKR/USDT", "SNX/USDT", "CRV/USDT", "COMP/USDT", "DYDX/USDT",
    "INJ/USDT", "RUNE/USDT", "ENA/USDT", "JUP/USDT", "PYTH/USDT", "PENDLE/USDT",
    
    # --- GAMEFI & METAVERSE ---
    "GALA/USDT", "SAND/USDT", "MANA/USDT", "AXS/USDT", "APE/USDT", "CHZ/USDT",
    "RENDER/USDT", "BEAMX/USDT",
    
    # --- NEW LAYER 1 & HIGH PERFORMANCE ---
    "SUI/USDT", "SEI/USDT", "TIA/USDT", "TON/USDT", "KAS/USDT", "FANTOM/USDT",
    "ALGO/USDT", "EGLD/USDT", "HBAR/USDT", "MINA/USDT", "EOS/USDT", "XTZ/USDT",
    "ETC/USDT", "THETA/USDT", "NEO/USDT"
]

TIMEFRAME = "1h"
START_DATE_STR = "2021-01-01T00:00:00Z"
START_TS = int(pd.Timestamp(START_DATE_STR).timestamp() * 1000)
MAX_WORKERS = 3 

# --- METADATA STORAGE ---
METADATA_STORE = {}

# ---------------- LOGGING (JSON) ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "data_loader"
        }
        if record.exc_info:
            log_obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, ensure_ascii=False)

logger = logging.getLogger("LoaderV18")
logger.setLevel(logging.INFO)

# Console Handler
sh = logging.StreamHandler()
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

# File Handler
fh = logging.FileHandler(LOG_PATH / "data_loader.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# ---------------- UTILS ----------------
def get_exchange_session():
    exchange = ccxt.binance({
        "options": {"defaultType": "future", "adjustForTimeDifference": True},
        "enableRateLimit": True,
        "timeout": 60000,
    })
    exchange.session = cloudscraper.create_scraper()
    exchange.headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'}
    return exchange

def jitter(sec): 
    return sec * (0.9 + 0.2 * random.random())

def retry_request(func, *args, **kwargs):
    max_retries = 5
    for i in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if "400" in str(e): return "400_BAD_REQUEST"
            wait = (1.0 * (2 ** i)) + jitter(0.5)
            if "403" in str(e):
                logger.warning(f"403 Forbidden. Sleep 15s...")
                time.sleep(15)
            elif "429" in str(e): 
                logger.warning(f"Rate Limit. Sleep 45s...")
                time.sleep(45)
            else: 
                time.sleep(wait)
    return None

def save_checkpoint(symbol, last_ts):
    path = CHECKPOINT_PATH / f"{symbol.replace('/','_')}.json"
    with open(path, 'w') as f: json.dump({"last_ts": last_ts}, f)

def load_checkpoint(symbol):
    path = CHECKPOINT_PATH / f"{symbol.replace('/','_')}.json"
    if path.exists():
        try:
            with open(path, 'r') as f: return json.load(f).get("last_ts")
        except: return None
    return None

# ---------------- QUANT LOGIC: ALIGNMENT ----------------
def align_and_clean_ohlcv(df):

    if df.empty: return df
    
    # 1. Master Index Alignment
    df = df.set_index("timestamp").sort_index()
    df = df[~df.index.duplicated(keep='first')]
    
    # Lấy Start/End thực tế của Coin đó
    start_time = df.index.min()
    end_time = df.index.max()
    
    # Tạo khung giờ chuẩn 1H
    master_idx = pd.date_range(start=start_time, end=end_time, freq=TIMEFRAME.replace('h', 'h'), tz="UTC")
    
    # Reindex 
    df = df.reindex(master_idx)
    df.index.name = "timestamp"
    df = df.reset_index()
    
    # 2. Strict Imputation
    # Chỉ FFill Close vì nó là giá trị liên tục đáng tin cậy nhất
    df['close'] = df['close'].ffill()
    
    # Volume thiếu thì cho bằng 0
    df['volume'] = df['volume'].fillna(0)
    
    # Nếu mất cả O/H/L -> Drop. Chúng ta chấp nhận mất 1 nến còn hơn là có nến sai.
    df = df.dropna(subset=['open', 'high', 'low', 'close'])
    
    return df

# ---------------- FETCHERS ----------------
def fetch_ohlcv(exchange, symbol):
    # Logic Checkpoint: Nếu có thì tải tiếp, nếu không thì tải từ 2021
    since = load_checkpoint(symbol) or START_TS
    
    # Logging rõ ràng để debug
    readable_since = pd.to_datetime(since, unit='ms', utc=True)
    logger.info(f"OHLCV {symbol}: Start fetching from {readable_since}")
    
    all_data = []
    now = int(time.time() * 1000)
    
    while True:
        data = retry_request(exchange.fetch_ohlcv, symbol, TIMEFRAME, since, 1500)
        if not data: break
        
        new_data = [d for d in data if d[0] >= since]
        if not new_data: break
        
        all_data.extend(new_data)
        last_ts = int(new_data[-1][0])
        
        # Save checkpoint mỗi 4500 nến
        if len(all_data) % 4500 == 0: save_checkpoint(symbol, last_ts)
        
        # Nếu đã tải đến sát hiện tại (cách 1h) thì dừng
        if last_ts >= now - 3600000: break
        
        since = last_ts + 1
        time.sleep(jitter(0.1)) # Nghỉ xíu tránh DDOS

    if not all_data: return None
    
    df = pd.DataFrame(all_data, columns=["timestamp", "open", "high", "low", "close", "volume"])
    # Convert sang datetime chuẩn UTC
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    
    return align_and_clean_ohlcv(df)

def fetch_paginated_metric(exchange, base_url, symbol, col_map, start_ts, has_period=True):
    short_name = base_url.split("/")[-1]
    logger.info(f"{short_name} {symbol}...")
    all_items = []
    since = start_ts # Dùng start_ts được truyền vào
    now = int(time.time() * 1000)
    found_first = False
    
    while since < now:
        params = {"symbol": symbol.replace("/", ""), "startTime": since, "limit": 500}
        if has_period: params["period"] = TIMEFRAME
        
        res = retry_request(lambda: exchange.session.get(base_url, params=params, timeout=30))
        
        if res == "400_BAD_REQUEST" or res is None or res.status_code != 200:
            jump = 30 * 86400000 if not found_first else 7 * 86400000
            since += jump
            continue
            
        data = res.json()
        if not data:
            since += 30 * 86400000 if not found_first else 7 * 86400000
            continue
            
        found_first = True
        all_items.extend(data)
        
        last = data[-1]
        last_ts = last.get("timestamp") or last.get("fundingTime") or last.get("time")
        if last_ts:
            last_ts = int(last_ts)
            if last_ts >= now - 3600000: break
            since = last_ts + 1
        else:
            since += 500 * 3600000
            
        time.sleep(jitter(0.02))

    if not all_items: return None
    df = pd.DataFrame(all_items)
    if "fundingTime" in df.columns: df = df.rename(columns={"fundingTime": "timestamp"})
    
    rename_dict = {}
    for target, sources in col_map.items():
        for s in sources:
            if s in df.columns: rename_dict[s] = target
    df = df.rename(columns=rename_dict)
    
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    cols = ["timestamp"] + list(rename_dict.values())
    return df[cols].drop_duplicates("timestamp").sort_values("timestamp")


# ---------------- FEATURES ----------------
def compute_smart_features(df):
    # Tính các chỉ số kỹ thuật cơ bản ngay lúc load
    df["raw_spread"] = (df["high"] - df["low"]).replace(0, 1e-8)
    df["spread_proxy"] = df["raw_spread"].rolling(window=3).median().shift(1)
    
    liq = np.log1p(df["volume"] / df["spread_proxy"])
    liq = liq.replace([np.inf, -np.inf], np.nan).ffill()
    upper = liq.quantile(0.999) 
    df["liquidity_score"] = liq.clip(lower=0, upper=upper)
    
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    df["log_ret"] = df["log_ret"].replace([np.inf, -np.inf], 0).fillna(0)
    
    df["momentum_4h"] = df["log_ret"].rolling(window=4).sum().shift(1)
    df["volatility_24h"] = df["log_ret"].rolling(window=24).std().shift(1)
    
    df = df.drop(columns=["raw_spread", "log_ret"])
    # Chỉ drop những hàng chưa đủ dữ liệu tính toán (24h đầu)
    df = df.dropna(subset=["spread_proxy", "volatility_24h"])
    return df

# ---------------- MAIN PROCESS ----------------
def process_symbol(symbol):
    logger.info(f"START {symbol}")
    exchange = get_exchange_session()
    
    try:
        # 1. OHLCV
        df = fetch_ohlcv(exchange, symbol)
        if df is None: 
            METADATA_STORE[symbol] = {"status": "FAILED", "reason": "No OHLCV Data"}
            return
        # Xác định điểm bắt đầu thực tế của Coin (để không tải dư phần rỗng)
        start_metric_ts = int(df["timestamp"].min().value // 10**6)

        # 2. Metrics
        fund = fetch_paginated_metric(exchange, "https://fapi.binance.com/fapi/v1/fundingRate", symbol, 
                                      {"fundingRate":["fundingRate", "lastFundingRate"]}, start_metric_ts, False)
        
        oi = fetch_paginated_metric(exchange, "https://fapi.binance.com/futures/data/openInterestHist", symbol, 
                                    {"open_interest":["sumOpenInterestValue", "openInterestValue"]}, start_metric_ts, True)
        
        ls = fetch_paginated_metric(exchange, "https://fapi.binance.com/futures/data/globalLongShortAccountRatio", symbol, 
                                    {"ls_ratio":["longShortRatio", "globalLongShortRatio"]}, start_metric_ts, True)
        
        taker = fetch_paginated_metric(exchange, "https://fapi.binance.com/futures/data/takerBuySellVol", symbol, 
                                       {"taker_buy":["buyVol", "buyVolume"], "taker_sell":["sellVol", "sellVolume"]}, start_metric_ts, True)
        
        # 3. Merge Strategy (Quant Standard: Backward)
        df = df.sort_values("timestamp")
        
        # Funding: Merge Backward (Lấy giá trị quá khứ gần nhất)
        if fund is not None:
            fund = fund.sort_values("timestamp")
            df = pd.merge_asof(df, fund, on="timestamp", direction="backward", tolerance=pd.Timedelta("3h"))
            
        # Merge các metrics khác
        for m_df in [oi, ls, taker]:
            if m_df is not None and not m_df.empty:
                m_df = m_df.sort_values("timestamp")
                df = pd.merge_asof(df, m_df, on="timestamp", direction="backward", tolerance=pd.Timedelta("2h"))
            
        # 4. Imputation (Lấp đầy dữ liệu thiếu)
        # Funding: FFill
        if "fundingRate" in df.columns: 
            df["fundingRate"] = df["fundingRate"].ffill().fillna(0)
        else: df["fundingRate"] = 0.0
            
        # OI & LSR: Interpolate
        for c in ["open_interest", "ls_ratio"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
                # Nếu toàn bộ cột là NaN (do coin mới quá), giữ nguyên NaN hoặc fill 0 tùy ý
                if df[c].notna().sum() > 10:
                    df[c] = df[c].interpolate(limit=12).ffill().bfill()
                else:
                    df[c] = 0.0 # Không có dữ liệu thì đành chịu
        
        # Taker: Fill 0
        for c in ["taker_buy", "taker_sell"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
            
        # 5. Feature Engineering
        df = compute_smart_features(df)
        df["symbol"] = symbol
        
        # 6. Optimize & Save
        for c in df.select_dtypes(include=['float64']).columns:
            df[c] = df[c].astype('float32')
            
        safe_sym = symbol.replace("/", "_")
        path = DATA_PATH / f"{safe_sym}_{TIMEFRAME}.parquet"
        df.to_parquet(path, index=False)
        
        # Cập nhật Metadata
        METADATA_STORE[symbol] = {
            "status": "SUCCESS",
            "rows": len(df),
            "start_date": str(df['timestamp'].min()),
            "end_date": str(df['timestamp'].max()),
            "file_path": str(path),
            "columns": list(df.columns)
        }
        
        logger.info(f"DONE {symbol}: {len(df)} rows -> {path}")
        
    except Exception as e:
        logger.error(f"FAIL {symbol}: {e}")
        METADATA_STORE[symbol] = {"status": "ERROR", "error": str(e)}

def main():
    print("ĐANG RESET DỮ LIỆU ĐỂ TẢI FULL HISTORY...")
    if Path(CHECKPOINT_PATH).exists():
        shutil.rmtree(CHECKPOINT_PATH) # Xóa checkpoint cũ
        Path(CHECKPOINT_PATH).mkdir(parents=True, exist_ok=True)

    logger.info("Starting Data Loader V18 (Fund Grade - Metadata & JSON Logs)...")
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        ex.map(process_symbol, SYMBOLS)

    # Save Metadata summary
    meta_path = DATA_PATH / "dataset_metadata.json"
    try:
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(METADATA_STORE, f, indent=4, ensure_ascii=False)
        logger.info(f"Saved Metadata to {meta_path}")
    except Exception as e:
        logger.error(f"Failed to save metadata: {e}")

    logger.info("Data Loader Finished.")

if __name__ == "__main__":
    main()