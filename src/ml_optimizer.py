import json
import numpy as np
import pandas as pd
import logging
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from itertools import product
from numba import jit
from datetime import datetime, timezone

# ---------------- CONFIG & PATHS ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs" # Đưa ra log gốc
CHARTS_DIR = LOGS_DIR / "optimization_charts"

# Tạo thư mục log nếu chưa có
for p in [MODELS_DIR, LOGS_DIR, CHARTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Tham số mặc định
MAX_FR_ZSCORE = 2.0
COST_PER_TRADE = 0.0004 # 0.4% (Fee + Slippage)
MIN_TRADES_PER_YEAR = 10

# OOS Config
CUTOFF_DATE_STR = "2024-06-01"

# Không gian tìm kiếm (Grid Search Space)
PARAM_GRID = {
    'z_entry': np.arange(1.5, 4.2, 0.2),    
    'z_exit': np.arange(-0.5, 0.5, 0.2),    
    'z_sl_margin': [2.0, 3.0, 4.0, 5.0]          
}

# ---------------- LOGGING (JSON FORMAT) ----------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "msg": record.getMessage(),
            "module": "OptimizerV2"
        }
        if record.exc_info:
            log_obj["exc"] = self.formatException(record.exc_info)
        return json.dumps(log_obj, ensure_ascii=False)

logger = logging.getLogger("OptimizerV2")
logger.setLevel(logging.INFO)

# Console
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)

# File
fh = logging.FileHandler(LOGS_DIR / "ml_optimizer.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# ---------------- IMPORT KALMAN FILTER ----------------
try:
    sys.path.append(str(PROJECT_ROOT / "src"))
    from kalman_filter import KalmanFilterReg
except ImportError:
    logger.error("KalmanFilterReg module not found in src/")
    sys.exit(1)

# ---------------------------------------------------------
# 1. NUMBA LOGIC (FAST BACKTEST)
# ---------------------------------------------------------
@jit(nopython=True)
def calculate_position_fast(z_scores, y_fr, x_fr, z_entry, z_exit, z_sl_margin, fr_limit):
    """
    Tính toán vị thế Long/Short/Out cực nhanh bằng Numba.
    """
    n = len(z_scores)
    position = np.zeros(n, dtype=np.int8)
    current_pos = 0
    
    sl_long_thresh = -z_entry - z_sl_margin
    sl_short_thresh = z_entry + z_sl_margin

    for i in range(1, n):
        z = z_scores[i]
        
        # --- 1. STOPLOSS CHECK ---
        if current_pos == 1:
            if z < sl_long_thresh: current_pos = 0 
        elif current_pos == -1:
            if z > sl_short_thresh: current_pos = 0 
        
        # --- 2. ENTRY / EXIT LOGIC ---
        if current_pos == 0:
            # Entry LONG
            if z < -z_entry:
                if (y_fr[i] < fr_limit) and (x_fr[i] > -fr_limit):
                    current_pos = 1
            # Entry SHORT
            elif z > z_entry:
                if (y_fr[i] > -fr_limit) and (x_fr[i] < fr_limit):
                    current_pos = -1
                    
        elif current_pos == 1:
            if z > -z_exit: current_pos = 0 # Exit Long
                
        elif current_pos == -1:
            if z < z_exit: current_pos = 0 # Exit Short
            
        position[i] = current_pos

    return position

# ---------------- PLOTTING FUNCTION ----------------
def save_optimization_chart(df, pair_name, cutoff_date, best_cfg, sharpe_train, sharpe_test):
    """
    Vẽ và lưu biểu đồ kết quả tối ưu chuẩn chuyên nghiệp (Dark Mode + Drawdown).
    Đã sửa lỗi Timezone và định dạng số.
    """
    # 1. Cài đặt giao diện Dark Mode
    plt.style.use('dark_background')
    
    # 2. Tạo khung hình (2 phần: Equity ở trên, Drawdown ở dưới)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), 
                                   gridspec_kw={'height_ratios': [3, 1]}, 
                                   sharex=True)
    
    # 3. Xử lý dữ liệu
    df = df.copy()
    df['cum_pnl'] = df['net_ret'].cumsum()
    
    # Sửa lỗi timezone tại đây
    cutoff_ts = pd.Timestamp(cutoff_date, tz='UTC')
    
    train_data = df[df.index < cutoff_ts]
    test_data = df[df.index >= cutoff_ts]

    # 4. Vẽ Equity Curve (Đường cong lợi nhuận)
    # Vùng In-Sample (Train) - Màu xanh Cyan
    ax1.plot(train_data.index, train_data['cum_pnl'], label='In-Sample (Train)', color='#00e5ff', lw=2)
    
    # Vùng Out-of-Sample (Test) - Màu vàng hổ phách
    if not test_data.empty:
        last_train_val = train_data['cum_pnl'].iloc[-1] if not train_data.empty else 0
        test_cum_adjusted = test_data['net_ret'].cumsum() + last_train_val
        ax1.plot(test_data.index, test_cum_adjusted, label='Out-of-Sample (Test)', color='#ffab00', lw=2.5)
        # Tô màu nền nhẹ cho vùng Test để phân biệt
        ax1.axvspan(test_data.index[0], test_data.index[-1], color='#ffab00', alpha=0.05)

    # Đường kẻ đứng phân cách
    ax1.axvline(x=cutoff_ts, color='#ffffff', linestyle='--', lw=1.5, alpha=0.8, label='OOS Cutoff')
    
    # 5. Vẽ Drawdown (Vùng sụt giảm vốn)
    running_max = df['cum_pnl'].cummax()
    drawdown = (df['cum_pnl'] - running_max)
    max_dd = drawdown.min() * 100 # Chuyển sang % để hiển thị
    
    ax2.fill_between(drawdown.index, 0, drawdown, color='#ff1744', alpha=0.4, label='Drawdown')
    ax2.plot(drawdown.index, drawdown, color='#ff1744', lw=0.5, alpha=0.8)

    # 6. Trang trí biểu đồ
    # Subplot 1 (Equity)
    ax1.set_ylabel("Cumulative Net Returns", fontsize=12, color='white')
    ax1.grid(True, alpha=0.1, ls='--')
    ax1.legend(loc='upper left', frameon=True, facecolor='#121212', edgecolor='white')

    # Subplot 2 (Drawdown)
    ax2.set_ylabel("Drawdown (Absolute)", fontsize=12, color='white')
    ax2.grid(True, alpha=0.1, ls='--')

    # Tiêu đề chuyên nghiệp (Làm tròn các con số)
    title_str = (
        f"STRATEGY PERFORMANCE: {pair_name}\n"
        f"Z-Entry: {best_cfg['z_entry']:.2f} | Z-Exit: {best_cfg['z_exit']:.2f} | SL: {best_cfg['z_sl_margin']:.2f}\n"
        f"Sharpe Train: {sharpe_train:.2f} | Sharpe Test: {sharpe_test:.2f} | Max DD: {max_dd:.2f}%"
    )
    plt.suptitle(title_str, fontsize=15, fontweight='bold', color='white', y=0.98)
    
    # Định dạng trục X (Thời gian)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    plt.xticks(rotation=30)
    
    # 7. Lưu ảnh chất lượng cao
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    safe_name = pair_name.replace("/", "_").replace(":", "_")
    save_path = CHARTS_DIR / f"{safe_name}_professional.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

# ---------------------------------------------------------
# 2. CLASS TỐI ƯU HÓA
# ---------------------------------------------------------
class StrategyOptimizer:
    def __init__(self):
        self.pairs_file = MODELS_DIR / "selected_pairs_v4.json"
        
    def load_pair_data(self, y_sym, x_sym):
        path_y = DATA_PROCESSED / f"{y_sym}_1h_features.parquet"
        path_x = DATA_PROCESSED / f"{x_sym}_1h_features.parquet"
        
        if not path_y.exists() or not path_x.exists(): return None
        
        df_y = pd.read_parquet(path_y).set_index("timestamp")
        df_x = pd.read_parquet(path_x).set_index("timestamp")
        
        # Align Data (Inner Join)
        data = pd.concat([
        df_y['close'].rename('Y_raw'),
        df_x['close'].rename('X_raw'),
        np.log(df_y['close']).rename('Y_log'),
        np.log(df_x['close']).rename('X_log'),
        df_y['fr_zscore'].rename('Y_fr'),
        df_x['fr_zscore'].rename('X_fr')
    ], axis=1, join='inner').dropna()
    
        return data

    def run_optimization(self):
        if not self.pairs_file.exists():
            logger.error(f"File {self.pairs_file} not found.")
            return

        with open(self.pairs_file, 'r') as f:
            pairs = json.load(f)
            
        optimized_results = []
        cutoff_dt = pd.Timestamp(CUTOFF_DATE_STR, tz="UTC")
        
        logger.info(f"OPTIMIZING {len(pairs)} PAIRS with OOS Cutoff: {CUTOFF_DATE_STR}")
        print(f"{'PAIR':<20} | {'ENTRY':<5} | {'EXIT':<5} | {'SL':<4} | {'SHARPE (Train)':<14} | {'SHARPE (Test)':<14} | {'TRADES (Train)'}")
        print("-" * 105)

        for p in pairs:
            pair_name = p.get('pair') or p.get('pair_name')
            y_sym = p.get('y') or p.get('asset_y')
            x_sym = p.get('x') or p.get('asset_x')
            beta_init = p.get('beta') or p.get('hedge_ratio') or 1.0
            
            # 1. Load Data
            data = self.load_pair_data(y_sym, x_sym)
            if data is None or len(data) < 2000: continue

            # 2. Pre-calculate Kalman Filter (Full Data)
            kf = KalmanFilterReg(delta=1e-3, init_beta=beta_init)
            kf_res = kf.process_history(data['Y_log'], data['X_log'])
            
            data['beta'] = kf_res['beta']
            data['spread'] = kf_res['spread']
            data['z_score'] = data['spread'] / kf_res['spread_std'].replace(0, 1e-9)
            
            # Tính Returns thực tế
            ret_y = data['Y_log'].diff().fillna(0).values
            ret_x = data['X_log'].diff().fillna(0).values
            
            # --- [FIX BETA SHIFT] ---
            # Dùng Beta nến trước để hedge cho nến sau -> An toàn 100%
            beta_shifted = data['beta'].shift(1).fillna(1.0).values
            spread_ret_potential = ret_y - (beta_shifted * ret_x)

            # 3. Split Train/Test (OOS Logic)
            train_mask = data.index < cutoff_dt
            test_mask = data.index >= cutoff_dt
            
            # Chuẩn bị numpy arrays cho Train
            z_train = data.loc[train_mask, 'z_score'].values
            fr_y_train = data.loc[train_mask, 'Y_fr'].values
            fr_x_train = data.loc[train_mask, 'X_fr'].values
            spread_ret_train = spread_ret_potential[train_mask]
            
            if len(z_train) < 100:
                logger.warning(f"Skipping {pair_name}: Not enough Train data.")
                continue

            # Tính số năm Train để tính min trades
            train_years = (data.index[train_mask][-1] - data.index[train_mask][0]).days / 365.0
            min_required_trades = int(MIN_TRADES_PER_YEAR * train_years)
            
            # 4. Grid Search (Chỉ chạy trên Train)
            best_sharpe = -999
            best_cfg = None
            best_trades_count = 0

            configs = list(product(PARAM_GRID['z_entry'], PARAM_GRID['z_exit'], PARAM_GRID['z_sl_margin']))
            
            for z_entry, z_exit, z_sl in configs:
                if z_entry <= z_exit: continue 
                if z_entry - z_exit < 0.5: continue 
                
                pos = calculate_position_fast(
                    z_train, fr_y_train, fr_x_train, 
                    z_entry, z_exit, z_sl, MAX_FR_ZSCORE
                )
                
                # Tính PnL
                strategy_ret = pos[:-1] * spread_ret_train[1:]
                trades = np.abs(np.diff(pos))
                num_trades = np.sum(trades) / 2.0 # Số lệnh thực tế
                
                # --- SMART OBJECTIVE FUNCTION ---
                if num_trades < min_required_trades:
                    sharpe = -999.0 
                else:
                    costs = trades * COST_PER_TRADE
                    net_ret = strategy_ret - costs
                    if np.std(net_ret) == 0: sharpe = 0
                    else: sharpe = np.mean(net_ret) / np.std(net_ret) * np.sqrt(24*365)
                
                if sharpe > best_sharpe:
                    best_sharpe = sharpe
                    best_cfg = {'z_entry': z_entry, 'z_exit': z_exit, 'z_sl_margin': z_sl}

            # 5. Validate trên Test Set (OOS)
            test_sharpe = 0.0
            if best_cfg:
                # Chạy lại Backtest trên TOÀN BỘ dữ liệu với Best Param để vẽ hình
                pos_full = calculate_position_fast(
                    data['z_score'].values, 
                    data['Y_fr'].values, 
                    data['X_fr'].values,
                    best_cfg['z_entry'], best_cfg['z_exit'], best_cfg['z_sl_margin'], MAX_FR_ZSCORE
                )
                
                # Tính PnL Full
                trades_full = np.abs(np.diff(pos_full, prepend=0))
                costs_full = trades_full * COST_PER_TRADE
                # spread_ret_potential là toàn bộ dữ liệu
                strategy_ret_full = np.append([0], pos_full[:-1] * spread_ret_potential[1:]) # Align length
                data['net_ret'] = strategy_ret_full - costs_full
                
                # Tính Sharpe Test riêng
                net_ret_test = data.loc[test_mask, 'net_ret']
                if len(net_ret_test) > 0 and np.std(net_ret_test) != 0:
                    test_sharpe = np.mean(net_ret_test) / np.std(net_ret_test) * np.sqrt(24*365)
                
                # In kết quả
                print(f"{pair_name:<20} | {best_cfg['z_entry']:.1f}   | {best_cfg['z_exit']:.1f}   | {best_cfg['z_sl_margin']:.1f}  | {best_sharpe:<14.2f} | {test_sharpe:<14.2f} | {int(best_trades_count)}")
                
                # GỌI HÀM VẼ BIỂU ĐỒ
                save_optimization_chart(data, pair_name, CUTOFF_DATE_STR, best_cfg, best_sharpe, test_sharpe)
                
                # Lưu params kèm kết quả OOS
                p['optimized_params'] = {
                    'z_entry': float(best_cfg['z_entry']),
                    'z_exit': float(best_cfg['z_exit']),
                    'z_sl_margin': float(best_cfg['z_sl_margin']),
                    'sharpe_train': float(best_sharpe),
                    'sharpe_test': float(test_sharpe),
                    'oos_start_date': CUTOFF_DATE_STR
                }
                optimized_results.append(p)

        # Lưu file JSON kết quả
        out_file = MODELS_DIR / "optimized_pairs.json"
        with open(out_file, 'w') as f:
            json.dump(optimized_results, f, indent=4)
            
        logger.info(f"Optimization Complete. Saved to: {out_file}")
        logger.info(f"Charts saved to: {CHARTS_DIR}")
        print("-" * 105)

if __name__ == "__main__":
    opt = StrategyOptimizer()
    opt.run_optimization()