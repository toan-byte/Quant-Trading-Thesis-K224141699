import asyncio
import json
import logging
import sys
import signal
import pandas as pd
import numpy as np
import ccxt.async_support as ccxt
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Optional, List
from dataclasses import dataclass, asdict
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup 
from dotenv import load_dotenv
import os

# --- LOCAL IMPORTS ---
sys.path.append(str(Path(__file__).resolve().parent))
try:
    from kalman_filter import KalmanFilterReg
    from utils_chart import generate_signal_chart 
except ImportError:
    print("Lỗi Import: Kiểm tra lại file kalman_filter.py và utils_chart.py")

# --- CONFIG ---
load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
STATE_FILE = DATA_DIR / "production_state.json"

PAIRS_CONFIG_FILE = MODELS_DIR / "optimized_pairs.json"
KELLY_CONFIG_FILE = MODELS_DIR / "kelly_allocation.json"

# === [CẤU HÌNH LIÊN KẾT DASHBOARD] ===
DASHBOARD_URL = "http://192.168.1.125:8501" 
# =====================================

# === [CẤU HÌNH DEMO] ===
DEMO_MODE = True 
# =======================

INITIAL_CAPITAL = 10000.0
TIMEFRAME = '1h'
WARMUP_CANDLES = 300 
LOOP_INTERVAL = 10 if DEMO_MODE else 60 

# Logger Setup
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log_obj = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "mod": record.name,
            "msg": record.getMessage()
        }
        return json.dumps(log_obj)

logger = logging.getLogger("QuantBot")
logger.setLevel(logging.INFO)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)
fh = logging.FileHandler(LOGS_DIR / "engine.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# --- DATA STRUCTURES (Updated for Quant Logic) ---
@dataclass
class Position:
    pair: str
    side: int
    entry_price_y: float
    entry_price_x: float
    entry_z: float
    entry_beta: float
    size_usdt: float    # Tổng vốn
    size_y: float       # Vốn vào Y
    size_x: float       # Vốn vào X
    timestamp: str

# --- COMPONENT 0: NOTIFICATION MANAGER (NÂNG CẤP) ---
class NotificationManager:
    def __init__(self):
        self.token = os.getenv("TELEGRAM_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.bot = Bot(token=self.token) if self.token else None

    async def send_alert(self, msg, chart_buf=None, show_link=False):
        if not self.bot: return
        
        # Tạo nút bấm (Inline Keyboard)
        reply_markup = None
        if show_link:
            keyboard = [[InlineKeyboardButton("🦅 OPEN DASHBOARD", url=DASHBOARD_URL)]]
            reply_markup = InlineKeyboardMarkup(keyboard)

        try:
            if chart_buf:
                await self.bot.send_photo(
                    chat_id=self.chat_id, 
                    photo=chart_buf, 
                    caption=msg, 
                    parse_mode='HTML',
                    reply_markup=reply_markup
                )
            else:
                await self.bot.send_message(
                    chat_id=self.chat_id, 
                    text=msg, 
                    parse_mode='HTML',
                    reply_markup=reply_markup
                )
        except Exception as e:
            logger.error(f"Telegram Fail: {e}")

# --- COMPONENT 1: DATA PROVIDER ---
class DataProvider:
    def __init__(self):
        self.exchange = ccxt.binance({'enableRateLimit': True, 'timeout': 30000, 'options': {'defaultType': 'future'}})
    
    async def fetch_history(self, symbol: str, limit: int) -> Optional[pd.DataFrame]:
        try:
            ohlcv = await self.exchange.fetch_ohlcv(symbol.replace('_', '/'), TIMEFRAME, limit=limit)
            df = pd.DataFrame(ohlcv, columns=['t', 'o', 'h', 'l', 'c', 'v'])
            df['c'] = df['c'].astype(float)
            return df
        except Exception as e:
            logger.error(f"Data Fetch Error {symbol}: {str(e)}")
            return None

    async def close(self):
        await self.exchange.close()

# --- COMPONENT 2: STRATEGY KERNEL ---
class PairStrategy:
    def __init__(self, pair_config: dict):
        self.pair = pair_config['pair']
        self.y_sym = pair_config['y']
        self.x_sym = pair_config['x']
        self.params = pair_config['optimized_params']
        self.kf = KalmanFilterReg(delta=1e-3)
        self.ready = False
        self.current_beta = 1.0
        self.current_z = 0.0
        self.z_history = [] 

    def update(self, y_prices: np.array, x_prices: np.array):
        try:
            res = self.kf.process_history(np.log(y_prices), np.log(x_prices))
            self.current_beta = res['beta'].iloc[-1]
            spread = res['spread'].iloc[-1]
            std = res['spread_std'].iloc[-1]
            # Replace 0 std to avoid division by zero
            safe_std = std if std > 1e-9 else 1e-9
            self.current_z = spread / safe_std
            
            self.z_history = (res['spread'] / res['spread_std'].replace(0, 1e-9)).tail(100).tolist()
            self.ready = True
            return self.current_z, self.current_beta
        except Exception as e:
            logger.error(f"Strategy Update Error {self.pair}: {str(e)}")
            return 0.0, 1.0

# --- COMPONENT 3: EXECUTION ENGINE ---
class ExecutionEngine:
    def __init__(self, notifier: NotificationManager):
        self.positions: Dict[str, Position] = {}
        self.equity = INITIAL_CAPITAL
        self.allocations = self._load_allocations()
        self.notifier = notifier 
        self._load_state()

    def _load_allocations(self):
        if not KELLY_CONFIG_FILE.exists(): return {}
        with open(KELLY_CONFIG_FILE) as f: return json.load(f)

    def _load_state(self):
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE) as f:
                    data = json.load(f)
                    self.equity = data.get("equity", INITIAL_CAPITAL)
                    pos_data = data.get("positions", {})
                    for k, v in pos_data.items():
                        self.positions[k] = Position(**v)
                logger.info(f"State Restored. Equity: ${self.equity:.2f}")
            except: pass

    def save_state(self):
        data = {
            "equity": self.equity,
            "positions": {k: asdict(v) for k, v in self.positions.items()},
            "updated_at": datetime.now().isoformat()
        }
        with open(STATE_FILE, 'w') as f: json.dump(data, f, indent=4)

    async def process_signal(self, strategy: PairStrategy, py: float, px: float):
        pair = strategy.pair
        z = strategy.current_z
        
        # --- LOGIC DEMO MODE ---
        if DEMO_MODE:
            z_entry = 0.5  
            z_exit = 0.2   
            z_sl = 5.0 
        else:
            z_entry = strategy.params['z_entry']
            z_exit = strategy.params['z_exit']
            z_sl = strategy.params['z_sl_margin']
        # -----------------------

        # 1. Close Position Logic
        if pair in self.positions:
            pos = self.positions[pair]
            reason = None
            
            if pos.side == 1: # Long Spread -> Exit > -Exit
                if z > -z_exit: reason = "TP_MEAN"
                elif z < (-z_entry - z_sl): reason = "STOP_LOSS"
            elif pos.side == -1: # Short Spread -> Exit < Exit
                if z < z_exit: reason = "TP_MEAN"
                elif z > (z_entry + z_sl): reason = "STOP_LOSS"
            
            if reason:
                await self._close_position(pair, py, px, reason, strategy.current_beta)

        # 2. Open Position Logic
        elif pair not in self.positions:
            side = 0
            if z < -z_entry: side = 1   # Long Spread
            elif z > z_entry: side = -1 # Short Spread
            
            if side != 0:
                loop = asyncio.get_running_loop()
                # Vẽ chart trong executor để không chặn luồng
                chart_buf = await loop.run_in_executor(None, generate_signal_chart, 
                                                       pair, strategy.z_history, z_entry, z_exit, z_sl)
                # Truyền params để lấy half_life cho tin nhắn
                await self._open_position(pair, side, py, px, z, strategy.current_beta, chart_buf, strategy.params)

    # --- CHIA VỐN THEO BETA ---
    async def _open_position(self, pair, side, py, px, z, beta, chart_buf, strategy_params):
        weight = self.allocations.get(pair, 0.0)
        if DEMO_MODE:
            weight = 0.1
        MAX_WEIGHT = 0.4
        if weight > MAX_WEIGHT: weight = MAX_WEIGHT
        if weight <= 0: return
        
        # 1. Tính Tổng Vốn cho cặp này
        total_allocation = self.equity * weight
        
        # 2. Chia vốn cho Y và X theo Beta (Dollar Neutral)
        # Tỷ lệ: Size_Y = Total / (1 + |Beta|)
        #        Size_X = Total * |Beta| / (1 + |Beta|)
        abs_beta = abs(beta)
        size_y = total_allocation / (1 + abs_beta)
        size_x = total_allocation * abs_beta / (1 + abs_beta)
        
        hl = strategy_params.get('half_life', 0)
        ts_str = datetime.now().strftime("%H:%M:%S %d/%m")
        
        self.positions[pair] = Position(
            pair=pair, side=side, 
            entry_price_y=py, entry_price_x=px,
            entry_z=z, entry_beta=beta,
            size_usdt=total_allocation,
            size_y=size_y, # Lưu size Y
            size_x=size_x, # Lưu size X
            timestamp=str(datetime.now())
        )
        self.save_state()
        
        logger.info(f"OPEN {pair} | Side {side} | Total ${total_allocation:.0f} (Y:${size_y:.0f}, X:${size_x:.0f})")
        
        # --- [UPGRADE 3] TIN NHẮN ENTRY ĐẸP ---
        side_icon = "🟢 LONG" if side == 1 else "🔴 SHORT"
        demo_tag = " <i>[DEMO]</i>" if DEMO_MODE else ""
        
        msg = f"🚀 <b>ENTRY SIGNAL</b>{demo_tag}\n"
        msg += f"──────────────\n"
        msg += f"💎 <b>{pair}</b>\n"
        msg += f"🎯 <b>{side_icon} SPREAD</b>\n"
        msg += f"📊 Z-Score: <code>{z:.2f} σ</code>\n"
        msg += f"💰 Volume: <b>${total_allocation:,.0f}</b>\n"
        msg += f"⚖️ Split: Y <b>${size_y:.0f}</b> | X <b>${size_x:.0f}</b>\n"
        msg += f"⏳ Est. Hold: <b>~{int(hl)}h</b> (Half-Life)\n"
        msg += f"⏰ Time: {ts_str}"

        # Gửi kèm Link Dashboard
        await self.notifier.send_alert(msg, chart_buf, show_link=True)

    # --- [UPGRADE 2] TÍNH PNL CHUẨN ---
    async def _close_position(self, pair, py, px, reason, current_beta):
        pos = self.positions[pair]
        
        # 1. Tính PnL Chân Y
        # Side=1 (Long Spread) -> Long Y. Side=-1 -> Short Y.
        dir_y = pos.side 
        pnl_y_pct = (py - pos.entry_price_y) / pos.entry_price_y * dir_y
        pnl_y_usd = pnl_y_pct * pos.size_y
        
        # 2. Tính PnL Chân X (Hedge)
        # Side=1 -> Short X. Side=-1 -> Long X. (Ngược chiều Y)
        dir_x = -pos.side 
        pnl_x_pct = (px - pos.entry_price_x) / pos.entry_price_x * dir_x
        pnl_x_usd = pnl_x_pct * pos.size_x
        
        # 3. Tổng PnL Gross
        gross_pnl = pnl_y_usd + pnl_x_usd
        
        # 4. Trừ phí (0.04% x 2 chiều x Tổng Volume)
        # Tổng Volume = (SizeY + SizeX) * 2 (Mở + Đóng)
        total_vol_traded = (pos.size_y + pos.size_x) * 2
        fees = total_vol_traded * 0.0004 
        
        net_pnl_usd = gross_pnl - fees
        net_roi = net_pnl_usd / pos.size_usdt
        
        self.equity += net_pnl_usd
        
        # Thời gian giữ lệnh
        entry_time = pd.to_datetime(pos.timestamp)
        duration = datetime.now() - entry_time
        duration_str = str(duration).split('.')[0]
        
        del self.positions[pair]
        self.save_state()
        
        logger.info(f"CLOSE {pair} | PnL ${net_pnl_usd:.2f}")
        
        # --- [UPGRADE 3] TIN NHẮN CLOSE ĐẸP ---
        if net_pnl_usd > 0:
            header = "✅ <b>TAKE PROFIT</b>"
            pnl_str = f"+${net_pnl_usd:.2f}"
            roi_str = f"+{net_roi*100:.2f}%"
        else:
            header = "🔻 <b>STOP LOSS</b>"
            pnl_str = f"-${abs(net_pnl_usd):.2f}"
            roi_str = f"{net_roi*100:.2f}%"
            
        demo_tag = " <i>[DEMO]</i>" if DEMO_MODE else ""

        msg = f"{header}{demo_tag}\n"
        msg += f"──────────────\n"
        msg += f"💎 Pair: <b>{pair}</b>\n"
        msg += f"💡 Reason: {reason}\n"
        msg += f"💵 PnL: <b>{pnl_str}</b> ({roi_str})\n"
        msg += f"⏱ Duration: {duration_str}\n"
        msg += f"💰 Equity: <b>${self.equity:,.2f}</b>"

        # Gửi kèm Link Dashboard
        await self.notifier.send_alert(msg, show_link=True)

# --- MAIN CONTROLLER ---
class QuantBot:
    def __init__(self):
        self.data_provider = DataProvider()
        self.notifier = NotificationManager()
        self.execution = ExecutionEngine(self.notifier)
        self.strategies = []
        self.is_running = True
        
        with open(PAIRS_CONFIG_FILE) as f:
            pairs = json.load(f)
            if DEMO_MODE:
                valid = pairs 
            else:
                valid = [p for p in pairs if p['pair'] in self.execution.allocations]

            for p in valid: self.strategies.append(PairStrategy(p))
            
        logger.info(f"Bot Init. Pairs: {len(self.strategies)} | DEMO_MODE={DEMO_MODE}")

    async def run(self):
        logger.info("Engine Started.")
        while self.is_running:
            try:
                for strat in self.strategies:
                    await self.process_pair(strat)
                    await asyncio.sleep(0.5 if DEMO_MODE else 1) 
                
                logger.info(f"Heartbeat. Equity: ${self.execution.equity:.2f} | Positions: {len(self.execution.positions)}")
                await asyncio.sleep(LOOP_INTERVAL)
            except Exception as e:
                logger.error(f"Loop Error: {e}")
                await asyncio.sleep(10)

    async def process_pair(self, strat):
        y_df = await self.data_provider.fetch_history(strat.y_sym, WARMUP_CANDLES)
        x_df = await self.data_provider.fetch_history(strat.x_sym, WARMUP_CANDLES)
        if y_df is None or x_df is None: return
        
        strat.update(y_df['c'].values, x_df['c'].values)
        if strat.ready:
            await self.execution.process_signal(strat, y_df['c'].iloc[-1], x_df['c'].iloc[-1])

    async def shutdown(self):
        self.is_running = False
        await self.data_provider.close()
        logger.info("Shutdown.")

if __name__ == "__main__":
    bot = QuantBot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        asyncio.run(bot.shutdown())