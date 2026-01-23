import asyncio
import json
import logging
import sys
import time
import pandas as pd
import numpy as np
import ccxt.async_support as ccxt
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, Tuple, Optional
from dataclasses import dataclass, asdict
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup 
from dotenv import load_dotenv
from sklearn.linear_model import LinearRegression # [NEW] Cho Half-Life chuẩn
import os

# --- LOCAL IMPORTS ---
sys.path.append(str(Path(__file__).resolve().parent))
try:
    from kalman_filter import KalmanFilterReg
    from utils_chart import generate_signal_chart 
except ImportError:
    print("CRITICAL ERROR: Missing kalman_filter.py or utils_chart.py")
    sys.exit(1)

# --- CONFIG ---
load_dotenv()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
STATE_FILE = DATA_DIR / "production_state.json"

PAIRS_CONFIG_FILE = MODELS_DIR / "optimized_pairs.json"
KELLY_CONFIG_FILE = MODELS_DIR / "kelly_allocation.json"
DASHBOARD_URL = "http://192.168.1.125:8501" 

DEMO_MODE = False          
INITIAL_CAPITAL = 10000.0
MAX_DAILY_LOSS_PCT = 0.03   # Dừng nếu lỗ ngày > 3%
MAX_TOTAL_DRAWDOWN = 0.15   # Thanh lý nếu lỗ tổng > 15%
MAX_TOTAL_EXPOSURE = 0.50   # Max vốn sử dụng 50%

# HFT & EXECUTION SETTINGS
USE_LIMIT_ORDERS = False     # True = Maker (Y) + Taker (X)
SLIPPAGE_TOLERANCE = 0.002  # 0.2%
ORDER_BOOK_DEPTH = 5        
MAX_HALF_LIFE_HOURS = 24.0  # Kill switch nếu spread gãy
# ==============================================================================

TIMEFRAME = '1h'
WARMUP_CANDLES = 500
LOOP_INTERVAL = 10 if DEMO_MODE else 30

# --- LOGGER ---
class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "lvl": record.levelname,
            "mod": record.name,
            "msg": record.getMessage()
        })

logger = logging.getLogger("Bot_runner")
logger.setLevel(logging.INFO)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(JsonFormatter())
logger.addHandler(sh)
fh = logging.FileHandler(LOGS_DIR / "Bot_runner.json.log", encoding='utf-8')
fh.setFormatter(JsonFormatter())
logger.addHandler(fh)

# --- DATA CLASSES ---
@dataclass
class Position:
    pair: str
    side: int
    entry_price_y: float
    entry_price_x: float
    entry_z: float
    entry_beta: float
    size_usdt: float
    size_y: float
    size_x: float
    entry_carry: float
    timestamp: str      
    entry_ts: float

# --- COMPONENT 1: NOTIFICATION ---
class NotificationManager:
    def __init__(self):
        self.token = os.getenv("TELEGRAM_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.bot = Bot(token=self.token) if self.token else None

    async def send_alert(self, msg, chart_buf=None, show_link=False, urgent=False):
        if not self.bot: return
        reply_markup = InlineKeyboardMarkup([[InlineKeyboardButton("🦅 OPEN DASHBOARD", url=DASHBOARD_URL)]]) if show_link else None
        if urgent: msg = "🚨 <b>URGENT ALERT</b> 🚨\n" + msg
        try:
            if chart_buf:
                await self.bot.send_photo(chat_id=self.chat_id, photo=chart_buf, caption=msg, parse_mode='HTML', reply_markup=reply_markup)
            else:
                await self.bot.send_message(chat_id=self.chat_id, text=msg, parse_mode='HTML', reply_markup=reply_markup)
        except Exception as e:
            logger.error(f"Telegram Error: {e}")

# --- COMPONENT 2: DATA PROVIDER (HFT READY) ---
class DataProvider:
    def __init__(self):
        self.exchange = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'future'}})
    
    async def fetch_data_package(self, symbol: str, limit: int):
        try:
            symbol_slash = symbol.replace('_', '/')
            # Parallel Fetching: Nến + Funding + Sổ lệnh
            task_ohlcv = self.exchange.fetch_ohlcv(symbol_slash, TIMEFRAME, limit=limit)
            task_funding = self.exchange.fetch_funding_rate(symbol_slash)
            task_book = self.exchange.fetch_order_book(symbol_slash, limit=ORDER_BOOK_DEPTH)
            
            ohlcv, funding, book = await asyncio.gather(task_ohlcv, task_funding, task_book)
            
            df = pd.DataFrame(ohlcv, columns=['t', 'o', 'h', 'l', 'c', 'v'])
            df['c'] = df['c'].astype(float)
            fr = float(funding['fundingRate']) if funding else 0.0
            
            return df, fr, book
        except Exception as e:
            logger.error(f"Fetch Error {symbol}: {e}")
            return None, 0.0, None

    async def close(self):
        await self.exchange.close()

# --- COMPONENT 3: STRATEGY KERNEL ---
class PairStrategy:
    def __init__(self, pair_config: dict):
        self.pair = pair_config['pair']
        self.y_sym = pair_config['y']
        self.x_sym = pair_config['x']
        self.params = pair_config['optimized_params']
        
        self.kf = KalmanFilterReg(delta=1e-6) 
        
        self.z_history = []
        self.spread_history = [] 
        self.carry_history = [] 
        
        self.current_z = 0.0
        self.current_beta = 1.0
        self.current_vol_z = 0.0
        self.current_carry = 0.0 
        self.current_hl_hours = 0.0 
        
        self.ready = False
        self.is_broken = False

    def calculate_rsi(self, period=14):
        if len(self.spread_history) < period + 1: return 50.0
        series = pd.Series(self.spread_history)
        delta = series.diff()
        # RSI Wilder's Smoothing (chuẩn hóa hơn)
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        return (100 - (100 / (1 + rs))).iloc[-1]

    def update(self, y_prices, x_prices, y_fr, x_fr):
        # 1. Kalman Process
        res = self.kf.process_history(np.log(y_prices), np.log(x_prices))
        self.current_beta = res['beta'].iloc[-1]
        spread = res['spread'].iloc[-1]
        std = res['spread_std'].iloc[-1]
        
        # Tính toán Z-score thô
        raw_z = spread / (std if std > 1e-9 else 1e-9)
        
        # Clip ở mức 4.0 để tránh các giá trị nhiễu quá cực đoan làm hỏng biểu đồ
        self.current_z = np.clip(raw_z, -4.0, 4.0)
        
        # History Logic
        if len(self.spread_history) == 0:
            warmup_len = min(len(res), 150)
            recents = res.tail(warmup_len)
            self.spread_history = recents['spread'].tolist()
            
            # Tính toán lại Z history dựa trên Raw Z, không dùng clip hẹp
            z_hist_values = recents['spread'] / np.maximum(recents['spread_std'], 1e-9)
            self.z_history = np.clip(z_hist_values, -4.0, 4.0).tolist()
        else:
            self.z_history.append(self.current_z)
            self.spread_history.append(spread)
        
        if len(self.z_history) > 300: self.z_history.pop(0)
        if len(self.spread_history) > 300: self.spread_history.pop(0)

        # 2. Volatility Logic 
        if len(self.z_history) > 24:
            z_series = pd.Series(self.z_history)
            spread_diff = z_series.diff()
            curr_vol = spread_diff.rolling(24).std().iloc[-1]
            long_vol = spread_diff.std() + 1e-9
            self.current_vol_z = curr_vol / long_vol
        else:
            self.current_vol_z = 1.0

        # 3. Half-Life Logic 
        if len(self.spread_history) > 100:
            spread_series = np.array(self.spread_history)
            dy = spread_series[1:] - spread_series[:-1]
            X = spread_series[:-1].reshape(-1, 1)
            try:
                reg = LinearRegression(fit_intercept=True).fit(X, dy)
                lambda_param = -reg.coef_[0]
                if lambda_param > 0:
                    hl_bars = np.log(2) / lambda_param
                    self.current_hl_hours = hl_bars * 1.0 
                else:
                    self.current_hl_hours = 100.0
            except:
                self.current_hl_hours = 100.0
            
            # MAX_HALF_LIFE_HOURS 
            self.is_broken = (self.current_hl_hours > 24.0) 

        # 4. Funding Carry 
        raw_carry = x_fr - y_fr
        clipped_carry = np.clip(raw_carry, -0.005, 0.005)
        
        self.carry_history.append(clipped_carry)
        if len(self.carry_history) > 100: self.carry_history.pop(0)
        
        self.current_carry = (
            pd.Series(self.carry_history)
            .ewm(span=24, adjust=False)
            .mean()
            .iloc[-1]
        ) if len(self.carry_history) > 5 else clipped_carry

        self.current_rsi = self.calculate_rsi(14)
        self.ready = True
# --- COMPONENT 4: RISK MANAGER ---
class RiskManager:
    def __init__(self, initial_balance):
        self.initial_balance = initial_balance
        self.daily_start_balance = initial_balance
        self.last_day = datetime.now().day
        self.is_halted = False

    def check_health(self, current_equity, used_margin):
        today = datetime.now().day
        if today != self.last_day:
            self.daily_start_balance = current_equity
            self.last_day = today
            logger.info(f"New Day. Daily Limit Reset. Eq: {current_equity}")

        daily_pnl_pct = (current_equity - self.daily_start_balance) / self.daily_start_balance
        if daily_pnl_pct < -MAX_DAILY_LOSS_PCT:
            return False, f"DAILY LOSS HIT ({daily_pnl_pct*100:.2f}%)"

        total_dd_pct = (current_equity - self.initial_balance) / self.initial_balance
        if total_dd_pct < -MAX_TOTAL_DRAWDOWN:
            return False, f"MAX DD HIT ({total_dd_pct*100:.2f}%)"

        return True, "OK"

# --- COMPONENT 5: EXECUTION ENGINE (V5.1 - FIXED LOGIC) ---
class ExecutionEngine:
    def __init__(self, notifier: NotificationManager):
        self.positions: Dict[str, Position] = {}
        self.equity = INITIAL_CAPITAL
        self.allocations = self._load_json(KELLY_CONFIG_FILE)
        self.notifier = notifier 
        self.risk_manager = RiskManager(INITIAL_CAPITAL)
        self.daily_stats = {'day': datetime.now(timezone.utc).day, 'pnl': 0.0, 'wins': 0, 'total': 0}
        self.last_close_ts: Dict[str, float] = {} 
        self._load_state()

    def _load_json(self, path):
        if not path.exists(): return {}
        with open(path) as f: return json.load(f)

    def _load_state(self):
        if STATE_FILE.exists():
            try:
                with open(STATE_FILE) as f:
                    data = json.load(f)
                    self.equity = data.get("equity", INITIAL_CAPITAL)
                    self.risk_manager.initial_balance = data.get("initial_capital", INITIAL_CAPITAL)
                    for k, v in data.get("positions", {}).items():
                        self.positions[k] = Position(**v)
                    saved = data.get("daily_stats", {})
                    if saved.get('day') == datetime.now(timezone.utc).day:
                        self.daily_stats = saved
                logger.info(f"State Loaded. Equity: ${self.equity:.2f}")
            except Exception as e: logger.error(f"State Load Error: {e}")

    def save_state(self):
        with open(STATE_FILE, 'w') as f:
            json.dump({
                "initial_capital": self.risk_manager.initial_balance,
                "equity": self.equity,
                "positions": {k: asdict(v) for k, v in self.positions.items()},
                "daily_stats": self.daily_stats,
                "updated_at": datetime.now().isoformat()
            }, f, indent=4)

    def _update_daily_stats(self, pnl):
        today = datetime.now(timezone.utc).day
        if self.daily_stats['day'] != today:
            self.daily_stats = {'day': today, 'pnl': 0.0, 'wins': 0, 'total': 0}
        
        self.daily_stats['pnl'] += pnl
        self.daily_stats['total'] += 1
        if pnl > 0: self.daily_stats['wins'] += 1
        
        win_rate = (self.daily_stats['wins']/self.daily_stats['total'])*100 if self.daily_stats['total'] > 0 else 0
        roi = (self.daily_stats['pnl']/self.risk_manager.daily_start_balance)*100
        
        return (f"\n➖➖➖➖➖➖➖➖➖➖\n"
                f"<b>📊 DAILY ({today})</b>\n"
                f"💵 PnL: <b>${self.daily_stats['pnl']:+.2f}</b> ({roi:+.2f}%)\n"
                f"🎯 WinRate: {win_rate:.0f}% ({self.daily_stats['wins']}/{self.daily_stats['total']})")

    def calculate_unrealized_pnl(self, pair, current_y_price, current_x_price):
        if pair not in self.positions: return 0.0
        pos = self.positions[pair]
        pnl_y = (current_y_price - pos.entry_price_y) / pos.entry_price_y * pos.side * pos.size_y
        pnl_x = (current_x_price - pos.entry_price_x) / pos.entry_price_x * (-pos.side) * pos.size_x
        return pnl_y + pnl_x

    async def check_open_capability(self, unrealized_pnl=0.0):
        real_time_equity = self.equity + unrealized_pnl
        current_exposure = sum(
            p.size_y + abs(p.entry_beta) * p.size_x
            for p in self.positions.values()
        )
        
        is_health_ok, msg = self.risk_manager.check_health(real_time_equity, current_exposure)
        if not is_health_ok:
            if not self.risk_manager.is_halted:
                self.risk_manager.is_halted = True
                await self.notifier.send_alert(f"🛑 <b>KILL SWITCH ACTIVATED</b>\nReason: {msg}\nReal Equity: ${real_time_equity:.2f}", urgent=True)
                self.save_state()
            return False 

        if self.risk_manager.is_halted: return False
        exposure_ratio = current_exposure / (real_time_equity + 1e-9)
        if exposure_ratio > MAX_TOTAL_EXPOSURE: return False 

        return True 

    def check_liquidity_and_price(self, side: str, amount_usd: float, book: dict):
        if not book or not book['asks'] or not book['bids']: return False, 0.0, "Empty Book"
        orders = book['asks'] if side == 'buy' else book['bids']
        filled, total_cost, remaining = 0.0, 0.0, amount_usd
        
        for price, vol in orders:
            val = price * vol
            take = min(remaining, val)
            total_cost += take
            filled += take / price
            remaining -= take
            if remaining <= 0: break
            
        if remaining > 1.0: return False, 0.0, "Low Liquidity"
        avg_price = total_cost / filled
        best_price = orders[0][0]
        if abs(avg_price - best_price)/best_price > SLIPPAGE_TOLERANCE:
            return False, avg_price, "High Slippage"
        return True, avg_price, "OK"

    async def process_signal(self, strat: PairStrategy, book_y, book_x):
        mid_y = (book_y['bids'][0][0] + book_y['asks'][0][0]) / 2
        mid_x = (book_x['bids'][0][0] + book_x['asks'][0][0]) / 2
        unrealized = self.calculate_unrealized_pnl(strat.pair, mid_y, mid_x)

        can_open = await self.check_open_capability(unrealized_pnl=unrealized)

        # Cointegration Check 
        if strat.is_broken:
            if strat.pair in self.positions:
                await self._close_position(strat.pair, mid_y, mid_x, "☠️ BROKEN_COINT", "⚠️ [HEDGE]")
            return

        pair = strat.pair
        z = strat.current_z
        vol_z = strat.current_vol_z
        carry = strat.current_carry
        rsi = strat.current_rsi

        # --- ĐỌC THÔNG SỐ TỐI ƯU TỪ JSON ---
        params = strat.params
        Z_SOFT_ENTRY = float(params.get('z_entry', 0.60)) 
        Z_SOFT_EXIT  = float(params.get('z_exit', 0.10))
        Z_STOP_LOSS  = float(params.get('z_sl_margin', 2.0))
        
        # Signal Strength baseline (thường gấp đôi entry threshold)
        Z_HARD_CAP   = Z_SOFT_ENTRY * 2.0 

        MAX_HOLD_HOURS = 48
        CARRY_TOLERANCE = 1e-5 
        COOLDOWN_SECONDS = 6 * 3600

        if DEMO_MODE:
            check_filters = False
            prefix = "🧪 [DEMO]"
        else:
            check_filters = True
            prefix = "🚀 [SNIPER]"

        y_bid, y_ask = book_y['bids'][0][0], book_y['asks'][0][0]
        x_bid, x_ask = book_x['bids'][0][0], book_x['asks'][0][0]

        logger.info(f"SCAN {pair}: Z={z:.4f} (EntryTh:{Z_SOFT_ENTRY}) | RSI={rsi:.1f} | Vol={vol_z:.1f} | OpenOk:{can_open}")

        # --- 1. CLOSE LOGIC ---
        if pair in self.positions:
            pos = self.positions[pair]
            reason = None
            elapsed_hours = (time.time() - pos.entry_ts) / 3600.0

            if check_filters and vol_z > 4.0: reason = "🌪️ PANIC_VOL"
            elif (pos.side == 1 and z < -Z_STOP_LOSS) or (pos.side == -1 and z > Z_STOP_LOSS): 
                reason = f"🛑 HARD_SL (Z:{z:.2f})"
            elif check_filters and ((pos.side==1 and carry < -0.0002) or (pos.side==-1 and carry > 0.0002)): 
                reason = "💸 CARRY_FLIP"
            elif elapsed_hours > MAX_HOLD_HOURS: 
                reason = f"⏱️ TIME_STOP_({int(elapsed_hours)}h)"
            elif pos.side == 1: 
                if z > -Z_SOFT_EXIT: reason = "✅ TP_MEAN_REV"
            elif pos.side == -1: 
                if z < Z_SOFT_EXIT: reason = "✅ TP_MEAN_REV"
            
            if reason:
                px_y = y_bid if pos.side == 1 else y_ask
                px_x = x_ask if pos.side == 1 else x_bid
                await self._close_position(pair, px_y, px_x, reason, prefix)

        # --- 2. OPEN LOGIC ---
        elif pair not in self.positions and can_open:
            last_ts = self.last_close_ts.get(pair, 0)
            if time.time() - last_ts < COOLDOWN_SECONDS: return 

            side = 0
            is_safe = (vol_z < 2.5) if check_filters else True
            RSI_OVERSOLD, RSI_OVERBOUGHT = 35, 65
            
            if is_safe:
                if z < -Z_SOFT_ENTRY and rsi < RSI_OVERSOLD:
                    if not check_filters or carry >= -CARRY_TOLERANCE: side = 1 
                elif z > Z_SOFT_ENTRY and rsi > RSI_OVERBOUGHT:
                    if not check_filters or carry <= CARRY_TOLERANCE: side = -1 
            
            if side != 0:
                # Tính Signal Strength dựa trên scale Z của từng cặp
                signal_strength = min(abs(z) / (Z_HARD_CAP + 1e-9), 1.2)
                if signal_strength < 0.3: signal_strength = 0.3
                
                base_weight = self.allocations.get(pair, 0.1)
                final_weight = base_weight * signal_strength
                
                # Portfolio Heat Normalization
                active_pairs_count = len(self.positions) + 1
                final_weight /= max(1, active_pairs_count)

                if vol_z > 1.5:
                    final_weight /= (1 + (vol_z - 1.5))
                    prefix += " [VolCut]"
                if final_weight > 0.20: final_weight = 0.20 

                total_usd = self.equity * final_weight
                size_y = total_usd / (1 + abs(strat.current_beta))
                size_x = total_usd * abs(strat.current_beta) / (1 + abs(strat.current_beta))
                
                side_y = 'buy' if side == 1 else 'sell'
                ok_y, px_y, _ = self.check_liquidity_and_price(side_y, size_y, book_y)
                side_x = 'sell' if side == 1 else 'buy'
                ok_x, px_x, _ = self.check_liquidity_and_price(side_x, size_x, book_x)
                
                if ok_y and ok_x:
                    if USE_LIMIT_ORDERS: px_y = y_bid if side == 1 else y_ask
                    
                    loop = asyncio.get_running_loop()
                    # Vẽ biểu đồ với các đường ngưỡng động từ JSON
                    chart = await loop.run_in_executor(None, generate_signal_chart, pair, strat.z_history, Z_SOFT_ENTRY, Z_SOFT_EXIT, Z_STOP_LOSS)
                    
                    await self._open_position(pair, side, px_y, px_x, z, strat.current_beta, carry, total_usd, size_y, size_x, chart, prefix, vol_z)

    async def _open_position(self, pair, side, py, px, z, beta, carry, total, sy, sx, chart, prefix, vol_z):
        self.positions[pair] = Position(pair, side, py, px, z, beta, total, sy, sx, carry, str(datetime.now()), time.time())
        self.save_state()
        
        type_s = "MAKER-TAKER" if USE_LIMIT_ORDERS else "MARKET"
        icon = "🟢 LONG" if side == 1 else "🔴 SHORT"
        msg = (f"{prefix} <b>ENTRY</b>\n💎 <b>{pair}</b>\n⚙️ {type_s}\n🎯 {icon}\n📊 Z: {z:.4f} | Vol: {vol_z:.2f}\n💵 ${total:.0f}")
        await self.notifier.send_alert(msg, chart, True)
        logger.info(f"OPEN {pair} | Z:{z:.4f} | Vol:{vol_z:.2f} | Size:${total:.0f}")

    async def _close_position(self, pair, py, px, reason, prefix):
        pos = self.positions[pair]
        pnl_y = (py - pos.entry_price_y)/pos.entry_price_y * pos.side * pos.size_y
        pnl_x = (px - pos.entry_price_x)/pos.entry_price_x * (-pos.side) * pos.size_x
        
        fee_y = pos.size_y * (0.0002 if USE_LIMIT_ORDERS else 0.0005) 
        fee_x = pos.size_x * 0.0005 
        exit_fee = (pos.size_y + pos.size_x) * 0.0005
        
        net = pnl_y + pnl_x - (fee_y + fee_x + exit_fee)
        self.equity += net
        if pair in self.positions: del self.positions[pair]
        
        self.last_close_ts[pair] = time.time()
        
        report = self._update_daily_stats(net)
        self.save_state()
        
        emoji = "✅" if net > 0 else "🔻"
        msg = (f"{emoji} {prefix} <b>CLOSED</b>\n💎 <b>{pair}</b>\n📝 {reason}\n💵 <b>${net:+.2f}</b>{report}")
        await self.notifier.send_alert(msg, show_link=True)
        logger.info(f"CLOSE {pair} | {reason} | ${net:.2f}")
# --- RUNNER ---
class SniperBotV5:
    def __init__(self):
        self.provider = DataProvider()
        self.notifier = NotificationManager()
        self.execution = ExecutionEngine(self.notifier)
        self.strategies = []
        
        if not PAIRS_CONFIG_FILE.exists(): sys.exit("No Config")
        with open(PAIRS_CONFIG_FILE) as f: pairs = json.load(f)
        
        valid = pairs if DEMO_MODE else [p for p in pairs if p['pair'] in self.execution.allocations]
        if not valid and not DEMO_MODE: valid = pairs[:3]
        
        for p in valid: self.strategies.append(PairStrategy(p))
        logger.info(f"Sniper V5.1 (Production) Loaded. {len(self.strategies)} Pairs.")

    async def run(self):
        logger.info("System Ready...")
        while True:
            try:
                if self.execution.risk_manager.is_halted:
                    logger.warning("HALTED")
                    await asyncio.sleep(60); continue
                
                tasks = [self.scan_pair(s) for s in self.strategies]
                await asyncio.gather(*tasks)
                logger.info(f"❤️ Heartbeat | Eq: ${self.execution.equity:.2f} | Scanned: {len(tasks)}")
                await asyncio.sleep(LOOP_INTERVAL)
            except KeyboardInterrupt: break
            except Exception as e: logger.error(f"Error: {e}"); await asyncio.sleep(5)
        await self.provider.close()

    async def scan_pair(self, strat):
        d_y = await self.provider.fetch_data_package(strat.y_sym, WARMUP_CANDLES)
        d_x = await self.provider.fetch_data_package(strat.x_sym, WARMUP_CANDLES)
        
        if d_y[0] is None or d_x[0] is None: return
        
        strat.update(d_y[0]['c'].values, d_x[0]['c'].values, d_y[1], d_x[1])
        if strat.ready:
            await self.execution.process_signal(strat, d_y[2], d_x[2])

if __name__ == "__main__":
    try: asyncio.run(SniperBotV5().run())
    except KeyboardInterrupt: print("Shutdown.")