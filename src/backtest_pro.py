import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
import pickle
from pathlib import Path
from datetime import datetime, timezone
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr

# ================= CONFIGURATION =================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# 1. THAM SỐ VỐN
INITIAL_CAPITAL = 10000.0
COST_PER_TRADE = 0.0004  # 0.04% (Taker fee on Binance VIP0 is 0.05%, discount w/ BNB -> 0.04%)

# 2. THAM SỐ LỌC (FILTERING)
MIN_SHARPE_THRESHOLD = 0.25
MAX_SINGLE_PAIR_DD = 0.55       # Loại cặp nào từng sập quá 55%
MIN_TRADE_COUNT = 5
MIN_AVG_PROFIT_PER_TRADE_THRESHOLD = COST_PER_TRADE * 1.1

# 3. RÀNG BUỘC ĐA DẠNG HÓA
MAX_PAIRS_PER_ASSET = 2         # Không chọn quá 2 cặp chứa cùng 1 coin (VD: không chọn 3 cặp dính BONK)

# 4. QUẢN LÝ VỐN & THỜI GIAN
TARGET_LEVERAGE = 5.0           # Đòn bẩy mục tiêu (1.0 = An toàn)
TIER1_ALLOCATION = 0.60         # 60% vốn cho nhóm Tier 1 (Sharpe cao nhất)
TIER2_ALLOCATION = 0.40         # 40% vốn cho nhóm Tier 2
OOS_DATE_STR = "2024-06-01"     # Mốc chia Out-of-Sample
KELLY_FILE = MODELS_DIR / "kelly_allocation.json"

# ================= SETUP LOGGING =================
logger = logging.getLogger("BacktesterV5")
logger.setLevel(logging.INFO)
# Clear old handlers if any
if logger.hasHandlers():
    logger.handlers.clear()

formatter = logging.Formatter('%(message)s')

# File Handler
fh = logging.FileHandler(LOGS_DIR / "backtest.json.log", encoding='utf-8')
fh.setFormatter(formatter)
logger.addHandler(fh)

# Console Handler
ch = logging.StreamHandler()
ch.setFormatter(formatter)
logger.addHandler(ch)

for p in [MODELS_DIR, LOGS_DIR]:
    p.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# [MODULE] REGIME STRESS TESTER (THESIS GRADE - V3.0 FINAL)
# ==============================================================================
class RegimeStressTester:
    def __init__(self, portfolio_curve, benchmark_curve, signals_dict):
        """
        Input:
            portfolio_curve: pd.Series (Equity Curve của Bot)
            benchmark_curve: pd.Series (Equity Curve của Market/BTC)
            signals_dict: dict chứa dataframes của các cặp
        """
        # Convert Equity to Hourly Returns
        self.strat_ret = portfolio_curve.pct_change().fillna(0)
        self.mkt_ret = benchmark_curve.pct_change().fillna(0)
        self.signals = signals_dict

        # Align Data
        common_idx = self.strat_ret.index.intersection(self.mkt_ret.index)
        self.strat_ret = self.strat_ret.loc[common_idx]
        self.mkt_ret = self.mkt_ret.loc[common_idx]

    def _calc_metrics(self, returns):
        """
        Tính toán metrics chuẩn.
        Lưu ý: Active Returns chỉ tính trên những khung giờ có giao dịch
        để tránh việc bị làm loãng bởi các giờ nghỉ (idle periods).
        """
        if len(returns) < 24:
            return 0.0, 0.0, 0.0, 0.0

        # 1. Sharpe (Annualized from Hourly)
        std = returns.std()
        sharpe = (returns.mean() / std * np.sqrt(24 * 365)) if std != 0 else 0

        # 2. Max Drawdown
        cum = (1 + returns).cumprod()
        dd = (cum / cum.cummax() - 1).min() * 100

        # 3. Active Return (Avg return per active hour)
        active_periods = returns[returns != 0]
        active_daily_ret = active_periods.mean() * 24 * 100 if len(active_periods) > 0 else 0

        # 4. Win Rate
        wr = len(active_periods[active_periods > 0]) / len(active_periods) * 100 if len(active_periods) > 0 else 0

        return sharpe, dd, active_daily_ret, wr

    def run_full_analysis(self):
        print("\n" + "="*80)
        print("REGIME STABILITY ANALYSIS (STRESS TEST - V3.0)")
        print("="*80)
        self.run_trend_regime_test()
        self.run_volatility_regime_test()
        self.run_cointegration_stability_test()

    def run_trend_regime_test(self):
        print(f"\n[TEST 1] MARKET TREND REGIME (Sideway vs Extreme)")
        # Logic: Rolling Abs Mean (Window 1 tuần = 168h)
        trend_strength = self.mkt_ret.abs().rolling(168).mean()
        try:
            labels = ['Sideway', 'Normal', 'Extreme Trend']
            regimes = pd.qcut(trend_strength, q=3, labels=labels)
        except ValueError:
            return

        print(f"{'REGIME':<15} | {'SHARPE':<8} | {'MAX DD':<10} | {'ACT. RET/DAY':<12} | {'WIN RATE':<10}")
        print("-" * 75)

        for label in labels:
            mask = (regimes == label)
            sub_ret = self.strat_ret.loc[mask]
            if len(sub_ret) == 0: continue
            s, d, ret, w = self._calc_metrics(sub_ret)
            print(f"{label:<15} | {s:.2f}     | {d:>6.2f}%    | {ret:>9.2f}%    | {w:>7.1f}%")
        print("-" * 75)
        print(">> NHẬN XÉT: Chiến lược cần duy trì MaxDD ổn định ngay cả trong Extreme Trend.")

    def run_volatility_regime_test(self):
        print(f"\n[TEST 2] VOLATILITY REGIME (Low vs High Variance)")
        # Logic: Rolling Std (Window 1 tuần = 168h)
        volatility = self.mkt_ret.rolling(168).std()
        try:
            labels = ['Low Vol', 'Medium Vol', 'High Vol']
            regimes = pd.qcut(volatility, q=3, labels=labels)
        except:
            return

        print(f"{'VOL REGIME':<15} | {'SHARPE':<8} | {'MAX DD':<10} | {'ACT. RET/DAY':<12} | {'WIN RATE':<10}")
        print("-" * 75)

        for label in labels:
            mask = (regimes == label)
            sub_ret = self.strat_ret.loc[mask]
            s, d, ret, w = self._calc_metrics(sub_ret)
            print(f"{label:<15} | {s:.2f}     | {d:>6.2f}%    | {ret:>9.2f}%    | {w:>7.1f}%")
        print("-" * 75)
        print(">> KỲ VỌNG: High Vol thường đi kèm High Return (spread giãn) nhưng rủi ro cao hơn.")

    def run_cointegration_stability_test(self):
        print(f"\n[TEST 3] COINTEGRATION STABILITY (Top 3 Pairs Analysis)")
        print("Methodology: Ornstein-Uhlenbeck Half-Life breakdown (Threshold: 48h)")
        
        if not self.signals:
            return

        # 1. Rank Pairs by Sharpe (Risk-Adjusted Return)
        scored_pairs = []
        for p, data in self.signals.items():
            rets = data['net_ret']
            if rets.std() > 0:
                # Annualized Sharpe
                sh = rets.mean() / rets.std() * np.sqrt(24 * 365)
                scored_pairs.append((p, sh, data))
        
        # Select Top 3 Pairs based on Sharpe
        top_3 = sorted(scored_pairs, key=lambda x: x[1], reverse=True)[:3]

        print("-" * 85)
        print(f"{'PAIR / STATE':<30} | {'SHARPE':<8} | {'MAX DD':<10} | {'WIN RATE':<10} | {'% TIME':<8}")
        print("-" * 85)

        agg_stable_sharpe = []
        agg_broken_drawdown = []

        for pair_name, sharpe_val, df in top_3:
            # --- LOGIC TÍNH ROLLING HALF-LIFE ---
            window = 300
            spread = df['spread'] if 'spread' in df.columns else (df['Y_log'] - df['beta_shifted'] * df['X_log'])
            
            # Proxy AR(1) via Correlation
            lagged_spread = spread.shift(1)
            rolling_corr = spread.rolling(window).corr(lagged_spread)
            rolling_corr_clipped = rolling_corr.clip(upper=0.999, lower=0.001)
            rolling_halflife = -np.log(2) / np.log(rolling_corr_clipped)

            # Define Regimes
            breakdown_mask = rolling_halflife > 48.0
            
            # Calc Metrics
            s_stable, d_stable, _, w_stable = self._calc_metrics(df['net_ret'][~breakdown_mask])
            s_broken, d_broken, _, w_broken = self._calc_metrics(df['net_ret'][breakdown_mask])
            
            breakdown_pct = breakdown_mask.mean() * 100

            # Collect for aggregation
            agg_stable_sharpe.append(s_stable)
            agg_broken_drawdown.append(d_broken)

            # Print Rows
            clean_name = pair_name.replace("_USDT", "")
            print(f"> {clean_name} (Sharpe: {sharpe_val:.1f})")
            print(f"  {'Stable (HL<48h)':<28} | {s_stable:.2f}     | {d_stable:>6.2f}%    | {w_stable:>6.1f}%     | {100-breakdown_pct:>5.1f}%")
            print(f"  {'Broken (HL>48h)':<28} | {s_broken:.2f}     | {d_broken:>6.2f}%    | {w_broken:>6.1f}%     | {breakdown_pct:>5.1f}%")
            print("." * 85)

        # Summary Conclusion
        avg_broken_dd = np.mean(agg_broken_drawdown) if agg_broken_drawdown else 0
        avg_stable_sharpe = np.mean(agg_stable_sharpe) if agg_stable_sharpe else 0
        
        print(f"\n>> SUMMARY (Median of Top 3):")
        print(f"   1. Avg Broken State Drawdown: {avg_broken_dd:.2f}% (Should be manageable)")
        print(f"   2. Avg Stable State Sharpe:   {avg_stable_sharpe:.2f} (Profit Engine)")
        
        if avg_broken_dd > -25: # Drawdown is negative number, so > -25 means better than -25%
            print(">> KẾT LUẬN: Hệ thống thể hiện tính Robust cao. Ngay cả khi Cointegration gãy (Broken),")
            print("             cơ chế Risk Management vẫn giữ Drawdown trong phạm vi kiểm soát.")
        else:
            print(">> CẢNH BÁO: Rủi ro cao khi Spread mất tính dừng (Non-stationary).")


# ==============================================================================
# [MODULE] CORE BACKTESTER
# ==============================================================================
class Backtester:
    def __init__(self, signals):
        self.signals = signals
        self.portfolio_curve = pd.Series(dtype=float)
        self.price_only_curve = pd.Series(dtype=float)
        self.benchmark_curve = pd.Series(dtype=float)
        self.oos_dt = pd.Timestamp(OOS_DATE_STR, tz='UTC')

    def calculate_stats(self, df):
        turnover = df['position'].diff().abs().sum()
        est_trades = turnover / 2.0
        if est_trades < 1:
            return {'sharpe': 0, 'total_trades': 0}
        
        mean_ret = df['net_ret'].mean()
        std_ret = df['net_ret'].std()
        sharpe = (mean_ret / std_ret) * np.sqrt(24 * 365) if std_ret != 0 else 0
        return {'sharpe': sharpe, 'total_trades': int(est_trades)}

    def calculate_advanced_metrics(self, df_active):
        if len(df_active) < 30: return {}
        
        X = df_active['ret_x'].values.reshape(-1, 1)
        y = df_active['net_ret'].values.reshape(-1, 1)
        
        try:
            reg = LinearRegression(fit_intercept=True).fit(X, y)
            beta = reg.coef_[0][0]
            
            var_mkt = np.var(X)
            var_strat = np.var(y)
            
            purity = (1 - (beta**2 * var_mkt / var_strat)) * 100 if var_strat > 0 else 0
            
            vol_unhedged = df_active['ret_y'].std()
            vol_hedged = df_active['net_ret'].std()
            hq = (1 - (vol_hedged / vol_unhedged)) * 100 if vol_unhedged > 0 else 0
            
            residuals = y - reg.predict(X)
            idio_vol = np.std(residuals)
            ir = (reg.intercept_[0] * 24 * 365) / (idio_vol * np.sqrt(24*365)) if idio_vol > 0 else 0
            
            return {"purity": purity, "hq": hq, "beta": beta, "ir": ir}
        except:
            return {}

    def run_backtest(self):
        logger.info("=" * 65)
        logger.info(f"STARTING BACKTEST")
        
        temp_candidates = []
        valid_pairs_returns = pd.DataFrame()
        valid_pairs_price_returns = pd.DataFrame()
        weighted_components_x = pd.DataFrame()
        weighted_components_y = pd.DataFrame()
        pnl_sources = {'price': 0.0, 'carry': 0.0}
        ic_scores = []  # List để tính IC trung bình

        # --- BƯỚC 1: TÍNH PNL SƠ BỘ ---
        for pair, df in self.signals.items():
            df.index = pd.to_datetime(df.index)
            if df.empty: continue
            
            df['ret_y'] = df['Y_log'].diff().fillna(0)
            df['ret_x'] = df['X_log'].diff().fillna(0)
            
            hedge_ratio = df['beta_shifted'] if 'beta_shifted' in df.columns else df['beta'].shift(1).fillna(1.0)
            raw_spread_ret = df['ret_y'] - (hedge_ratio * df['ret_x'])
            
            # --- [RESTORED] TÍNH RANK IC ---
            # Signal là -Z_Score (Z cao thì Short -> Kỳ vọng giá giảm)
            signal_factor = -df['z_score']
            next_ret = raw_spread_ret.shift(-1)
            valid_mask = np.isfinite(signal_factor) & np.isfinite(next_ret)
            
            if np.sum(valid_mask) > 100:
                ic_val, _ = spearmanr(signal_factor[valid_mask], next_ret[valid_mask])
            else:
                ic_val = 0.0
            # -------------------------------

            # PnL Calc
            if 'carry' in df.columns:
                carry_ret = (df['position'].shift(1).fillna(0)) * df['carry'].shift(1) / 8.0
            elif 'Y_fr' in df.columns:
                carry_ret = (df['position'].shift(1).fillna(0)) * (df['X_fr'].shift(1) - df['Y_fr'].shift(1)) / 8.0
            else:
                carry_ret = 0.0
                
            prev_pos = df['position'].shift(1).fillna(0)
            price_pnl = prev_pos * raw_spread_ret
            costs = df['position'].diff().abs().fillna(0) * COST_PER_TRADE
            
            df['net_ret'] = price_pnl + carry_ret - costs
            df['price_ret_net'] = price_pnl - costs
            
            cumulative_ret = (1 + df['net_ret']).cumprod()
            running_max = cumulative_ret.cummax()
            drawdown = (cumulative_ret - running_max) / running_max
            
            # 2. Tìm Max Drawdown của cặp
            max_dd_pair = drawdown.min()
            
            # 3. KILL SWITCH: Nếu từng sập quá 55% -> LOẠI NGAY LẬP TỨC
            if max_dd_pair < -MAX_SINGLE_PAIR_DD:
                logger.warning(f"REJECTED {pair}: Max DD {max_dd_pair*100:.2f}% (Too Risky)")
                continue
            
            stats = self.calculate_stats(df)
            
            if stats['sharpe'] > MIN_SHARPE_THRESHOLD:
                temp_candidates.append({
                    'pair': pair,
                    'sharpe': stats['sharpe'],
                    'ic': ic_val,
                    'df': df,
                    'price_pnl_sum': price_pnl.sum(),
                    'carry_pnl_sum': carry_ret.sum()
                })

        # --- BƯỚC 2: LỌC TRÙNG (DIVERSIFICATION) ---
        temp_candidates.sort(key=lambda x: x['sharpe'], reverse=True)
        asset_usage_count = {}
        final_selected = []
        
        logger.info("-" * 65)
        logger.info(f"{'PAIR':<25} | {'SHARPE':<6} | {'IC':<7} | {'STATUS'}")
        
        for cand in temp_candidates:
            pair = cand['pair']
            try:
                assets = pair.replace("_USDT", "").split("-")
                y_asset, x_asset = assets[0], assets[1]
            except:
                continue
                
            count_y = asset_usage_count.get(y_asset, 0)
            count_x = asset_usage_count.get(x_asset, 0)
            
            if count_y < MAX_PAIRS_PER_ASSET and count_x < MAX_PAIRS_PER_ASSET:
                final_selected.append(cand)
                asset_usage_count[y_asset] = count_y + 1
                asset_usage_count[x_asset] = count_x + 1
                ic_scores.append(cand['ic'])
                logger.info(f"{pair:<25} | {cand['sharpe']:.2f}   | {cand['ic']:.4f}  | SELECTED")
                pnl_sources['price'] += cand['price_pnl_sum']
                pnl_sources['carry'] += cand['carry_pnl_sum']
            else:
                logger.info(f"{pair:<25} | {cand['sharpe']:.2f}   | {cand['ic']:.4f}  | DROPPED")

        if not final_selected:
            logger.error("NO PAIRS SELECTED!")
            return

        # --- BƯỚC 3: XÂY DỰNG PORTFOLIO ---
        for item in final_selected:
            pair = item['pair']
            df = item['df']
            valid_pairs_returns[pair] = df['net_ret']
            valid_pairs_price_returns[pair] = df['price_ret_net']
            weighted_components_x[pair] = df['ret_x']
            weighted_components_y[pair] = df['ret_y']

        # 4. PHÂN TẦNG VỐN (ALLOCATION)
        sorted_pairs = sorted(final_selected, key=lambda x: x['sharpe'], reverse=True)
        num_core = max(2, int(len(sorted_pairs) * 0.4))
        tier1_pairs = sorted_pairs[:num_core]
        tier2_pairs = sorted_pairs[num_core:]

        # Điều chỉnh tỷ lệ nếu không có tier 2
        alloc_t1 = TIER1_ALLOCATION
        alloc_t2 = TIER2_ALLOCATION
        if not tier2_pairs:
            alloc_t1 = 1.0
            alloc_t2 = 0.0

        final_weights = {}
        logger.info("-" * 65)
        logger.info(f"AUTO ALLOCATION (Target Lev: {TARGET_LEVERAGE}x | Core: {alloc_t1*100}%)")

        def distribute_weights(pairs_list, total_alloc_pct):
            if not pairs_list: return
            total_sharpe = sum(p['sharpe'] for p in pairs_list)
            for p in pairs_list:
                # Tỷ trọng dựa trên đóng góp Sharpe
                raw_w = (p['sharpe'] / total_sharpe) * total_alloc_pct * TARGET_LEVERAGE
                # Cap 30% per pair
                capped_w = min(raw_w, 0.30 * TARGET_LEVERAGE)
                final_weights[p['pair']] = capped_w
                
                tier_name = "TIER 1" if total_alloc_pct == alloc_t1 else "TIER 2"
                logger.info(f"{p['pair']:<25} | Sharpe: {p['sharpe']:.2f} | {tier_name:<10} | Alloc: {capped_w*100:.1f}%")

        distribute_weights(tier1_pairs, alloc_t1)
        distribute_weights(tier2_pairs, alloc_t2)

        with open(KELLY_FILE, 'w') as f:
            json.dump(final_weights, f, indent=4)

        # Portfolio Sim
        weighted_returns = valid_pairs_returns.copy()
        weighted_price_returns = valid_pairs_price_returns.copy()
        
        market_proxy = pd.Series(0.0, index=valid_pairs_returns.index)
        unhedged_proxy = pd.Series(0.0, index=valid_pairs_returns.index)
        
        total_weight = 0.0
        for pair in weighted_returns.columns:
            w = final_weights.get(pair, 0)
            weighted_returns[pair] *= w
            weighted_price_returns[pair] *= w
            if w > 0:
                market_proxy += weighted_components_x[pair] * w
                unhedged_proxy += weighted_components_y[pair] * w
                total_weight += w
        
        if total_weight > 0:
            market_proxy /= total_weight
            
        portfolio_ret = weighted_returns.sum(axis=1)
        price_only_ret = weighted_price_returns.sum(axis=1)
        
        self.portfolio_curve = INITIAL_CAPITAL * (1 + portfolio_ret).cumprod()
        self.price_only_curve = INITIAL_CAPITAL * (1 + price_only_ret).cumprod()
        self.benchmark_curve = INITIAL_CAPITAL * (1 + market_proxy).cumprod()

        # --- [NEW] TÍNH TỔNG SỐ LỆNH THỰC TẾ ---
        total_trades_portfolio = 0
        for pair, df in self.signals.items():
            # Chỉ đếm lệnh của các cặp được chọn vào Portfolio
            if pair in final_weights and final_weights[pair] > 0:
                # Turnover = Tổng thay đổi position (Entry + Exit)
                # Số lệnh = Turnover / 2
                t_count = df['position'].diff().abs().sum() / 2.0
                total_trades_portfolio += t_count

        # --- FINAL REPORT ---
        print("\n" + "="*60)
        print("INSTITUTIONAL METRICS REPORT (V5.7 - FINAL)")
        print("="*60)
        
        final_equity = self.portfolio_curve.iloc[-1]
        net_profit_usd = final_equity - INITIAL_CAPITAL
        avg_ic = np.mean(ic_scores) if ic_scores else 0.0
        
        print(f"PnL BREAKDOWN (Estimate):")
        print(f"   + Net Profit (Total): ${net_profit_usd:,.2f}")
        print(f"   > Price Action: {'Positive' if pnl_sources['price'] > 0 else 'Negative 🔻'}")
        print(f"   > Carry:        {'Positive' if pnl_sources['carry'] > 0 else 'Negative 🔻'}")
        print("-" * 60)
        
        df_ana = pd.DataFrame({'net_ret': portfolio_ret, 'ret_x': market_proxy, 'ret_y': unhedged_proxy, 'position': 1}).dropna()
        df_clean = df_ana[(df_ana['net_ret']!=0) | (df_ana['ret_x']!=0)].dropna()
        
        adv = self.calculate_advanced_metrics(df_clean)
        print(f"1. Strategy Purity: {adv.get('purity',0):.2f}%")
        print(f"2. Hedge Quality:   {adv.get('hq',0):.2f}%")
        print(f"3. Portfolio Beta:  {adv.get('beta',0):.4f}")
        print(f"4. Info Ratio (IR): {adv.get('ir',0):.2f}")
        print(f"5. Avg Rank IC:     {avg_ic:.4f}")
        print(f"6. Total Trades:    {int(total_trades_portfolio)}") # <--- [NEW] IN RA SỐ LỆNH
        print("="*60)

        # Chạy Stress Test
        tester = RegimeStressTester(
            portfolio_curve=self.portfolio_curve,
            benchmark_curve=self.benchmark_curve,
            signals_dict=self.signals
        )
        tester.run_full_analysis()
        
        # Vẽ Chart
        self.plot_equity_pro()

    def plot_equity_pro(self):
        plt.style.use('dark_background')
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
        
        df_plot = pd.DataFrame({'equity': self.portfolio_curve}, index=self.portfolio_curve.index)
        peak = df_plot['equity'].cummax()
        df_plot['drawdown'] = (df_plot['equity'] - peak) / peak * 100
        
        oos_dt = pd.Timestamp(OOS_DATE_STR, tz='UTC')
        train_mask = df_plot.index < oos_dt
        test_mask = df_plot.index >= oos_dt
        
        # Plot Equity
        ax1.plot(df_plot.index[train_mask], df_plot['equity'][train_mask], color='#00ff9d', lw=2, label='In-Sample (Total)')
        if test_mask.any():
            ax1.plot(df_plot.index[test_mask], df_plot['equity'][test_mask], color='#ffab00', lw=2.5, label='Out-of-Sample (Total)')
            ax1.axvspan(df_plot.index[test_mask][0], df_plot.index[test_mask][-1], color='#ffab00', alpha=0.05)
            
        ax1.plot(self.price_only_curve.index, self.price_only_curve, color='white', lw=1, linestyle=':', alpha=0.7, label='Price Only (No Funding)')
        
        if not self.benchmark_curve.empty:
            bench_norm = self.benchmark_curve / self.benchmark_curve.iloc[0] * INITIAL_CAPITAL
            ax1.plot(bench_norm.index, bench_norm, color='#4da6ff', lw=1, alpha=0.4, linestyle='--', label='Market Benchmark')
            
        ax1.axvline(oos_dt, color='white', linestyle='--', alpha=0.6)
        ax1.set_ylabel('Equity ($)')
        ax1.legend(loc='upper left', frameon=True, facecolor='#121212')
        ax1.grid(True, alpha=0.1)
        
        # Plot Drawdown
        ax2.fill_between(df_plot.index, 0, df_plot['drawdown'], color='#ff3a3a', alpha=0.4)
        ax2.plot(df_plot.index, df_plot['drawdown'], color='#ff3a3a', lw=0.7)
        ax2.set_ylabel('DD (%)')
        ax2.grid(True, alpha=0.1)
        
        total_ret = (df_plot['equity'].iloc[-1] / INITIAL_CAPITAL - 1) * 100
        plt.suptitle(f"FINAL EQUITY CURVE (Net: {total_ret:.2f}%)", fontsize=16, fontweight='bold', color='white')
        
        out_path = LOGS_DIR / "final_equity_thesis_ready.png"
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        logger.info(f"Chart saved: {out_path}")

# ================= MAIN EXECUTION =================
if __name__ == "__main__":
    pkl_path = MODELS_DIR / "signals_filtered.pkl"
    try:
        with open(pkl_path, 'rb') as f:
            signals = pickle.load(f)
        
        bt = Backtester(signals)
        bt.run_backtest()
        
    except FileNotFoundError:
        print(f"File not found: {pkl_path}")
    except Exception as e:
        print(f"Error occurred: {e}")