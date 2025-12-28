import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import numpy as np

def generate_signal_chart(pair, z_scores, entry, exit, sl):
    """
    Vẽ chart chuẩn Hedge Fund Style:
    - Nền đen tuyệt đối (Pitch Black) để hợp với Telegram.
    - Màu sắc Neon (Cyberpunk).
    - Hiển thị vùng lãi/lỗ rõ ràng.
    """
    # Cấu hình Style
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 4.5)) # Tỉ lệ chuẩn điện thoại
    fig.patch.set_facecolor('#0E1117')
    ax.set_facecolor('#0E1117')
    
    # Data
    data = np.array(z_scores[-100:]) # Lấy 100 nến gần nhất
    x = range(len(data))
    
    # 1. Vẽ Vùng Stoploss (Nguy hiểm) - Màu đỏ mờ
    ax.fill_between(x, entry + sl, 10, color='#FF3B30', alpha=0.15, label='SL Zone')
    ax.fill_between(x, -entry - sl, -10, color='#FF3B30', alpha=0.15)
    
    # 2. Vẽ Vùng Entry (Cơ hội) - Màu xanh mờ
    ax.fill_between(x, entry, entry + sl, color='#34C759', alpha=0.1)
    ax.fill_between(x, -entry, -entry - sl, color='#34C759', alpha=0.1)

    # 3. Vẽ các đường kẻ (Thresholds)
    # Entry Lines
    ax.axhline(entry, color='#34C759', linestyle='--', linewidth=1, label=f'Short Threshold ({entry})')
    ax.axhline(-entry, color='#34C759', linestyle='--', linewidth=1, label=f'Long Threshold ({-entry})')
    
    # Exit Lines
    ax.axhline(exit, color='#FFD60A', linestyle=':', linewidth=1, alpha=0.8, label='Mean Reversion Exit')
    ax.axhline(-exit, color='#FFD60A', linestyle=':', linewidth=1, alpha=0.8)
    
    # Zero Line
    ax.axhline(0, color='white', linewidth=0.5, alpha=0.3)

    # 4. Vẽ Z-Score (Đường tín hiệu chính)
    # Tô màu đường line: Xanh khi dương, Cam khi âm (hoặc ngược lại tùy logic)
    ax.plot(x, data, color='#00E5FF', linewidth=2, label='Spread Z-Score')
    
    # Đánh dấu điểm hiện tại
    current_z = data[-1]
    ax.scatter(len(data)-1, current_z, color='white', s=60, zorder=5)
    ax.annotate(f'{current_z:.2f}', (len(data)-1, current_z), 
                xytext=(5, 5), textcoords='offset points', color='white', fontweight='bold')

    # Trang trí
    ax.set_title(f"STATISTICAL ARBITRAGE: {pair}", fontsize=14, fontweight='bold', color='white', pad=15)
    ax.legend(loc='upper left', fontsize=8, framealpha=0.2)
    ax.grid(True, alpha=0.05, linestyle='--')
    
    # Ẩn khung viền xấu xí
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')
    
    ax.set_ylabel("Standard Deviations (σ)", color='gray', fontsize=9)
    
    # Lưu ảnh
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150, facecolor=fig.get_facecolor())
    buf.seek(0)
    plt.close(fig)
    return buf