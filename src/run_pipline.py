"""
AUTOMATED QUANT PIPELINE RUNNER
-------------------------------
Mục tiêu: Chạy toàn bộ quy trình từ A-Z chỉ với 1 cú click.
Quy trình:
1. Data Loader (Tải dữ liệu)
2. Feature Engineering (Tính toán chỉ số)
3. Pair Selection (Chọn cặp)
4. ML Optimizer (Tối ưu tham số)
5. Signal Generator (Sinh tín hiệu)
6. Backtester (Kiểm thử & Báo cáo)
7. Thesis Analytics (Vẽ biểu đồ đẹp)
"""

import subprocess
import sys
import time
import os
from pathlib import Path

# Định nghĩa đường dẫn tới thư mục src
SRC_DIR = Path(__file__).resolve().parent

def run_step(script_name, description):
    print(f"\n{'='*60}")
    print(f"BẮT ĐẦU: {description}")
    print(f"File: src/{script_name}")
    print(f"{'='*60}\n")
    
    script_path = SRC_DIR / script_name
    
    if not script_path.exists():
        print(f"LỖI: Không tìm thấy file {script_name}")
        sys.exit(1)

    try:
        # Gọi lệnh python để chạy file con
        start_time = time.time()
        # sys.executable đảm bảo dùng đúng python trong venv hiện tại
        subprocess.check_call([sys.executable, str(script_path)])
        
        elapsed = time.time() - start_time
        print(f"\nHOÀN THÀNH: {description} (trong {elapsed:.2f}s)")
        time.sleep(1) 
        
    except subprocess.CalledProcessError as e:
        print(f"\nTHẤT BẠI: {description} gặp lỗi (Exit code: {e.returncode})")
        print("Dừng Pipeline.")
        sys.exit(1)
    except Exception as e:
        print(f"\nLỖI KHÔNG XÁC ĐỊNH: {e}")
        sys.exit(1)

def main():
    print("KHỞI ĐỘNG HỆ THỐNG QUANT TRADING PIPELINE...")
    print("------------------------------------------------")
    
    # --- BƯỚC 1: DỮ LIỆU ---
    # Lưu ý: Bước này tốn nhiều thời gian. 
    # Nếu bạn đã có dữ liệu rồi và chỉ muốn test logic, hãy comment dòng này lại (#).
    #run_step("data_loader.py", "Tải & Làm sạch Dữ liệu (Data Loader)")
    
    # --- BƯỚC 2: XỬ LÝ ---
    #run_step("feature_eng.py", "Tính toán Đặc trưng (Feature Engineering)")
    
    # --- BƯỚC 3: NGHIÊN CỨU ---
    #run_step("pair_selection.py", "Lọc cặp Đồng tích hợp (Pair Selection)")
    #run_step("ml_optimizer.py", "Tối ưu hóa Tham số (ML Optimizer)")
    
    # --- BƯỚC 4: KIỂM THỬ ---
    #run_step("signal_generator.py", "Sinh Tín hiệu Giao dịch (Signal Gen)")
    #run_step("backtest_pro.py", "Kiểm thử & Quản trị vốn (Backtester)")
    
    # --- BƯỚC 5: BÁO CÁO ---
    # Bước này sẽ vẽ 7 cái biểu đồ đẹp để dán vào báo cáo
    #run_step("thesis_analytics.py", "Vẽ Biểu đồ Báo cáo (Thesis Charts)")

    print("\n" + "="*60)
    print("TOÀN BỘ PIPELINE ĐÃ CHẠY THÀNH CÔNG!")
    print(f"Kết quả Model: models/")
    print(f"Biểu đồ Báo cáo: thesis_images_final/")
    print(f"Logs chi tiết: logs/")
    print("="*60)

if __name__ == "__main__":
    main()