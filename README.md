Adaptive Quantitative Trading System (Crypto Futures)
Hệ thống Giao dịch Định lượng Thích nghi trên thị trường Tiền mã hóa sử dụng Bộ lọc Kalman và Tối ưu hóa Danh mục theo Kelly Criterion.
Đồ án Tốt nghiệp Cử nhân
Tác giả: Phan Nguyễn Xuân Toàn
GVHD: Ngô Phú Thanh
📖 Giới thiệu (Overview)
Dự án này xây dựng một hệ thống giao dịch tự động (Automated Trading System) theo chiến lược Statistical Arbitrage (Pairs Trading). Hệ thống giải quyết vấn đề độ trễ của các mô hình truyền thống bằng cách sử dụng Kalman Filter để ước lượng hệ số Hedge Ratio động theo thời gian thực.
Tính năng cốt lõi:
Dynamic Hedging: Sử dụng Kalman Filter & Ornstein-Uhlenbeck Process.
Risk Management: Tối ưu hóa vốn bằng Kelly Criterion và giới hạn tỷ trọng (Risk Capping).
High Performance: Kiến trúc AsyncIO (Bất đồng bộ) và Numba JIT (Tăng tốc tính toán).
Real-time Monitoring: Dashboard trực quan (Streamlit) và Cảnh báo tương tác qua Telegram.
AI Research: Tích hợp thử nghiệm LSTM (Dự báo biến động) và FinBERT (Phân tích tin tức).
⚙️ Cài đặt (Installation)
pip install -r requirements.txt
Cấu hình môi trường:
Tạo file .env tại thư mục gốc.
Điền thông tin (nếu chạy thật):
Env
BINANCE_API_KEY=your_api_key
BINANCE_SECRET=your_secret_key
TELEGRAM_TOKEN=your_bot_token
TELEGRAM_CHAT_ID=your_chat_id
🚀 Hướng dẫn chạy (Usage)
1️⃣ Chạy toàn bộ Pipeline (One-Click)
Để thực hiện quy trình từ A-Z: Tải dữ liệu -> Tính toán -> Chọn cặp -> Tối ưu hóa -> Backtest.
code
Bash
python src/run_pipeline.py
Lưu ý: Quá trình này có thể mất từ 15-30 phút tùy thuộc vào lượng dữ liệu.
Kết quả: Sẽ tạo ra các file model trong models/ và biểu đồ trong thesis_images_final/.
2️⃣ Chạy Hệ thống Live (Demo/Production)
Hệ thống gồm 2 thành phần chạy song song. Hãy mở 2 cửa sổ Terminal:
Terminal 1: Chạy Bot (Backend Engine)
code
Bash
python src/bot_pro_main.py
(Để bật chế độ Demo bắn lệnh liên tục, sửa DEMO_MODE = True trong file code).
Terminal 2: Chạy Dashboard (Frontend UI)
code
Bash
streamlit run src/dashboard_pro.py
📂 Cấu trúc Dự án (Project Structure)
Crypto_Trading_Thesis/
├── data/
│   ├── raw/                  # Dữ liệu thô (Parquet)
│   ├── processed/            # Dữ liệu đã xử lý Feature Engineering
│   └── production_state.json # Trạng thái Bot (Real-time)
├── logs/                     # Nhật ký hoạt động (JSON format)
├── models/
│   ├── optimized_pairs.json  # Tham số Z-Score tối ưu
│   ├── kelly_allocation.json # Tỷ trọng vốn
│   └── signals_filtered.pkl  # Dữ liệu Backtest
├── src/
│   ├── bot_pro_main.py       # [MAIN] Bot thực thi lệnh (AsyncIO)
│   ├── dashboard_pro.py      # [UI] Giao diện giám sát
│   ├── run_pipeline.py       # Script chạy tự động toàn bộ quy trình
│   ├── kalman_filter.py      # Thuật toán lõi
│   ├── backtester_pro_v4.py  # Hệ thống kiểm thử
│   ├── ml_optimizer_v2.py    # Tối ưu hóa tham số
│   ├── pair_selection.py     # Lọc cặp đồng tích hợp
│   └── ... (các file tiện ích khác)
├── thesis_images_final/      # Chứa biểu đồ xuất ra cho báo cáo
├── requirements.txt
└── README.md