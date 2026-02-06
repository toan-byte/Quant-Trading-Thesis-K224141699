# Hệ thống Giao dịch Định lượng Statistical Arbitrage Thích nghi động
**Lĩnh vực:** Tài chính định lượng (Quantitative Finance) / Giao dịch thuật toán (Algorithmic Trading)

## 1. Tổng quan đề tài (Abstract)
Dự án tập trung xây dựng một hệ thống giao dịch tự động hóa toàn phần (End-to-End) dựa trên chiến lược Kinh doanh chênh lệch giá thống kê (Statistical Arbitrage). Mục tiêu cốt lõi là khai thác tính dừng (Stationarity) của chuỗi Spread giữa các cặp tài sản có tính đồng tích hợp (Cointegration). Bằng cách ứng dụng bộ lọc Kalman (Kalman Filter) dưới dạng mô hình không gian trạng thái (State-Space Model), hệ thống có khả năng thích nghi động với sự biến đổi của hệ số phòng hộ (Hedge Ratio), từ đó duy trì trạng thái trung lập thị trường (Market Neutral) trong các giai đoạn biến động cực đoan.

---

## 2. Các thành phần cốt lõi của hệ thống

### 2.1. Quản trị dữ liệu tần suất cao (ETL Pipeline)
*   **Thu thập dữ liệu tự động:** ETL pipeline kết nối trực tiếp với Binance Futures API để truy xuất dữ liệu đa nguồn: OHLCV, Tỷ lệ tài trợ (Funding Rate) và Sổ lệnh (Orderbook).
*   **Toàn vẹn dữ liệu:** Quy trình tiền xử lý bao gồm xử lý khoảng trống dữ liệu (Gaps), khử nhiễu (Denoising) và căn chỉnh thời gian (Alignment) đồng bộ giữa các tài sản.
*   **Tối ưu hóa lưu trữ:** Sử dụng định dạng Parquet để lưu trữ dữ liệu chuỗi thời gian lớn, tối ưu hóa tốc độ truy vấn phục vụ quá trình tối ưu hóa tham số (Backtesting).

### 2.2. Thuật toán sàng lọc thống kê (Pair Selection)
*   **Phân tích đồng tích hợp:** Sử dụng kiểm định Engle-Granger để xác định các cặp tài sản tồn tại mối quan hệ cân bằng dài hạn (Long-term Equilibrium) với mức ý nghĩa P-value < 0.15.
*   **Kiểm định tính hồi quy:** Ứng dụng hệ số Hurst Exponent (< 0.5) và mô hình Ornstein-Uhlenbeck để đo lường tốc độ hồi quy trung bình (Half-life), loại bỏ các trường hợp hồi quy giả tạo hoặc quá chậm.

### 2.3. Mô hình hóa trạng thái động (Adaptive Modeling)
*   **Nhân xử lý Kalman Filter:** Thay thế các mô hình hồi quy OLS tĩnh bằng cơ chế học đệ quy (Recursive Learning). Hệ thống liên tục cập nhật trạng thái ẩn (Hedge Ratio và sai số chuẩn) thông qua chu kỳ Dự báo - Hiệu chỉnh (Predict - Update).
*   **Chất lượng phòng hộ:** Đạt tỷ lệ Hedge Quality trung bình 94.04%, giúp triệt tiêu rủi ro hệ thống (Beta) và duy trì lợi nhuận ổn định bất chấp xu hướng của thị trường chung.

---

## 3. Phương pháp luận và Kiểm chứng (Validation)

### 3.1. Khung tối ưu hóa tham số
*   **Walk-Forward Analysis:** Thực hiện phân tích tịnh tiến, chia tách dữ liệu Trong mẫu (In-Sample) và Ngoài mẫu (Out-of-Sample) nghiêm ngặt để đảm bảo tính khách quan và khả năng thực chiến của mô hình.
*   **Kiểm định độ bền (Robustness):** Áp dụng thuật toán Cliff Check để xác định các vùng tham số ổn định, loại bỏ hiện tượng quá khớp (Overfitting) vào dữ liệu nhiễu.

### 3.2. Kiểm định ý nghĩa thống kê
*   **Placebo Test:** Thực hiện giả lập trên 10.000 mẫu ngẫu nhiên để xác định mức ý nghĩa thống kê. Kết quả P-Value đạt 0.0000 khẳng định lợi nhuận đến từ thuật toán, không phải do yếu tố may mắn.
*   **Mô phỏng Monte Carlo:** Đánh giá rủi ro đuôi (Tail Risk) và xác suất sụt giảm tài sản thông qua việc giả lập các kịch bản thị trường biến động cực đoan trong tương lai.

---

## 4. Chỉ số hiệu suất (Kết quả Ngoài mẫu - OOS)

Các chỉ số được ghi nhận sau khi đã khấu trừ 0.1% chi phí giao dịch và trượt giá (Slippage) giả lập:

| Chỉ số | Giá trị | Mô tả |
| :--- | :--- | :--- |
| **Sharpe Ratio (Annualized)** | **1.57** | Hiệu suất sinh lời trên mỗi đơn vị rủi ro |
| **Portfolio Beta** | **0.008** | Mức độ tương quan với thị trường chung (Cận 0) |
| **Hedge Quality** | **94.04%** | Độ chính xác của mô hình thích nghi động |
| **Max Drawdown** | **24.0%** | Mức sụt giảm tài sản tối đa (Tại đòn bẩy 5.0x) |
| **Information Ratio** | **1.70** | Khả năng tạo ra lợi nhuận thặng dư (Alpha) |

---

## 5. Công nghệ và Công cụ sử dụng

*   **Ngôn ngữ lập trình:** Python 3.11+
*   **Tính toán hiệu năng cao:** Numba JIT (Biên dịch mã máy), Asyncio (Xử lý bất đồng bộ).
*   **Thống kê và Phân tích:** Statsmodels, Scipy, Pandas, NumPy.
*   **Kết nối sàn giao dịch:** Thư viện CCXT, Binance Futures API.
