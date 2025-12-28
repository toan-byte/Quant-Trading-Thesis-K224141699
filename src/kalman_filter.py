import numpy as np
import pandas as pd

class KalmanFilterReg:
    """
    Online Kalman Filter để ước lượng Hedge Ratio (Beta) động.
    State Space Model:
        State (Beta):   beta_t = beta_{t-1} + omega_t  (Random Walk)
        Measurement:    y_t    = alpha_t + beta_t * x_t + epsilon_t
    """
    def __init__(self, delta=1e-3, R=1e-3, eps=1e-12, init_beta=None, init_alpha=0.0):
        # Tham số Tuning
        self.delta = delta      # Process Noise: Beta thay đổi nhanh (cao) hay chậm (thấp)
        self.R = R              # Measurement Noise: Độ nhiễu thị trường
        self.eps = eps          # Small epsilon for division safety

        # System Matrices
        # Q là Process Noise Covariance. 
        # Với mô hình Random Walk, Q tỷ lệ với delta.
        self.Q = (self.delta / (1 - self.delta)) * np.eye(2)
        
        # State Initialization config
        self.init_beta = init_beta
        self.init_alpha = init_alpha
        
        # State variables
        self.state_mean = np.zeros(2) # [intercept, slope]
        self.state_cov = np.zeros((2, 2))
        self.initialized = False

    def initialize_state(self, x_first, y_first):
        """
        Khởi tạo thông minh hơn:
        Nếu người dùng không cung cấp init_beta, ta dùng quan sát đầu tiên để ước lượng sơ bộ.
        """
        if self.init_beta is not None:
            beta = self.init_beta
            alpha = self.init_alpha
        else:
            # Heuristic: Giả sử ban đầu y ~ beta * x. 
            # Nếu x=0 (hiếm), fallback về 0.
            beta = y_first / (x_first + 1e-9) if abs(x_first) > 1e-6 else 1.0
            alpha = 0.0 # Bắt đầu với alpha = 0 là an toàn
            
        self.state_mean = np.array([alpha, beta])
        # Covariance khởi tạo lớn thể hiện sự "không chắc chắn" ban đầu
        self.state_cov = 10.0 * np.eye(2) 
        self.initialized = True

    def update(self, x, y):
        """
        Bước cập nhật đơn lẻ (dùng cho Live Trading).
        """
        if not self.initialized:
            self.initialize_state(x, y)

        # 1. PREDICTION STEP (Time Update)
        # Random Walk: Trạng thái dự báo = Trạng thái cũ
        state_mean_pri = self.state_mean
        state_cov_pri = self.state_cov + self.Q

        # 2. MEASUREMENT STEP (Observation Update)
        # H = [1, x] -> Observation Matrix
        H = np.array([1.0, x])
        
        # y_hat = H . state
        y_hat = H @ state_mean_pri
        error = y - y_hat # Innovation (Spread)

        # Innovation Covariance: S = H P H.T + R
        S = (H @ state_cov_pri @ H.T) + self.R
        
        # Kalman Gain: K = P H.T / S
        # Dùng 1/S vì S là scalar trong trường hợp Univariate Regression
        K = state_cov_pri @ H.T / (S + self.eps)

        # Update State
        self.state_mean = state_mean_pri + K * error
        
        # Update Covariance: P = (I - KH)P
        # Dùng công thức dạng Joseph hoặc đơn giản hơn là ép đối xứng để ổn định số học
        self.state_cov = (np.eye(2) - np.outer(K, H)) @ state_cov_pri
        
        # Fix Numerical Instability: Force Symmetry
        # P = (P + P.T) / 2
        self.state_cov = 0.5 * (self.state_cov + self.state_cov.T)

        # Return: Alpha, Beta, Spread (Error), Variance of Spread (S)
        return self.state_mean[0], self.state_mean[1], error, S

    def process_history(self, series_y, series_x):
        """
        Chạy Backtest trên toàn bộ lịch sử (Vectorized-style loop).
        Input: Pandas Series hoặc Numpy Array.
        """
        # 1. Data Guard
        # Chuyển về Numpy và drop NaN/Inf
        Y = np.asarray(series_y)
        X = np.asarray(series_x)
        
        # Kiểm tra độ dài
        if len(Y) != len(X):
            raise ValueError(f"Length mismatch: Y({len(Y)}) vs X({len(X)})")
            
        # Kiểm tra NaN (Nếu có NaN, Kalman sẽ crash hoặc sai lệch)
        # Trong Production, ta nên fill trước đó. Ở đây ta raise error để biết.
        if np.isnan(Y).any() or np.isnan(X).any():
             raise ValueError("Input data contains NaN. Please clean data before Kalman Filter.")

        n = len(Y)
        
        # Pre-allocate arrays (Tốc độ nhanh hơn append list)
        alphas = np.zeros(n)
        betas = np.zeros(n)
        spreads = np.zeros(n)
        variances = np.zeros(n) # Lưu thêm phương sai của spread để tính Z-Score chuẩn hơn
        
        # Reset filter
        self.initialized = False
        
        # 2. Main Loop
        # Đây là đoạn có thể dùng Numba để tăng tốc (nếu n > 1 triệu)
        # Với n ~ 40k (1h candle 4 năm), python loop mất khoảng 0.1-0.2s -> OK
        for i in range(n):
            a, b, e, s = self.update(X[i], Y[i])
            alphas[i] = a
            betas[i] = b
            spreads[i] = e
            variances[i] = s
            
        # 3. Output DataFrame
        res_df = pd.DataFrame({
            'alpha': alphas,
            'beta': betas,
            'spread': spreads,
            'spread_std': np.maximum(variances, 0) # Dynamic Std
        })
        
        if isinstance(series_y, (pd.Series, pd.DataFrame)):
            res_df.index = series_y.index
            
        return res_df