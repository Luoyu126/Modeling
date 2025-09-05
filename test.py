import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from scipy.signal import find_peaks


# -------------------------------------------------
# 1. 读入数据（波数 σ，单位 cm⁻¹；反射率 R，单位 %）
# -------------------------------------------------
df = pd.read_excel(r"data\1.xlsx")
sigma_cm = df["波数 (cm-1)"].values  # 注意：这是波数 σ，不是波长 λ
R_perc = df["反射率 (%)"].values
R = R_perc / 100.0  # 转为小数方便计算

# -------------------------------------------------
# 2. 提取极值点
# -------------------------------------------------
idx_max = find_peaks(R, prominence=0.3)[0].tolist()
idx_min = signal.argrelextrema(R, np.less)[0]
print(f"极值点数量：{len(idx_max)} + {len(idx_min)} = {len(idx_max) + len(idx_min)}")

sigma_max = sigma_cm[idx_max]
R_max = R[idx_max]
sigma_min = sigma_cm[idx_min]
R_min = R[idx_min]

# -------------------------------------------------
# 3. 包络线插值（Pchip，防止过冲负值）
# -------------------------------------------------
f_max = PchipInterpolator(sigma_max, R_max, extrapolate=True)
f_min = PchipInterpolator(sigma_min, R_min, extrapolate=True)

R_max_env = f_max(sigma_cm)
R_min_env = f_min(sigma_cm)

# -------------------------------------------------
# 4. 计算 R1、R2
# -------------------------------------------------
sqrt_R1 = (np.sqrt(R_max_env) + np.sqrt(R_min_env)) / 2
sqrt_R2 = (np.sqrt(R_max_env) - np.sqrt(R_min_env)) / 2

# -------------------------------------------------
# 5. 计算 n(σ)
# -------------------------------------------------
theta_deg = 10.0
theta = np.radians(theta_deg)

A = np.cos(theta) * (1 - sqrt_R1) / (1 + sqrt_R1)
n_lambda = np.sqrt(A**2 + np.sin(theta) ** 2)  # 虽然变量名叫 n_lambda，但对应每个 σ

# -------------------------------------------------
# 6. 计算 n_s
# -------------------------------------------------
theta_prime = np.arcsin(np.sin(theta) / n_lambda)
cos_theta_prime = np.sqrt(1 - (np.sin(theta) / n_lambda) ** 2)

B = n_lambda * cos_theta_prime * (1 - sqrt_R2) / (1 + sqrt_R2)
n_s_lambda = np.sqrt(B**2 + np.sin(theta) ** 2)
n_s = np.mean(n_s_lambda)

# -------------------------------------------------
# 7. 估算厚度 d
#    7.1 合并极值点并按波数排序
# -------------------------------------------------
extrema_sigma = np.concatenate([sigma_max, sigma_min])
extrema_type = np.concatenate(
    [np.ones_like(sigma_max), -np.ones_like(sigma_min)]
)  # 1:max, -1:min

sort_idx = np.argsort(extrema_sigma)
extrema_sigma = extrema_sigma[sort_idx]
extrema_type = extrema_type[sort_idx]

# 7.2 插值得到极值点处的 n、cosθ′
n_ext = np.interp(extrema_sigma, sigma_cm, n_lambda)
theta_p_ext = np.arcsin(np.sin(theta) / n_ext)
cos_tp_ext = np.sqrt(1 - (np.sin(theta) / n_ext) ** 2)

# 7.3 计算 g_i = 2 n cosθ′ σ  (单位 cm⁻¹)
g_i = 2 * n_ext * cos_tp_ext * extrema_sigma

# 7.4 只取 Δg > 0 的相邻点对估算 d
d_vals = []
for i in range(len(g_i) - 1):
    dg = g_i[i + 1] - g_i[i]
    if dg > 0:
        d_vals.append(0.5 / dg)  # 单位 cm

if len(d_vals) == 0:
    raise RuntimeError("未找到合理的相邻极值点对，无法估算厚度")

d_est_cm = np.mean(d_vals)
d_est_m = d_est_cm * 1e-2  # 转为米


# 7.5 可选：优化 refine
def error(d, g):
    m = g * d
    return np.sum((m - np.round(m * 2) / 2) ** 2)


res = minimize(error, x0=d_est_cm, args=(g_i,))
d_opt_cm = res.x[0]
d_opt_m = d_opt_cm * 1e-2

# -------------------------------------------------
# 8. 输出结果
# -------------------------------------------------
print(f"初步估算厚度 d: {d_est_m} m")
print(f"优化后厚度 d:   {d_opt_m} m")
print(f"基底平均折射率 n_s: {n_s:.3f}")
