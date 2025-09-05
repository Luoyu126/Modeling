# 导入数据
import numpy as np
import pandas as pd

df = pd.read_excel(r"data\1.xlsx")

sigma = df["波数 (cm-1)"].values
R = df["反射率 (%)"].values / 100.0


# 定义拟合函数
C1_fix = 1e-5
C2_fix = 5e-6


def n_sellmeier(sigma, B1, B2):
    lam = 1.0 / sigma
    lam2 = lam**2
    return np.sqrt(1 + B1 * lam2 / (lam2 - C1_fix) + B2 * lam2 / (lam2 - C2_fix))


def n_guess(sigma, a, b, c):
    return a * sigma**2 + b * sigma + c


def R_sellmeier(sigma, A, B, B1, B2, d):
    n = n_sellmeier(sigma, B1, B2)
    cos = np.cos(np.deg2rad(10))
    return A + B * np.cos(4 * np.pi * n * cos * sigma * d)


# 拟合数据
from scipy.optimize import curve_fit

popt, pcov = curve_fit(R_sellmeier, sigma, R, p0=[0, 0, 0, 0, 0])

# 数据参数检验
perr = np.sqrt(np.diag(pcov))  # 通过协方差矩阵计算标准差
rel_err = perr / np.abs(popt)  # 相对误差
for name, val, err, rel_err in zip(
    ["A", "B", "B1", "B2", "d"], popt.tolist(), perr, rel_err
):
    print(f"{name:2s}: {val} ± {err}  (rel={rel_err:.1%})")
