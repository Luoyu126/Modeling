# 导入数据
import pandas as pd
import numpy as np

df = pd.read_excel(r"data\1.xlsx")
sigma = df["波数 (cm-1)"].values
R = df["反射率 (%)"].values

# 提取极值点
from scipy.signal import find_peaks, savgol_filter

R_smooth = savgol_filter(R, window_length=15, polyorder=3)
extreme_points = []
peaks = find_peaks(R_smooth, prominence=0.3)[0].tolist()
valleys = find_peaks(-R_smooth, prominence=0.3)[0].tolist()
extreme_points.extend(peaks)
extreme_points.extend(valleys)
extreme_points.sort()
# print(len(extreme_points))
# print(extreme_points)


import matplotlib.pyplot as plt

plt.plot(sigma, R_smooth)
plt.scatter(
    sigma[extreme_points],
    R_smooth[extreme_points],
    color="red",
    marker="o",
    label="Extreme Points",
)
plt.legend()
# plt.show()


phases = [
    extreme_points[i] - extreme_points[i - 1] for i in range(1, len(extreme_points))
]
phases * 100  # 转化为国际单位制
[print(phase) for phase in phases]
cos = np.sqrt(1 - (np.sin(np.deg2rad(10)) / 2.55) ** 2)
d_list = [1.0 / (4 * 2.55 * cos * phase) for phase in phases]
d = np.mean(d_list)
print(d)


plt.close()
x = np.arange(1, 38)
plt.plot(x, extreme_points)
plt.show()

# 拟合函数x-extreme_points关系
x = np.arange(1, 38)
y = np.array(extreme_points)  # 将extreme_points（list）转换为numpy数组
# 绘制原始数据点
plt.scatter(x, y, color="purple", label="Extreme Points")


# 一次函数拟合（线性回归）
# 使用np.polyfit进行拟合，参数3表示拟合的多项式阶数
linear_coeffs = np.polyfit(x, y, 1)  # 这里得到的是线性回归的系数，即斜率和截距
# 创建多项式函数
linear_func = np.poly1d(linear_coeffs)  # 这里是根据线性回归的系数创建的多项式函数
# 绘制拟合曲线
x_fit = np.linspace(x.min(), x.max(), 100)
plt.plot(
    x_fit,
    linear_func(x_fit),
    "r-",
    label=f"Linear Fit: y = {linear_coeffs[0]:.2f}x + {linear_coeffs[1]:.2f}",
)

# 二次函数拟合
quadratic_coeffs = np.polyfit(x, y, 2)
quadratic_func = np.poly1d(quadratic_coeffs)
plt.plot(
    x_fit,
    quadratic_func(x_fit),
    "g-",
    label=f"Quadratic Fit: y = {quadratic_coeffs[0]:.2f}x² + {quadratic_coeffs[1]:.2f}x + {quadratic_coeffs[2]:.2f}",
)
# 这里的label参数用于在图例中显示拟合曲线的名称


# 四次函数拟合
quartic_coeffs = np.polyfit(x, y, 4)
quartic_func = np.poly1d(quartic_coeffs)
plt.plot(
    x_fit,
    quartic_func(x_fit),
    "y-",
    label=f"Quartic Fit: y = {quartic_coeffs[0]:.4f}x⁴ + {quartic_coeffs[1]:.4f}x³ + {quartic_coeffs[2]:.4f}x² + {quartic_coeffs[3]:.4f}x + {quartic_coeffs[4]:.4f}",
)

plt.legend()  # 添加图例(这里的图例是根据label参数自动生成的)
plt.xlabel("Index")
plt.ylabel("Extreme Point Position")
plt.title("Fitting Extreme Points with Linear and Quadratic Functions")
plt.grid(True)  # 添加网格
plt.savefig(
    "extreme_points.png"
)  # 需要放在plt.show()之前，因为在show之后会自动清空figure
plt.show()


# 打印拟合结果和误差评估
print("\n线性拟合结果:")
print(f"方程: y = {linear_coeffs[0]:.4f}x + {linear_coeffs[1]:.4f}")
# 计算R平方值
y_pred = linear_func(x)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r_squared = 1 - (ss_res / ss_tot)
print(f"R平方值: {r_squared:.4f}")

print("\n二次函数拟合结果:")
print(
    f"方程: y = {quadratic_coeffs[0]:.4f}x² + {quadratic_coeffs[1]:.4f}x + {quadratic_coeffs[2]:.4f}"
)
# 计算R平方值
y_pred = quadratic_func(x)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r_squared = 1 - (ss_res / ss_tot)
print(f"R平方值: {r_squared:.4f}")

print("\n四次函数拟合结果:")
print(
    f"方程: y = {quartic_coeffs[0]:.4f}x⁴ + {quartic_coeffs[1]:.4f}x³ + {quartic_coeffs[2]:.4f}x² + {quartic_coeffs[3]:.4f}x + {quartic_coeffs[4]:.4f}"
)
# 计算R平方值
y_pred = quartic_func(x)
ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r_squared = 1 - (ss_res / ss_tot)
print(f"R平方值: {r_squared:.4f}")
