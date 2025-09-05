# 导入数据 ✔
import numpy as np
import pandas as pd

df = pd.read_excel(r"data\1.xlsx")
sigma = df["波数 (cm-1)"].values
R = df["反射率 (%)"].values / 100.0

# 打乱数据 ✔
np.random.seed(42)  # 设置随机种子，确保结果可复现
indices = np.random.permutation(len(sigma))  # 生成随机索引
sigma = sigma[indices]  # 打乱波数
R = R[indices]  # 对应打乱反射率


# 定义拟合函数
w_l = 966.4  # cm-1
w_t = 797  # cm-1
e_oo = 6.78


# n1：复数
def n1(w, r_l1, r_t1, r_p1, w_p1):
    fra1 = (w_l**2 - w**2 + r_l1 * 1j* w) / (w_t**2 - w**2 + r_t1 * 1j* w)
    fra2 = (w_p1**2) / (w * (w + r_p1 * 1j))
    return np.sqrt(e_oo * (fra1 - fra2))  # 这里np.sqrt()函数可以返回复数的平方根


#  r_01：复数
def r_01(w, r_l1, r_t1, r_p1, w_p1):
    n1_val = n1(w, r_l1, r_t1, r_p1, w_p1)
    #print("n1_val:", ", ".join(f"{x:.6f}" for x in np.real(n1_val)))  # 打印n1_val的实部
    cos_t = np.sqrt(1 - (np.sin(np.deg2rad(10)) / np.real(n1_val)) ** 2)
    cos_i = np.cos(np.deg2rad(10))
    return (cos_i - n1_val * cos_t) / (cos_i + n1_val * cos_t)


# n2：复数
def n2(w, r_l2, r_t2, r_p2, w_p2):
    fra1 = (w_l**2 - w**2 + r_l2 * 1j* w) / (w_t**2 - w**2 + r_t2 * 1j* w)
    fra2 = (w_p2**2) / (w * (w + r_p2 * 1j))
    return np.sqrt(e_oo * (fra1 - fra2))  # 这里np.sqrt()函数可以返回复数的平方根


# r_12：复数
def r_12(w, r_l1, r_t1, r_p1, w_p1, r_l2, r_t2, r_p2, w_p2):
    n1_val = n1(w, r_l1, r_t1, r_p1, w_p1)  # n1函数的返回值是复数
    n2_val = n2(w, r_l2, r_t2, r_p2, w_p2)  # n2函数的返回值是复数

    #print("n1_val:", ", ".join(f"{x:.6f}" for x in np.real(n1_val)))
    #print("n2_val:", ", ".join(f"{x:.6f}" for x in np.real(n2_val)))

    cos_t = np.sqrt(1 - (np.sin(np.deg2rad(10)) / np.real(n1_val)) ** 2)
    cos_s = np.sqrt(1 - (np.sin(np.deg2rad(10)) / np.real(n2_val)) ** 2)
    return (n1_val * cos_t - n2_val * cos_s) / (n1_val * cos_t + n2_val * cos_s)


def delta(log_d, w, r_l1, r_t1, r_p1, w_p1):
    n1_val = n1(w, r_l1, r_t1, r_p1, w_p1)
    cos_t = np.sqrt(1 - (np.sin(np.deg2rad(10)) / n1_val) ** 2)
    result = 4 * np.pi * n1_val * (10**log_d) * cos_t * w

    if np.any(np.isinf(result)):
        raise ValueError(
            f"delta数值过大：d={10**log_d}, w的范围=[{w.min()}, {w.max()}]"
        )
    else:
        return result


def r(w, r_l1, r_t1, r_p1, w_p1, r_l2, r_t2, r_p2, w_p2, log_d):
    r_01_val = r_01(w, r_l1, r_t1, r_p1, w_p1)
    r_12_val = r_12(w, r_l1, r_t1, r_p1, w_p1, r_l2, r_t2, r_p2, w_p2)
    delta_val = delta(log_d, w, r_l1, r_t1, r_p1, w_p1)
    result = r_01_val + (1 - r_01_val**2) * r_12_val * np.exp(-1j * delta_val)
    fin_result = np.abs(result) ** 2
    # 检查数值溢出
    if np.any(np.isinf(fin_result)):
        raise ValueError(f"r数值过大：d={10**log_d}, w的范围=[{w.min()}, {w.max()}]")
    else:
        return fin_result


# 拟合数据
from scipy.optimize import differential_evolution, least_squares


# 残差函数,衡量拟合的好坏
def batch_residuals(params, w, R_meas, batch_size=500):
    """将原来数据分成不同批次，每个批次计算残差，再求平均"""
    n_points = len(w)  # 一共多少个数据点
    n_batches = (n_points + batch_size - 1) // batch_size  # 一共分成多少个批次
    total_loss = 0

    for i in range(n_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, n_points)

        batch_w = w[start:end]
        batch_R = R_meas[start:end]

        result = r(batch_w, *params)  # *params表示把params这个list拆开，变成多个参数
        valid_mask = (result >= 0) & (result <= 1)
        valid_result = result[valid_mask]
        valid_batch_R = batch_R[valid_mask]
        batch_loss = np.mean(
            (valid_result - valid_batch_R) ** 2
        )  # 通过sum把列向量变成标量

        if np.any(np.isinf(batch_loss)):
            raise ValueError(f"batch_loss数值过大")
        total_loss += batch_loss

    return total_loss / n_batches


bounds = [
    (4, 6),  # r_l1
    (0.5, 2.5),  # r_t1
    (90, 550.0),  # r_p1
    (95, 555),  # w_p1
    (4, 6),  # r_l2
    (0.5, 2.5),  # r_t2
    (90, 550),  # r_p2
    (95, 555),  # w_p2
    (-4, -2),  # log_d 把数据都放到同一个数量级更好处理一些
]

# 差分进化全局搜索（并行）
result_de = differential_evolution(
    lambda para: batch_residuals(
        para, sigma, R, 500
    ),  # lambda函数相当于匿名表达式，x是自变量，lambda后面的表达式是函数返回值
    # 这个差分优化的目的就是让上面这个目标函数的值取到最小
    bounds=bounds,
    polish=False,
    maxiter=300,
    popsize=15,  # popsize相当于种群大小（候选解的个数），maxiter相当于迭代次数，每一次迭代都是通过变异、交叉、选择产生新一代种群
)

para0 = result_de.x  # 全局最优解作为初值

# 局部精炼（有界 least_squares）
res_ls = least_squares(
    lambda para: batch_residuals(para, sigma, R, 500),
    x0=para0,
    bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
    method="trf",  # Trust Region Reflective算法
    max_nfev=2000,
    xtol=1e-10,
    ftol=1e-10,
    gtol=1e-8,
)

print(res_ls.x)

# 可视化结果
from matplotlib import pyplot as plt

R_fit = r(sigma, *res_ls.x)
plt.scatter(sigma, R_fit, label="fit", c="red")
# plt.scatter(sigma, R, label='data',c="blue")
plt.legend()
plt.show()
