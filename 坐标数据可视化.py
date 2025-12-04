import re
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # 或者 'TkAgg'、'WebAgg' 等交互式后端
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D

def plot_xyz_3d(arr):
    """
    arr: numpy 数组 (N,3)，每列为 x, y, z
    """
    x = arr[:, 0]
    y = arr[:, 1]
    z = arr[:, 2]

    fig = plt.figure(figsize=(8,6))
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(x, z, y, color='blue', linewidth=2, label="Trajectory")
    ax.scatter(x[0], z[0], y[0], color='green', s=80, label="Start")
    ax.scatter(x[-1], z[-1], y[-1], color='red', s=80, label="End")

    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")

    ax.set_title("3D Trajectory Plot")
    ax.legend()
    ax.grid(True)

    # 统一坐标轴尺度
    # 获取所有坐标的最小值和最大值
    all_coords = np.concatenate([x, y, z])
    # min_val = np.min(all_coords)
    max_val = np.max(all_coords)

    # 设置相同的坐标轴范围
    ax.set_xlim([-max_val, max_val])
    ax.set_ylim([-max_val, max_val])
    ax.set_zlim([-max_val, max_val])

    # 设置相同的刻度间隔
    ax.set_aspect('auto')  # 保持自动比例，但范围相同

    # 设置相同的刻度标签
    ticks = np.linspace(-max_val, max_val, 5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(ticks)
    # 视角
    ax.view_init(elev=25, azim=-60)

    plt.tight_layout()
    plt.show()

def load_xyz_from_txt(path):
    data = []

    # 正则：匹配  |x| 数字   |y| 数字   |z| 数字
    pattern = re.compile(
        r"\|x\|\s*([-+]?\d*\.?\d+)\s*"
        r"\|y\|\s*([-+]?\d*\.?\d+)\s*"
        r"\|z\|\s*([-+]?\d*\.?\d+)"
    )

    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                x, y, z = match.groups()
                data.append([float(x), float(y), float(z)])

    return np.array(data, dtype=np.float32)

def plot_xyz_by_index(arr):
    """
    arr: numpy 数组 (N,3)，每列依次为 x, y, z
    """

    N = arr.shape[0]
    idx = np.arange(N)

    plt.figure(figsize=(10,6))
    plt.plot(idx, arr[:,0], label='X', linewidth=1.5)
    plt.plot(idx, arr[:,1], label='Y', linewidth=1.5)
    plt.plot(idx, arr[:,2], label='Z', linewidth=1.5)

    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.title("XYZ Values Over Index")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
# ---------- 使用 ----------
path = "/home/jiange/桌面/Action/明真哥的实验品/binocular_camera/binocular_camera/build/record/yolo_ball/2025-12-04 18-56 ball_yolo_ball.txt"
arr = load_xyz_from_txt(path)
print("读取到行数:", arr.shape[0])
plot_xyz_3d(arr)
print(arr[:])