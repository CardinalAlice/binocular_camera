#!/usr/bin/env python3
"""
极简版3D可视化脚本 - 90Hz实时优化版
Y轴和Z轴数据坐标已交换
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import deque
import select
import time
import threading

def main():
    # 初始化数据存储
    max_points = 300  # 减少点数以提高性能
    x_data = deque(maxlen=max_points)
    y_data = deque(maxlen=max_points)
    z_data = deque(maxlen=max_points)

    # 存储最新数据
    latest_data = [0, 0, 0]
    data_ready = False

    # 设置图形
    plt.ion()
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 初始空图形
    scatter = ax.scatter([], [], [], c='blue', s=15, alpha=0.8)

    # 设置坐标轴
    ax.set_xlabel('X')
    ax.set_ylabel('Z')  # 注意：Y轴标签改为Z
    ax.set_zlabel('Y')  # 注意：Z轴标签改为Y

    ax.set_title('Real-time 3D Visualization (90Hz) - Y/Z Swapped')

    # 调整坐标轴范围以匹配交换后的数据
    ax.set_xlim([-10000, 10000])
    ax.set_ylim([0, 20000])     # Y轴改为原来的Z轴范围
    ax.set_zlim([-5000, 5000])  # Z轴改为原来的Y轴范围

    # 添加网格
    ax.grid(True, alpha=0.2)

    # 性能计数器
    fps_counter = deque(maxlen=30)
    last_time = time.time()
    points_received = 0

    # 数据接收线程
    def receive_data():
        nonlocal latest_data, data_ready, points_received

        while True:
            try:
                # 检查是否有数据可读
                if select.select([sys.stdin], [], [], 0.01)[0]:
                    line = sys.stdin.readline()
                    if not line:
                        break

                    line = line.strip()

                    if line == "STOP":
                        break

                    try:
                        parts = line.split()
                        if len(parts) >= 3:
                            # 交换Y和Z坐标：输入(x, y, z) -> 存储(x, z, y)
                            x = float(parts[0])
                            y = float(parts[1])  # 这是原来的Y
                            z = float(parts[2])  # 这是原来的Z

                            # 交换Y和Z
                            latest_data = [x, z, y]  # 存储为(x, z, y)
                            data_ready = True
                            points_received += 1
                    except:
                        continue
                else:
                    # 没有数据时短暂休眠
                    time.sleep(0.001)

            except Exception as e:
                print(f"接收数据错误: {e}")
                break

    # 启动数据接收线程
    receiver = threading.Thread(target=receive_data, daemon=True)
    receiver.start()

    # print("3D Visualizer started (Y/Z axes swapped)")
    # print("输入格式: X Y Z -> 显示: X Z Y")
    # print("Waiting for data... (send 'STOP' to exit)")
    # print(f"Buffer size: {max_points} points")

    # 主更新循环
    try:
        update_count = 0
        last_stats_time = time.time()

        while True:
            # 检查接收线程是否还在运行
            if not receiver.is_alive():
                # print("数据接收线程已停止")
                break

            # 检查是否有新数据
            if data_ready:
                x, y, z = latest_data  # 注意：这里的y实际是原来的z，z实际是原来的y

                # 添加新数据（已交换）
                x_data.append(x)
                y_data.append(y)  # 这是原来的Z
                z_data.append(z)  # 这是原来的Y

                # 更新图形数据
                scatter._offsets3d = (list(x_data), list(y_data), list(z_data))

                # 重置标志
                data_ready = False

                # 计算FPS
                current_time = time.time()
                fps_counter.append(1.0 / (current_time - last_time))
                last_time = current_time

                # 定期更新标题显示状态
                update_count += 1
                if update_count % 30 == 0:
                    avg_fps = sum(fps_counter) / len(fps_counter) if fps_counter else 0
                    ax.set_title(f'Real-time 3D Visualization - FPS: {avg_fps:.1f}, Points: {len(x_data)}/{max_points}')

                    # 定期打印状态
                    if current_time - last_stats_time > 2.0:
                        print(f"Points: {points_received} received, {len(x_data)} displayed, FPS: {avg_fps:.1f}")
                        last_stats_time = current_time

                # 部分重绘
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
            else:
                # 没有新数据时短暂休眠
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n用户中断")
    except Exception as e:
        print(f"更新循环错误: {e}")

    # 清理
    plt.close()
    # print(f"\n最终统计:")
    # print(f"总接收点数: {points_received}")
    # print(f"最终显示点数: {len(x_data)}")
    # print("可视化结束")

if __name__ == "__main__":
    main()