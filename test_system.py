#!/usr/bin/env python3
"""
测试脚本 - 验证交通检测系统是否正常工作
"""

import cv2
import numpy as np
import os

def create_test_image():
    """创建一个测试图片"""
    # 创建图片
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[:] = [200, 200, 200]  # 浅灰色背景

    # 添加一些道路
    cv2.rectangle(img, (0, 400), (800, 600), [100, 100, 100], -1)  # 灰色道路

    # 添加车辆
    # 汽车1
    cv2.rectangle(img, (100, 320), (250, 390), [255, 0, 0], -1)  # 蓝色汽车
    cv2.rectangle(img, (120, 300), (230, 320), [255, 0, 0], -1)  # 车顶

    # 汽车2
    cv2.rectangle(img, (350, 330), (500, 400), [0, 255, 0], -1)  # 绿色汽车
    cv2.rectangle(img, (370, 310), (480, 330), [0, 255, 0], -1)  # 车顶

    # 添加行人
    cv2.circle(img, (600, 350), 25, [255, 165, 0], -1)  # 橙色圆形
    cv2.rectangle(img, (590, 375), (610, 420), [255, 165, 0], -1)  # 身体

    # 添加交通灯
    cv2.rectangle(img, (700, 200), (750, 400), [0, 0, 0], -1)  # 黑色灯杆
    cv2.circle(img, (725, 250), 20, [255, 0, 0], -1)  # 红灯
    cv2.circle(img, (725, 300), 20, [255, 255, 0], -1)  # 黄灯
    cv2.circle(img, (725, 350), 20, [0, 255, 0], -1)  # 绿灯

    # 添加停止标志
    cv2.rectangle(img, (50, 150), (120, 220), [255, 0, 0], -1)  # 红色背景
    cv2.putText(img, "STOP", (60, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # 保存图片
    test_img_path = "test_sample.jpg"
    cv2.imwrite(test_img_path, img)
    print(f"测试图片已保存: {test_img_path}")

    return test_img_path

def test_command_line():
    """测试命令行模式"""
    print("\n=== 测试命令行模式 ===")

    # 创建测试图片
    test_img_path = create_test_image()

    # 运行检测
    os.system(f"python traffic_detection.py --image {test_img_path} --conf 0.5")

    # 检查结果文件
    if os.path.exists("result.jpg"):
        print("✓ 检测成功，result.jpg 已生成")

        # 读取并显示图片大小（验证图片不为空）
        img = cv2.imread("result.jpg")
        if img is not None:
            print(f"✓ 结果图片尺寸: {img.shape}")
        else:
            print("✗ 结果图片读取失败")
    else:
        print("✗ 检测失败，result.jpg 未生成")

def check_dependencies():
    """检查依赖是否安装"""
    print("\n=== 检查依赖 ===")

    dependencies = [
        ('cv2', 'opencv-python'),
        ('torch', 'torch'),
        ('numpy', 'numpy'),
        ('gradio', 'gradio'),
    ]

    for module_name, package_name in dependencies:
        try:
            __import__(module_name)
            print(f"✓ {module_name} 已安装")
        except ImportError:
            print(f"✗ {module_name} 未安装，请运行: pip install {package_name}")

def main():
    """主函数"""
    print("道路交通目标检测系统 - 测试脚本")
    print("=" * 40)

    # 检查依赖
    check_dependencies()

    # 创建示例图片目录
    os.makedirs("sample_images", exist_ok=True)

    # 测试命令行模式
    test_command_line()

    print("\n=== 测试完成 ===")
    print("如果测试成功，你可以运行以下命令启动Web界面：")
    print("python traffic_detection.py")
    print("然后在浏览器中打开 http://localhost:7860")

if __name__ == "__main__":
    main()