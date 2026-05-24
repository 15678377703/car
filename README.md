# 道路交通目标检测系统

这是一个基于YOLOv8 nano的道路交通目标检测系统，可以检测车辆、行人、交通标志等目标。

## 功能特点
- 使用YOLOv8n轻量级模型
- 支持图片上传检测
- 输出检测结果（带框、标签、置信度）
- Gradio网页界面，易于使用
- 命令行模式支持

## 依赖安装

```bash
pip install -r requirements.txt
```

## 运行方式

### 方式一：网页界面（推荐）

```bash
python traffic_detection.py
```

运行后，在浏览器中打开 `http://localhost:7860` 即可使用。

### 方式二：命令行模式

```bash
python traffic_detection.py --image 图片路径 --conf 置信度
```

示例：
```bash
python traffic_detection.py --image test.jpg --conf 0.5
```

## 使用说明

1. 确保已安装所有依赖
2. 运行程序
3. 上传图片或使用示例图片
4. 调整置信度阈值（可选）
5. 点击"开始检测"
6. 查看检测结果（图片显示框和标签，文本框显示详细结果）

## 检测目标
系统可以检测以下交通相关目标：
- 行人 (person)
- 汽车 (car)
- 公交车 (bus)
- 卡车 (truck)
- 摩托车 (motorcycle)
- 自行车 (bicycle)
- 停止标志 (stop sign)
- 交通灯 (traffic light)
- 交通标志 (traffic sign)
- 消防栓 (fire hydrant)

## 示例测试
程序会自动创建两个示例图片：
- road_scene.jpg: 简单道路场景
- traffic_scene.jpg: 交通场景

## 注意事项
- 首次运行时会自动下载YOLOv8n模型
- 检测结果会保存在当前目录的result.jpg文件中
- 置信度阈值越高，检测结果越准确但检测到的目标越少