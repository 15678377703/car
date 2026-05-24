"""
智能驾驶道路交通目标检测系统
基于 YOLOv8n 实现车辆、行人、交通标志检测
"""

import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO
import os
import argparse
import sys

# 全局模型变量
model = None

# COCO数据集类别（只保留道路相关）
ROAD_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus',
    7: 'truck', 9: 'traffic light', 11: 'stop sign', 14: 'bird',
    15: 'cat', 16: 'dog', 24: 'backpack', 26: 'handbag', 33: 'sports ball',
    39: 'tennis racket', 40: 'bottle', 41: 'wine glass', 42: 'cup',
    43: 'fork', 44: 'knife', 45: 'spoon', 46: 'bowl', 53: 'hot dog',
    54: 'pizza', 55: 'donut', 56: 'cake', 57: 'chair', 58: 'couch',
    59: 'potted plant', 60: 'bed', 61: 'dining table', 62: 'toilet',
    63: 'tv', 64: 'laptop', 65: 'mouse', 66: 'remote', 67: 'keyboard',
    68: 'cell phone', 72: 'sink', 73: 'refrigerator', 74: 'book',
    75: 'clock', 76: 'vase', 78: 'teddy bear'
}

def load_model():
    """加载YOLOv8n模型"""
    global model
    if model is None:
        print("正在加载 YOLOv8n 模型...")
        model = YOLO('yolov8n.pt')
        print("模型加载成功！")

def detect_objects(image):
    """对输入图像进行目标检测"""
    global model
    
    if image is None:
        error_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_img, "请先上传图片", (100, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return error_img, "错误：没有接收到图片，请重新上传"
    
    if model is None:
        load_model()
    
    try:
        results = model(image)
        result = results[0]
        annotated_image = result.plot()
        
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = ROAD_CLASSES.get(cls_id, f'class_{cls_id}')
                detections.append(f"{class_name}: {conf:.2%}")
        
        if detections:
            result_text = "检测到的目标：\n" + "-" * 30 + "\n"
            for i, det in enumerate(detections, 1):
                result_text += f"{i}. {det}\n"
            result_text += "-" * 30 + f"\n共检测到 {len(detections)} 个目标"
        else:
            result_text = "未检测到任何目标"
        
        return annotated_image, result_text
    
    except Exception as e:
        error_img = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(error_img, f"Error: {str(e)[:50]}", (10, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return error_img, f"检测出错：{str(e)}"

def run_detection_on_image(image_path, conf_threshold=0.5):
    """命令行模式：对单张图片进行检测"""
    load_model()
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图片 {image_path}")
        return False
    
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model(img_rgb)
    
    result_img = results[0].plot()
    result_img_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite("result.jpg", result_img_bgr)
    print(f"检测完成，结果已保存到 result.jpg")
    return True

def create_interface():
    """创建Gradio Web界面"""
    
    with gr.Blocks(title="智能驾驶目标检测系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🚗 智能驾驶目标检测系统
        ### 基于 YOLOv8n 深度学习模型
        """)
        
        with gr.Row():
            with gr.Column():
                input_image = gr.Image(label="📤 上传道路图片", type="numpy", height=400)
            
            with gr.Column():
                output_image = gr.Image(label="🔍 检测结果", type="numpy", height=400)
        
        result_text = gr.Textbox(label="📊 检测详情", lines=10)
        detect_btn = gr.Button("🎯 开始检测", variant="primary", size="lg")
        
        detect_btn.click(
            detect_objects,
            inputs=[input_image],
            outputs=[output_image, result_text]
        )
        
        gr.Markdown("""
        ### 📌 使用说明
        1. 上传道路场景图片
        2. 点击"开始检测"
        3. 查看检测结果
        """)
    
    return demo

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='交通目标检测系统')
    parser.add_argument('--image', type=str, help='输入图片路径')
    parser.add_argument('--conf', type=float, default=0.5, help='置信度阈值')
    return parser.parse_args()

def main():
    """主函数"""
    args = parse_args()
    
    if args.image:
        # 命令行模式
        print(f"处理图片: {args.image}")
        success = run_detection_on_image(args.image, args.conf)
        if success:
            print("检测成功！结果保存在 result.jpg")
        else:
            print("检测失败！")
        return
    
    # Web界面模式
    print("=" * 50)
    print("智能驾驶道路交通目标检测系统")
    print("=" * 50)
    
    load_model()
    
    print("\n启动Web界面...")
    demo = create_interface()
    
    print("\n" + "=" * 50)
    print("✓ 系统启动成功！")
    print("请在浏览器中打开: http://localhost:7860")
    print("=" * 50)
    
    demo.launch(server_port=7860, share=False)

if __name__ == "__main__":
    main()