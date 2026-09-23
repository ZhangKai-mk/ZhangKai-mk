import os
import torch.nn as nn
from ultralytics.nn.modules import Conv

# ========== 全局把SiLU替换成ReLU，必须放在import YOLO之前 ==========
Conv.default_act = nn.ReLU(inplace=True)

from ultralytics import YOLO

# 1. 用yaml搭建修改后全ReLU的yolov8n‑pose模型（随机初始化权重，从头训练）
model = YOLO("/home/eden/ShiXun/mkyolo/ultralytics-main/ultralytics/cfg/models/v8/yolov8n.yaml")

# ========== 【必开】校验激活是否修改成功，pose模型适配版 ==========
print("="*40)
print("激活函数校验")
print(f"1. Conv.default_act: {Conv.default_act}")
print(f"2. Backbone第0层卷积act: {model.model.model[0].act}")
print(f"3. C2f内部cv1卷积act: {model.model.model[2].cv1.act}")
# pose头最后一层是Pose模块，不要访问cv2（那是Detect检测头的属性，会报错）
print("✅ 校验完成，如果上面输出都是ReLU(inplace=True)，代表修改成功")
print("="*40)


model.save("/home/eden/ShiXun/project1-1/ai-service/change/yolov8n_relu.pt")






# # ========== 2. 姿态模型数据集选择 ==========
# '''
# 方案A：COCO‑pose（官方标准人体关键点数据集，首选）
# ultralytics内置配置文件：coco‑pose.yaml
# 路径：ultralytics/cfg/datasets/coco‑pose.yaml
# 第一次运行会自动下载数据集，很大(十几G)，需要良好网络。

# 方案B：自己的自定义姿态数据集，写自己的xxx‑pose.yaml
# '''

# results = model.train(
#     data="/home/eden/ShiXun/project1-1/ai-service/change/data/annotations/data.yaml",
#     epochs=100,
#     imgsz=640,
#     batch=8,
#     device=0,
#     workers=8,
#     freeze=None,       # 全部网络参与训练，不能冻结
#     lr0=0.01,
#     project="yolov8n_relu",
#     name="exp01",
#     patience=20,
# )

# # ========== 3. 验证（pose姿态任务，输出关键点指标） ==========
# metrics = model.val()
# print(f"姿态OKS mAP50: {metrics.pose.map50:.4f}")
# print(f"姿态OKS mAP50‑95: {metrics.pose.map:.4f}")

# # ========== 4. 导出修改好的ONNX到【当前脚本运行目录】 ==========
# # os.getcwd() = 当前工作目录
# out_dir = os.getcwd()
# export_result = model.export(
#     format="onnx",
#     imgsz=640,
#     opset=17,          # 你之前环境onnx1.21，opset17兼容性最好，ReLU无坑
#     simplify=True,     # 开启onnxsim简化
#     dynamic=False,
#     project=out_dir,   # 输出目录设置为当前目录
#     name="yolov8n_relu.onnx"
# )
# print(f"\n✅ ONNX导出完成，保存路径：{export_result}")

# # 导出后你当前文件夹会出现 yolov8n‑pose_relu.onnx
