from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv
import torch.nn as nn

# 【第一步】重新应用激活函数修改（必须在加载模型之前！）
Conv.default_act = nn.ReLU(inplace=True)

# 【第二步】加载你保存的未训练 ReLU 模型
model = YOLO("/home/eden/ShiXun/project1-1/ai-service/change/yolov8n_relu.pt")

# 【第三步】验证修改是否生效（强烈建议添加此检查）
has_relu = any(isinstance(m, nn.ReLU) for m in model.model.modules())
has_silu = any(isinstance(m, nn.SiLU) for m in model.model.modules())
print(f"✅ ReLU 模块数量: {sum(1 for m in model.model.modules() if isinstance(m, nn.ReLU))}")
print(f"❌ SiLU 模块数量: {sum(1 for m in model.model.modules() if isinstance(m, nn.SiLU))}")
assert has_relu and not has_silu, "激活函数替换失败！请检查代码顺序"

# 【第四步】正常训练
results = model.train(
    data="/home/eden/ShiXun/project1-1/ai-service/change/data/annotations/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    project="runs/pose_relu",
    name="train",
)