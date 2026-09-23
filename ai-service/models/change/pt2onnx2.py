from ultralytics import YOLO
model = YOLO("/home/eden/ShiXun/project1-1/ai-service/models/change/yolov8n-pose.pt")  # 相对路径，指向当前目录的 pt
model.export(
    format="onnx",
    imgsz=640,
    batch=1,
    dynamic=False,
    opset=17
)
# 输出：./yolov8n-pose.onnx（就在当前目录）