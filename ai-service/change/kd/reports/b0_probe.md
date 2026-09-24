# B0 探针报告（知识蒸馏可行性）

- 生成时间：2026-09-23 20:05:37
- 设备：0（torch 2.14.0+cu132 / ultralytics 8.4.147）
- teacher：`/home/eden/ShiXun/project1-1/ai-service/models/yolov8n-pose.pt`（存在 True）
- student：`/home/eden/ShiXun/project1-1/ai-service/change/yolov8n-pose7-relu.yaml`（存在 True）

## ③ 关键点切片语义

**结论**：✅ 切片语义正确：正确切片的 7 个点平均落在检测框内 y=0.07（上半身 = 鼻/眼/耳/肩），而故意错位的切片 y=0.51（下半身 = 髀/膝/踝）。高置信点数 169 vs 41、命中率 0.0888 vs 0.0976

- 耗时 7.44 s
- correct_slice：迁移 {'exact': 361, 'kpt_slice': 6, 'shape_mismatch': 30, 'source_missing': 0}，校验不一致层 0，teacher 检出 38 / student 检出 38，配对 38，高置信点 169，命中率 0.0888，**框内平均相对 y=0.075**
  - 逐点框内相对位置：{'nose': {'rel_y': 0.075, 'rel_x': 0.483}, 'left_eye': {'rel_y': 0.002, 'rel_x': 0.533}, 'right_eye': {'rel_y': 0.016, 'rel_x': 0.468}, 'left_ear': {'rel_y': 0.066, 'rel_x': 0.548}, 'right_ear': {'rel_y': -0.219, 'rel_x': 0.232}, 'left_shoulder': {'rel_y': 0.279, 'rel_x': 0.571}, 'right_shoulder': {'rel_y': 0.304, 'rel_x': 0.393}}
  - 逐点归一化误差：{'nose': 0.304, 'right_eye': 0.299, 'right_ear': 0.4222, 'left_shoulder': 0.254, 'right_shoulder': 0.2669, 'left_ear': 0.2695, 'left_eye': 0.2979}
- wrong_slice：迁移 {'exact': 361, 'kpt_slice': 6, 'shape_mismatch': 30, 'source_missing': 0}，校验不一致层 0，teacher 检出 38 / student 检出 38，配对 38，高置信点 41，命中率 0.0976，**框内平均相对 y=0.509**
  - 逐点框内相对位置：{'nose': {'rel_y': 0.274, 'rel_x': 0.347}, 'left_eye': {'rel_y': 0.617, 'rel_x': 0.597}, 'right_eye': {'rel_y': 0.635, 'rel_x': 0.434}, 'left_ear': {}, 'right_ear': {}, 'left_shoulder': {}, 'right_shoulder': {}}
  - 逐点归一化误差：{'nose': 0.1901, 'right_eye': 0.3096, 'left_eye': 0.3095}
- 关键点输出层：['model.22.cv4.0.2.weight', 'model.22.cv4.0.2.bias', 'model.22.cv4.1.2.weight', 'model.22.cv4.1.2.bias', 'model.22.cv4.2.2.weight', 'model.22.cv4.2.2.bias']
- 判据说明：前 7 个点（鼻/眼/耳/肩）都在**上半身**，错位切片取到的髀/膝/踝在**下半身**，所以框内相对 y 是可靠的语义判据
