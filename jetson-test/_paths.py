"""本目录里所有模块共用的路径基准（**只在这一个文件里定义**，避免四处不一致）。

============================================================================
它解决什么问题
============================================================================
这套代码是从 `ai-service/change/` 拷出来的。而 `change/` 是 `ai-service/` 的**子目录**，
所以原版写 `AI_SERVICE_DIR = CHANGE_DIR.parent` 就能算对。

本目录（`jetson-test/`）是 `ai-service/` 的**兄弟目录**（推荐布局），甚至可能是被摊平的
（所有 .py 直接放在项目根目录，像 `~/zk/quant_speed.py` 这样）。同一套 `.parent` 推导
必然有一处算错 —— 一算错，`models/`、日志、缓存目录、以及 `from detector import ...`
的 import 路径就全指错，而且报错信息完全看不出是这个原因。

============================================================================
解析顺序（谁的 ai-service 里真的有 detector.py，就用谁）
============================================================================
    ① 环境变量 AI_SERVICE_DIR       —— 板上布局很特殊时的逃生口
    ② <本目录>/../ai-service        —— 推荐布局：jetson-test/ 与 ai-service/ 同级
    ③ <本目录>/ai-service           —— 扁平布局：文件被摊在了项目根目录
"""

from __future__ import annotations

import os
from pathlib import Path

# 本目录（jetson-test/ 或文件被摊平后的项目根目录）
CHANGE_DIR = Path(__file__).resolve().parent
HERE = CHANGE_DIR

# 项目根：本目录的上一级
PROJECT_ROOT = CHANGE_DIR.parent

# 各模块自己的运行产物（结果 CSV / 报告 / trtexec 缓存）都留在本目录下，
# 不落进 ai-service/，免得污染开发机的实验数据目录。
EXPERIMENTS_DIR = HERE / "experiments"


def _resolve_ai_service() -> Path:
    """找出真正的 ai-service 目录。

    判据用「里面有没有 detector.py」而不是"目录存不存在"：
    detector 是这套脚本唯一的硬依赖（精度口径要靠它的 classify_posture /
    evaluate_sleeping_posture），只认目录名容易把空目录或同名目录当真的。
    """
    override = os.environ.get("AI_SERVICE_DIR", "").strip()
    if override and (Path(override) / "detector.py").is_file():
        return Path(override).resolve()

    for candidate in (PROJECT_ROOT / "ai-service", HERE / "ai-service"):
        if (candidate / "detector.py").is_file():
            return candidate.resolve()

    # 都没找到：返回推荐布局的路径，让调用方在报错信息里给出可读的绝对路径
    return (PROJECT_ROOT / "ai-service").resolve()


AI_SERVICE_DIR = _resolve_ai_service()
