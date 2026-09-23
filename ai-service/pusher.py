import os
import subprocess
import time


class StreamPusher:
    def __init__(self, camera_id, rtsp_url, stop_event, metrics=None):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.stop_event = stop_event
        # 用于统计"推流耗时"（FFmpeg 启动 → 流在 ZLMediaKit 中出现）
        self.metrics = metrics
        self.rtmp_base_url = os.getenv("RTMP_BASE_URL", "rtmp://127.0.0.1:1935/live").rstrip("/")

        # 重启退避参数。
        # 为什么需要退避：ZLMediaKit 在推流者断开后不会立刻释放流名，
        # 短时间内部重启会收到 "Already publishing"，白跑一轮还刷日志。
        self.restart_delay = float(os.getenv("PUSH_RESTART_DELAY_SEC", "5"))
        self.max_restart_delay = float(os.getenv("PUSH_MAX_RESTART_DELAY_SEC", "60"))
        # 连续运行超过这个时长就认为已稳定，重置退避
        self.stable_uptime = 30.0
        # 同类错误日志节流间隔，避免坏掉的摄像头把日志刷爆
        self.warn_interval = 30.0
        self._last_warn_at = 0.0

    def _command(self):
        return [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "warning",
            "-rtsp_transport",
            "tcp",
            "-i",
            self.rtsp_url,
            "-an",
            "-c:v",
            "copy",
            "-f",
            "flv",
            f"{self.rtmp_base_url}/{self.camera_id}",
        ]

    def _warn(self, message: str) -> None:
        now = time.time()
        if now - self._last_warn_at >= self.warn_interval:
            self._last_warn_at = now
            print(message)

    def _next_delay(self, failures: int, already_publishing: bool) -> float:
        """指数退避，封顶 max_restart_delay。"""
        delay = self.restart_delay * (2 ** min(max(failures - 1, 0), 5))
        delay = min(delay, self.max_restart_delay)
        if already_publishing:
            # ZLMediaKit 还占着流名，至少等久一点再试
            delay = max(delay, 10.0)
        return delay

    def run(self):
        failures = 0
        while not self.stop_event.is_set():
            started_at = time.time()
            try:
                process = subprocess.Popen(
                    self._command(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except FileNotFoundError:
                print("未找到 ffmpeg，无法向 ZLMediaKit 转推视频流")
                return

            # 记录本轮推流的起始时刻，交给 StreamMetricsMonitor 测出"推流耗时"
            if self.metrics is not None:
                self.metrics.push_started_at = time.time()

            while process.poll() is None and not self.stop_event.wait(1):
                pass

            # 收到停止信号：结束子进程后退出
            if self.stop_event.is_set():
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                return

            uptime = time.time() - started_at
            error_output = process.stderr.read().strip() if process.stderr else ""
            already_publishing = "Already publishing" in error_output

            # 曾稳定运行过就重置退避，避免偶发断线后一直慢速重连
            if uptime >= self.stable_uptime:
                failures = 0
            failures += 1

            delay = self._next_delay(failures, already_publishing)
            if already_publishing:
                self._warn(
                    f"摄像头 {self.camera_id} 的流仍被 ZLMediaKit 占用"
                    f"（运行 {uptime:.0f} 秒后断开），{delay:.0f} 秒后重试"
                )
            else:
                self._warn(
                    f"摄像头 {self.camera_id} 的 FFmpeg 转推已退出"
                    f"（运行 {uptime:.0f} 秒），{delay:.0f} 秒后重启"
                )
                if error_output:
                    self._warn(f"FFmpeg[{self.camera_id}]: {error_output[-600:]}")

            self.stop_event.wait(delay)

