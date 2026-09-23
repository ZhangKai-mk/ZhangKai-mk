import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock


MODULE_PATH = Path(__file__).resolve().parents[2] / "ai-service" / "alarm_reporter.py"

spec = importlib.util.spec_from_file_location("alarm_reporter", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

AlarmReporter = module.AlarmReporter


class AlarmReporterTests(unittest.TestCase):
    def test_report_alarm_posts_payload_to_backend(self):
        reporter = AlarmReporter(base_url="http://backend.test", redis_url=None)
        reporter.http_client = Mock()
        reporter.http_client.post.return_value.status_code = 200
        reporter.http_client.post.return_value.json.return_value = {"ok": True}

        alarm = {"camera_id": "cam_01", "type": "sleeping", "message": "Detected sleeping"}
        result = reporter.report_alarm(alarm)

        self.assertTrue(result)
        reporter.http_client.post.assert_called_once()
        call_args = reporter.http_client.post.call_args
        self.assertEqual(call_args.kwargs["json"]["camera_id"], "cam_01")
        self.assertEqual(call_args.kwargs["json"]["type"], "sleeping")


if __name__ == "__main__":
    unittest.main()
