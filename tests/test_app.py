import logging
import sys

from asr_dashboard.app import setup_logging
from asr_dashboard.config.schema import AppConfig


def test_gui_without_stderr_keeps_utf8_file_logging(monkeypatch):
    root = logging.RootLogger(logging.INFO)
    monkeypatch.setattr(logging, "root", root)
    monkeypatch.setattr(sys, "stderr", None)

    try:
        log_dir = setup_logging()
        assert len(root.handlers) == 1
        root.info("加载模型")
        assert "加载模型" in (log_dir / "asr-dashboard.log").read_text(encoding="utf-8")
    finally:
        for handler in root.handlers:
            handler.close()


def test_logging_level_directory_size_and_retention(tmp_path, monkeypatch):
    root = logging.RootLogger(logging.INFO)
    monkeypatch.setattr(logging, "root", root)
    monkeypatch.setattr(sys, "stderr", None)
    cfg = AppConfig(logging={"level": "ERROR", "log_dir": str(tmp_path), "max_file_size_mb": 1, "backup_count": 1})
    try:
        assert setup_logging(cfg) == tmp_path
        root.warning("filtered warning")
        for n in range(3):
            root.error("record %d %s", n, "a" * 600_000)
        base = tmp_path / "asr-dashboard.log"
        assert "record 2" in base.read_text(encoding="utf-8")
        backup = base.with_suffix(".log.1")
        content = backup.read_text(encoding="utf-8")
        assert "record 1" in content and "filtered warning" not in content
        assert not base.with_suffix(".log.2").exists()
    finally:
        for handler in root.handlers:
            handler.close()
