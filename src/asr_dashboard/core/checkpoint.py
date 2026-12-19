"""Atomic recognition checkpoints. Only raw local ASR results are persisted."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from asr_dashboard.models import TranscriptionResult
from asr_dashboard.paths import app_home

log = logging.getLogger(__name__)


class Checkpoint:
    def __init__(self, samples, engine, bounds, context, language, sentence_duration):
        digest = hashlib.sha256(memoryview(samples).cast("B"))
        settings = [1, engine.id, engine.describe_settings(), language, context, sentence_duration,
                    [(b.start, b.end) for b in bounds]]
        digest.update(json.dumps(settings, sort_keys=True, default=str).encode())
        self.path = app_home() / "checkpoints" / (digest.hexdigest() + ".json")
        self.total = len(bounds)

    def restore(self, warnings):
        try:
            data = json.loads(self.path.read_bytes())
            if not 0 < len(data["chunks"]) <= self.total:
                return []
            chunks = [TranscriptionResult.from_dict({"segments": row}).segments for row in data["chunks"]]
            warnings.extend(data["warnings"])
            return chunks
        except FileNotFoundError:
            return []
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            log.warning("断点不可用，重新识别", exc_info=True)
            return []

    def save(self, chunks, warnings):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                temporary = Path(tmp.name)
                rows = [[asdict(s) for s in row] for row in chunks]
                tmp.write(json.dumps({"chunks": rows, "warnings": warnings}, ensure_ascii=False).encode())
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(temporary, self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def clear(self):
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            log.warning("无法清理转录断点", exc_info=True)
