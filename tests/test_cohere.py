from asr_dashboard.config.schema import AppConfig
from asr_dashboard.core import devices
from asr_dashboard.engines import registry
from asr_dashboard.models import AudioChunk, CancelToken
from tests.fakes import OOM


def test_cohere_retries_same_chunks_and_offsets_only_once(monkeypatch):
    engine = registry.create_engine("cohere-local:nano", AppConfig())
    monkeypatch.setattr(engine, "load", lambda: None)
    monkeypatch.setattr(devices, "empty_cache", lambda: None)
    calls = []

    def generate(batch, language, cancel):
        calls.append([c.offset for c in batch])
        if len(batch) > 1:
            raise OOM()
        return [{"text": "Hello.", "chunks": [{"text": "Hello.", "timestamp": (0.2, 0.6)}],
                 "unaligned_words": []}]

    monkeypatch.setattr(engine, "_generate", generate)
    chunks = [AudioChunk(start, 5) for start in (10, 15)]
    segments = engine.transcribe(chunks, "en", None, lambda *_: None, CancelToken())
    assert calls == [[10, 15], [10], [15]]
    assert [s.words[0].start for s in segments] == [10.2, 15.2]
    assert engine.batch_size == 1


def test_cohere_preserves_unaligned_text_and_skips_silence(monkeypatch):
    engine = registry.create_engine("cohere-local:2b", AppConfig())
    monkeypatch.setattr(engine, "load", lambda: None)
    monkeypatch.setattr(engine, "_generate", lambda *_: [
        {"text": "", "chunks": [], "unaligned_words": []},
        {"text": "Keep all words", "chunks": [], "unaligned_words": [{"text": "words"}]},
    ])
    chunks = [AudioChunk(0, 5), AudioChunk(5, 5)]
    segments = engine.transcribe(chunks, None, None, lambda *_: None, CancelToken())
    assert [(s.text, s.start, s.end) for s in segments] == [("Keep all words", 5, 10)]
    assert engine.warnings
