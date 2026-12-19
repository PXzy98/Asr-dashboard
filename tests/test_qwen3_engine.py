import logging
from types import SimpleNamespace

import numpy as np
import pytest

from asr_dashboard.config.schema import Qwen3Section
from asr_dashboard.engines.qwen3 import backend_qwen_asr, common
from asr_dashboard.engines.qwen3 import engine as eng
from asr_dashboard.engines.qwen3.common import RawResult
from asr_dashboard.models import AudioChunk, CancelledError, CancelToken
from tests.fakes import FakeAligner, FakeBackend


@pytest.fixture
def patched(monkeypatch):
    monkeypatch.setattr(eng, "backend_status", lambda b: common.BackendStatus(True))
    state = {}

    def make_engine(cfg=None, backend=None, aligner=True):
        cfg = cfg or Qwen3Section()
        e = eng.Qwen3LocalEngine(cfg)
        state["backend"] = backend or FakeBackend()
        monkeypatch.setattr(e, "_make_backend", lambda: state["backend"])
        monkeypatch.setattr(e, "_make_aligner", lambda: FakeAligner())
        return e

    return make_engine


def chunks(n, dur=10.0):
    return [AudioChunk(offset=i * dur, duration=dur, samples=np.zeros(int(dur * 16000), np.float32), index=i)
            for i in range(n)]


def test_settings_schema_covers_all_spec_keys():
    keys = {f.key for f in eng.Qwen3LocalEngine.settings_schema()}
    expected = {"variant", "backend", "source", "local_path", "aligner_local_path", "cache_dir", "device", "dtype",
                "attn_implementation", "torch_compile", "max_inference_batch_size", "max_new_tokens",
                "gpu_memory_utilization", "language", "context", "context_max_chars", "aligner.enabled",
                "aligner.device", "aligner.dtype", "aligner.attn_implementation", "keep_loaded", "oom_fallback_cpu"}
    assert expected <= keys


def test_load_params_logged_and_passed(patched, caplog):
    cfg = Qwen3Section(backend="qwen_asr", variant="0.6b", max_new_tokens=2048,
                       max_inference_batch_size=8, device="cpu", dtype="float32")
    e = patched(cfg)
    with caplog.at_level(logging.INFO):
        e.load()
    p = e.backend.params
    assert p.model_path == "Qwen/Qwen3-ASR-0.6B" and p.max_new_tokens == 2048
    assert p.max_inference_batch_size == 8 and p.device == "cpu" and p.dtype == "float32"
    assert p.aligner_path == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert "Qwen3-ASR 加载参数" in caplog.text and "max_new_tokens=2048" in caplog.text


def test_transformers_backend_uses_hf_repos(patched):
    e = patched(Qwen3Section(backend="transformers", device="cpu"))
    e.load()
    assert e.backend.params.model_path == "Qwen/Qwen3-ASR-1.7B-hf"
    assert e.backend.params.aligner_path == "Qwen/Qwen3-ForcedAligner-0.6B-hf"


def test_custom_huggingface_cache_uses_local_snapshots(patched, monkeypatch, tmp_path):
    from asr_dashboard.engines.qwen3 import model_manager

    monkeypatch.setattr(model_manager, "hf_download", lambda repo, cache: str(tmp_path / repo))
    q = Qwen3Section(backend="qwen_asr", device="cpu", cache_dir=str(tmp_path))
    p = patched(q).build_load_params()
    assert p.model_path == str(tmp_path / "Qwen/Qwen3-ASR-1.7B")
    assert p.aligner_path == str(tmp_path / "Qwen/Qwen3-ForcedAligner-0.6B")


def test_offsets_and_sentence_split_with_aligner(patched):
    e = patched(Qwen3Section(device="cpu", max_inference_batch_size=2))
    segs = e.transcribe(chunks(3), None, "术语：千问", lambda *a: None, CancelToken())
    assert len(e.backend.calls) == 2 and e.backend.calls[0][1] == ["术语：千问"] * 2
    assert all(s.start > 0 or i == 0 for i, s in enumerate(segs))
    assert segs[1].start >= 10 and segs[2].start >= 20
    assert all(s.end > s.start for s in segs)
    assert segs[0].words and segs[0].text.endswith("。")


def test_no_aligner_uses_chunk_bounds(patched):
    e = patched(Qwen3Section(device="cpu", aligner={"enabled": False}))
    segs = e.transcribe(chunks(2), "zh", None, lambda *a: None, CancelToken())
    assert [(s.start, s.end) for s in segs] == [(0.0, 10.0), (10.0, 20.0)]
    assert e.backend.calls[0][2] == ["Chinese", "Chinese"]


def test_alignment_progress_and_zero_length_word_timestamps(patched, monkeypatch):
    backend = FakeBackend(script=lambda i, w: RawResult("English", "Hello. World. End."))
    e = patched(Qwen3Section(device="cpu"), backend=backend)
    e.load()
    monkeypatch.setattr(e, "_fit_batch", lambda bs, chunks: 1)
    monkeypatch.setattr(e.aligner, "align", lambda *args: [[
        ("Hello", 0, 0), ("World", 2, 3), ("End", 10, 10),
    ]])
    progress = []
    segments = e.transcribe(chunks(2), None, None, lambda i, n, msg: progress.append(i / n), CancelToken())
    assert progress == [0.25, 0.5, 0.5, 0.75, 1.0]
    assert [s.text for s in segments] == ["Hello.", "World.", "End."] * 2
    assert all(0 <= s.start < s.end <= 20 for s in segments)
    assert segments[1].start == 2 and segments[1].end == 3
    assert segments[2].end == 10 and segments[-1].end == 20


def test_unsupported_language_skips_alignment(patched):
    be = FakeBackend(script=lambda i, w: RawResult("Thai", "สวัสดี"))
    e = patched(Qwen3Section(device="cpu"), backend=be)
    segs = e.transcribe(chunks(1), None, None, lambda *a: None, CancelToken())
    assert (segs[0].start, segs[0].end) == (0.0, 10.0) and not segs[0].words
    assert any("不支持" in w for w in e.warnings)


def test_oom_halves_batch(patched):
    be = FakeBackend(oom_times=1)
    e = patched(Qwen3Section(device="cpu", max_inference_batch_size=4, aligner={"enabled": False}), backend=be)
    segs = e.transcribe(chunks(4), None, None, lambda *a: None, CancelToken())
    assert len(segs) == 4 and e.batch_size == 2


def test_batch_capped_by_free_vram(patched, monkeypatch):
    # 60 s chunks are budgeted ~0.7 GB each; 4 GB free minus 1.5 GB headroom fits 3, not the configured 32
    be = FakeBackend()
    e = patched(Qwen3Section(device="cpu", max_inference_batch_size=32, aligner={"enabled": False}), backend=be)
    monkeypatch.setattr(eng.devices, "free_bytes", lambda dev: 4 * 2**30)
    progress = []
    segs = e.transcribe(chunks(14, dur=60.0), None, None, lambda i, n, m: progress.append(i), CancelToken())
    assert len(segs) == 14 and [c[0] for c in be.calls] == [3, 3, 3, 3, 2]
    assert progress == [3, 6, 9, 12, 14] and e.batch_size == 32  # the configured value is left alone


def test_oom_falls_back_to_cpu(patched, monkeypatch):
    monkeypatch.setattr(eng.devices, "resolve_device", lambda d, gpus=None: "cpu" if d == "cpu" else "cuda:0")
    monkeypatch.setattr(eng.devices, "resolve_dtype_name", lambda d, dev: "float32" if dev == "cpu" else "bfloat16")
    be = FakeBackend(oom_until_cpu=True)
    e = patched(Qwen3Section(device="cuda:0", max_inference_batch_size=1, aligner={"enabled": False}), backend=be)
    segs = e.transcribe(chunks(2), None, None, lambda *a: None, CancelToken())
    assert len(segs) == 2 and e.effective_device == "cpu"
    assert e.info_messages and "CPU" in e.info_messages[0]


def test_cancel(patched):
    e = patched(Qwen3Section(device="cpu", max_inference_batch_size=1))
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(CancelledError):
        e.transcribe(chunks(2), None, None, lambda *a: None, tok)


def test_qwen_asr_cancels_between_audio_encoder_calls(monkeypatch):
    backend = backend_qwen_asr.QwenAsrBackend()
    token = CancelToken()
    hooks = []

    def register(hook):
        hooks.append(hook)
        return SimpleNamespace(remove=hooks.clear)

    tower = SimpleNamespace(register_forward_pre_hook=register)

    def generate(**kwargs):
        hooks[0](tower, ())
        token.cancel()
        hooks[0](tower, ())
        pytest.fail("generation continued after cancellation")

    model = SimpleNamespace(thinker=SimpleNamespace(audio_tower=tower), generate=generate)
    backend.model = SimpleNamespace(model=model)
    backend.set_cancel(token)
    monkeypatch.setattr(backend_qwen_asr, "cancel_stopping_criteria", lambda cancel: [])
    backend._hook_cancellation()
    with pytest.raises(CancelledError):
        model.generate()
    backend.unload()
    assert not hooks and model.generate is generate


def test_max_chunk_seconds_capped_for_aligner():
    assert eng.Qwen3LocalEngine(Qwen3Section()).max_chunk_seconds() <= 300
    assert eng.recommended_max_new_tokens(60) >= 480


def test_backend_status_reports_conflict():
    st = common.backend_status("vllm")
    assert isinstance(st.available, bool) and (st.available or st.reason)
