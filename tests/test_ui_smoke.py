"""Offscreen smoke tests: the window builds, pages work, settings round-trip through config.yaml."""

import numpy as np
import pytest

pytest.importorskip("qfluentwidgets")

from asr_dashboard.config.manager import ConfigManager  # noqa: E402
from asr_dashboard.config.schema import ApiModelConfig  # noqa: E402
from asr_dashboard.config.secrets import SecretStore, api_key_name  # noqa: E402
from asr_dashboard.models import Segment, SpeakerInfo, TranscriptionResult  # noqa: E402
from asr_dashboard.settings_fields import get_dotted, set_dotted  # noqa: E402


@pytest.fixture
def services(tmp_path):
    from asr_dashboard.services import Services

    cm = ConfigManager(tmp_path / "config.yaml", SecretStore(tmp_path / "secrets.yaml", use_keyring=False))
    return Services(cm)


@pytest.fixture
def window(qtbot, services):
    from asr_dashboard.ui.main_window import MainWindow

    w = MainWindow(services)
    qtbot.addWidget(w)
    w.show()
    return w


def test_engine_dropdown_local_plus_api(window, services):
    combo = window.home.options.engine
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels == ["本地 · Qwen3-ASR 1.7B", "本地 · Qwen3-ASR 0.6B",
                      "本地 · Cohere Transcribe 2 (2B)", "本地 · Cohere Transcribe 2 Nano"]
    services.config.update(lambda c: c.api_models.append(ApiModelConfig(id="g1", name="Groq")))
    window.refresh_all()
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels[-1] == "API · Groq" and len(labels) == 5


def test_diarization_threshold_only_for_automatic_agglomerative(window):
    form = window.settings.forms["diarization"]
    threshold = form.widgets["embedding.similarity_threshold"]
    assert form.values()["embedding"]["clustering"] == "adaptive"
    assert not threshold.isEnabled()
    form.widgets["embedding.clustering"].setCurrentIndex(1)
    assert threshold.isEnabled()
    form.widgets["num_speakers"].setValue(2)
    assert not threshold.isEnabled()
    form.widgets["num_speakers"].setValue(0)
    form.widgets["embedding.clustering"].setCurrentIndex(2)
    assert not threshold.isEnabled()


def test_cohere_controls_preserve_qwen_preferences(window):
    for options in (window.home.options, window.batch.options):
        options.aligner.setChecked(False)
        options.engine.setCurrentIndex(2)
        assert options.aligner.isChecked() and not options.aligner.isEnabled()
        assert not options.ctx_card.isEnabled() and options.language.count() == 15
        options.cohere_mode.setCurrentIndex(1)
        assert not options.fillers.isEnabled()
        options.engine.setCurrentIndex(3)
        assert options.build_config().cohere.variant == "nano"
        assert options.build_config().cohere.mode == "clean"
        options.engine.setCurrentIndex(0)
        assert options.aligner.isEnabled() and not options.aligner.isChecked()
        assert options.ctx_card.isEnabled() and options.fillers.isEnabled()
        options.diar.setChecked(False)
        assert not options.voiceprint.isEnabled() and not options.num_spk.isEnabled()


def test_realtime_nav_disabled_until_validated(window, services):
    item = window.navigationInterface.widget(window.realtime.objectName())
    assert not item.isEnabled()
    services.config.update(lambda c: (setattr(c.realtime, "url", "ws://x/v1/realtime"), setattr(c.realtime, "validated", True)))
    window.update_realtime_nav()
    assert item.isEnabled()


def test_qwen_settings_saved_and_reloaded(window, services, tmp_path):
    form = window.settings.forms["qwen3"]
    form.widgets["max_new_tokens"].setValue(2048)
    form.widgets["max_inference_batch_size"].setValue(8)
    idx = [form.widgets["variant"].itemData(i) for i in range(form.widgets["variant"].count())].index("0.6b")
    form.widgets["variant"].setCurrentIndex(idx)
    form.widgets["aligner.enabled"].setChecked(False)
    form.widgets["context"].setPlainText("术语：千问")
    window.settings.save_section("qwen3")
    again = ConfigManager(tmp_path / "config.yaml", services.secrets).config
    assert again.qwen3.max_new_tokens == 2048 and again.qwen3.max_inference_batch_size == 8
    assert again.qwen3.variant == "0.6b" and again.qwen3.aligner.enabled is False and again.qwen3.context == "术语：千问"


@pytest.mark.parametrize("section", ["app", "qwen3", "segmentation", "diarization", "voiceprint", "text", "output",
                                     "batch", "logging"])
def test_each_settings_field_roundtrips_through_ui(window, services, tmp_path, monkeypatch, section):
    if section == "logging":
        monkeypatch.setattr("asr_dashboard.app.setup_logging", lambda cfg: None)
    form = window.settings.forms[section]
    values = getattr(services.cfg, section).model_dump(mode="json")
    for field in form.fields:
        old = get_dotted(values, field.key)
        if field.type == "enum":
            value = next((v for v, _ in field.choices if v != old and v not in field.disabled_choices), old)
        elif field.type == "bool":
            value = not old
        elif field.type in ("int", "float"):
            value = field.maximum if old != field.maximum else field.minimum
        elif field.type == "json":
            value = {"en": ["audit filler"]}
        elif field.type == "path":
            value = str(tmp_path / field.key)
        else:
            value = "cpu" if field.key == "device" else "audit value"
        set_dotted(values, field.key, value)
    form.set_values(values)
    window.settings.save_section(section)
    reread = ConfigManager(services.config.path, services.secrets).config
    assert getattr(reread, section).model_dump(mode="json") == values
    window.settings.load(reread)
    assert all(get_dotted(form.values(), f.key) == get_dotted(values, f.key) for f in form.fields)


def test_llm_settings_validate_save_and_clear(qtbot, window, services, monkeypatch):
    import httpx

    from asr_dashboard.config import secrets
    from asr_dashboard.text import llm_client

    validate = llm_client.validate
    requests = []

    def response(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"ok": true}'}}]})

    monkeypatch.setattr(llm_client, "validate", lambda url, key, model: validate(
        url, key, model, transport=httpx.MockTransport(response)))
    page = window.settings
    page.llm_url.setText("http://localhost:8543/v1")
    page.llm_key.setText("settings-audit-test-key")
    page.llm_model.setText("mock-chat")
    page.llm_enabled.setChecked(True)
    page.llm_cleanup.setChecked(False)
    page.llm_summary.setChecked(True)
    page.llm_guess.setChecked(True)
    advanced = {"timeout": 35, "temperature": 0.6, "chunk_chars": 800, "concurrency": 3, "max_change_ratio": 0.3}
    page.llm_adv.set_values(advanced)
    page.save_llm()

    qtbot.waitUntil(lambda: services.cfg.llm_active, timeout=5000)
    cfg = ConfigManager(services.config.path, services.secrets).config
    assert cfg.llm.json_mode and cfg.llm.tasks.model_dump() == {"cleanup": False, "summary": True, "speaker_guess": True}
    assert all(getattr(cfg.llm, k) == v for k, v in advanced.items())
    assert requests[0].url.path == "/v1/chat/completions"
    assert services.secrets.get(secrets.LLM_KEY) == "settings-audit-test-key"
    page.clear_llm()
    assert not services.cfg.llm_active and not services.secrets.get(secrets.LLM_KEY)


def test_saved_recognition_language_reaches_open_task_pages(window):
    form = window.settings.forms["qwen3"]
    combo = form.widgets["language"]
    combo.setCurrentIndex(next(i for i in range(combo.count()) if combo.itemData(i) == "en"))
    window.settings.save_section("qwen3")
    assert window.home.options.language_code() == "en"
    assert window.batch.options.language_code() == "en"


def test_realtime_settings_save_and_clear(qtbot, window, services):
    from asr_dashboard.config import secrets
    from tests.test_realtime import FakeVllmServer

    key = "settings-audit-realtime"
    url = FakeVllmServer(key=key).start()
    page = window.settings
    page.rt_url.setText(url)
    page.rt_key.setText(key)
    page.rt_model.setText("Qwen/Qwen3-ASR-0.6B")
    page.rt_enabled.setChecked(True)
    page.rt_lang.setCurrentIndex(2)
    advanced = dict(chunk_ms=160, auto_reconnect=False, max_reconnects=2, refine_after_stop=False,
                    live_speaker_id=True, source="mixed")
    page.rt_adv.set_values(advanced)
    page.save_realtime()

    qtbot.waitUntil(lambda: services.cfg.realtime_active, timeout=7000)
    cfg = ConfigManager(services.config.path, services.secrets).config
    assert cfg.realtime.url == url and cfg.realtime.language == "en"
    assert all(getattr(cfg.realtime, k) == v for k, v in advanced.items())
    assert window.realtime.source.currentData() == "mixed"
    assert not window.realtime.refine.isChecked() and window.realtime.live_spk.isChecked()
    page.clear_realtime()
    assert not services.cfg.realtime_active and not services.secrets.get(secrets.REALTIME_KEY)


def test_glossary_settings_update_and_remove(window, services, monkeypatch):
    import types

    from asr_dashboard.ui.pages import settings_page

    monkeypatch.setattr(settings_page, "MessageBox", lambda *args: types.SimpleNamespace(exec=lambda: True))
    page = window.settings
    page._add_glossary()
    glossary = services.cfg.glossaries[0]
    page._show_glossary(0)
    page.gl_name.setText("Lab meeting")
    page.gl_desc.setText("Shared notes")
    page.gl_terms.setPlainText("Qwen\nOttawa")
    page._save_glossary()
    updated = services.cfg.glossary(glossary.id)
    assert updated.name == "Lab meeting" and updated.description == "Shared notes"
    assert updated.terms == ["Qwen", "Ottawa"]
    page._del_glossary()
    assert not services.cfg.glossaries


def test_engine_settings_dialog_saves_api_key_outside_yaml(qtbot, services, tmp_path):
    from asr_dashboard.ui.widgets.task_options import EngineSettingsDialog

    services.config.update(lambda c: c.api_models.append(ApiModelConfig(id="o1", name="OpenAI")))
    dlg = EngineSettingsDialog(services, "o1")
    qtbot.addWidget(dlg)
    dlg.form.widgets["api_key"].setText("sk-abcdefghijklmnop1234")
    dlg.form.widgets["model"].setText("whisper-1")
    dlg.save()
    assert services.cfg.api_model("o1").model == "whisper-1"
    assert services.secrets.get(api_key_name("o1")) == "sk-abcdefghijklmnop1234"
    assert "sk-abcdefghijklmnop1234" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_results_page_rename_and_undo(window):
    r = TranscriptionResult("x.wav", [Segment("你好。", 0, 1, "SPEAKER_00", original_text="你好"),
                                      Segment("hi", 1, 2, "SPEAKER_01")], "", "zh", 2,
                            speakers={"SPEAKER_00": SpeakerInfo("SPEAKER_00", None, None, 0.42),
                                      "SPEAKER_01": SpeakerInfo("SPEAKER_01", "李四", "p", 0.9)},
                            warnings=["说话人分离失败，已跳过：x"], summary="## 要点")
    page = window.results
    page.show_result(r)
    assert page.table.rowCount() == 2 and page.table.item(1, 2).text() == "李四"
    assert page.warn_list.count() == 1 and not page.summary_card.isHidden()
    r.speakers["SPEAKER_00"].display_name = "张三"
    page.fill_table()
    assert page.table.item(0, 2).text() == "张三"
    assert "<del>" in page._diff_html() or "<ins>" in page._diff_html()
    page.undo_all()
    assert r.segments[0].text == "你好"


def test_schema_form_validation():
    from asr_dashboard.engines.qwen3.engine import Qwen3LocalEngine
    from asr_dashboard.ui.widgets.schema_form import SchemaForm

    f = SchemaForm(Qwen3LocalEngine.settings_schema(), {"source": "huggingface", "backend": "qwen_asr"})
    assert f.form.isRowVisible(f.widgets["local_path__row"]) is False
    f.widgets["source"].setCurrentIndex(2)  # local
    assert f.form.isRowVisible(f.widgets["local_path__row"]) is True
    vals = f.values()
    assert vals["aligner"]["enabled"] is True and vals["max_new_tokens"] == 1024


def test_batch_page_scan(window, tmp_path):
    d = tmp_path / "in"
    (d / "a").mkdir(parents=True)
    for n in ("10.mp3", "2.mp3", "a/1.wav"):
        (d / n).write_bytes(b"x")
    window.batch.folder = str(d)
    window.batch.scan()
    items = [window.batch.preview.item(i).text() for i in range(window.batch.preview.count())]
    assert [i.replace("\\", "/") for i in items] == ["2.mp3", "10.mp3", "a/1.wav"]


def test_batch_defaults_update_open_page_and_empty_filter_is_independent(window, tmp_path):
    for name in ["visible.wav", ".hidden.wav"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "empty.wav").touch()
    page = window.batch
    page.folder = str(tmp_path)
    form = window.settings.forms["batch"]
    form.widgets["skip_empty"].setChecked(False)
    form.widgets["sort"].setCurrentIndex(2)
    window.settings.save_section("batch")
    page.scan()

    assert page.skip_hidden.isChecked() and not page.skip_empty.isChecked()
    assert page.sort.currentData() == "size"
    assert [p.name for p in page._ordered_files()] == ["empty.wav", "visible.wav"]
    page.skip_hidden.setChecked(False)
    window.refresh_all()
    page.scan()
    assert {p.name for p in page._ordered_files()} == {"empty.wav", "visible.wav", ".hidden.wav"}


def test_voiceprints_page_lists(window, services):
    p = services.voiceprints.add_person("Alice")
    services.voiceprints.add_sample(p.id, np.zeros(16000, np.float32))
    window.voiceprints.refresh()
    assert window.voiceprints.people.item(0, 0).text() == "Alice"


def _fake_openai_server():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    hits = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            n = int(self.headers.get("content-length", 0))
            self.rfile.read(n)
            hits.append((self.path, self.headers.get("authorization")))
            body = json.dumps({"text": "hello world.", "language": "english",
                               "segments": [{"start": 0.2, "end": 1.4, "text": "hello world."}]}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}/v1", hits, srv


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg")
def test_api_model_test_connection_and_home_transcription(qtbot, window, services, tmp_path):
    import soundfile as sf

    url, hits, srv = _fake_openai_server()
    page = window.api_models
    page.preset.setCurrentIndex(0)
    page.create()
    page.form.widgets["base_url"].setText(url)
    page.form.widgets["model"].setText("whisper-1")
    page.form.widgets["api_key"].setText("sk-local-test-123456789")
    page.save()
    m = services.cfg.api_models[0]
    assert m.base_url == url
    page.test()
    qtbot.waitUntil(lambda: "耗时" in page.result.toPlainText() or "失败" in page.result.toPlainText(), timeout=15000)
    assert "hello world." in page.result.toPlainText() and hits[-1][1] == "Bearer sk-local-test-123456789"

    services.config.update(lambda c: setattr(c.app, "output_dir", str(tmp_path / "out")))
    wav = tmp_path / "clip.wav"
    sf.write(wav, (0.1 * np.random.default_rng(0).standard_normal(16000 * 3)).astype("float32"), 16000)
    home = window.home
    home.refresh()
    idx = next(i for i in range(home.options.engine.count()) if home.options.engine.itemData(i) == m.id)
    home.options.engine.setCurrentIndex(idx)
    home.file = str(wav)
    home.start()
    qtbot.waitUntil(lambda: not home.is_busy() and home.start_btn.isEnabled(), timeout=30000)
    assert window.results.table.rowCount() == 1 and window.results.table.item(0, 3).text().startswith("Hello world")
    assert (tmp_path / "out" / "clip.srt").exists()
    cfg_text = services.config.path.read_text(encoding="utf-8")
    assert "sk-local-test" not in cfg_text
    srv.shutdown()
