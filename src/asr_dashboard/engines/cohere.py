"""Local Cohere Transcribe 2 inference, with its built-in word aligner."""
from __future__ import annotations

from asr_dashboard.core import devices
from asr_dashboard.core.sentences import clamp_word_timestamps, split_sentences
from asr_dashboard.engines.base import BaseASREngine, EngineCapabilities
from asr_dashboard.engines.qwen3.common import cancel_stopping_criteria
from asr_dashboard.models import Segment, Word
from asr_dashboard.settings_fields import SettingField

LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
REPOS = {"2b": "CohereLabs/cohere-transcribe-2.0", "nano": "CohereLabs/cohere-transcribe-2.0-nano"}
FILES = ["*.json", "*.jinja", "*.safetensors", "alignment_tokenizer/*"]


def snapshot(variant, cache, progress=None):
    from huggingface_hub import snapshot_download

    from asr_dashboard.engines.qwen3.model_manager import _tqdm_factory

    repo = REPOS[variant]
    kwargs = dict(repo_id=repo, cache_dir=cache or None, allow_patterns=FILES, ignore_patterns=["tests/*"])
    if progress:
        kwargs["tqdm_class"] = _tqdm_factory(progress, repo)
    else:
        try:
            return snapshot_download(**kwargs, local_files_only=True)
        except (OSError, ValueError):
            pass
    return snapshot_download(**kwargs)


class CohereEngine(BaseASREngine):
    capabilities = EngineCapabilities(word_timestamps=True, segment_timestamps=True, languages=LANGUAGES,
                                      supports_batch=True, is_local=True, max_audio_seconds=34)

    def __init__(self, config, variant):
        super().__init__()
        self.cfg = config.cohere.model_copy(deep=True)
        self.cfg.variant = variant
        self.id = "cohere-local:" + variant
        self.display_name = "Cohere Transcribe 2 " + variant.upper()
        self.device = config.qwen3.device
        self.dtype = config.qwen3.dtype
        self.cache = config.qwen3.cache_dir
        self.sentence_max_duration = config.segmentation.max_sentence_duration
        self.batch_size = self.cfg.max_inference_batch_size
        self.model = self.processor = None
        self.effective_device = ""

    @classmethod
    def settings_schema(cls):
        return [
            SettingField("mode", "转录模式", "enum", "verbatim", choices=[
                ("verbatim", "逐字转录"), ("clean", "精简（去除口头禅和重复词）")]),
            SettingField("max_inference_batch_size", "最大推理批大小", "int", 4, minimum=1, maximum=32),
            SettingField("keep_loaded", "模型常驻内存", "bool", False),
        ]

    @property
    def is_loaded(self):
        return self.model is not None

    def load_key(self):
        return self.cfg.variant, self.device, self.dtype, self.cache

    def describe_settings(self):
        return {**self.cfg.model_dump(), "device": self.device, "dtype": self.dtype, "cache_dir": self.cache,
                "effective_device": self.effective_device, "timestamps": "builtin"}

    def load(self):
        if self.is_loaded:
            return
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = snapshot(self.cfg.variant, self.cache)
        self.effective_device = devices.resolve_device(self.device)
        dtype = devices.resolve_dtype_name(self.dtype, self.effective_device)
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, device_map=self.effective_device, dtype=devices.torch_dtype(dtype),
            use_kernels=False, local_files_only=True,
        ).eval()
        self.processor = processor

    def unload(self):
        self.model = self.processor = None
        devices.empty_cache()

    def reduce_batch_size(self):
        if self.batch_size <= 1:
            return False
        self.batch_size //= 2
        return True

    def _generate(self, batch, language, cancel):
        import torch

        with torch.inference_mode():
            inputs = self.processor.apply_transcription_request(
                [chunk.waveform() for chunk in batch], language=language, transcript_mode=self.cfg.mode
            ).to(self.model.device, dtype=self.model.dtype)
            output = self.model.generate(**inputs, return_alignment_logits=True,
                                         stopping_criteria=cancel_stopping_criteria(cancel))
            cancel.raise_if_cancelled()
            texts = self.processor.decode(output.sequences, skip_special_tokens=True)
            return self.processor.align_word_timestamps(
                texts, output.alignment_logits, inputs["attention_mask"], language=language,
                audio_chunk_index=inputs["audio_chunk_index"],
            )

    def transcribe(self, chunks, language, context, on_progress, cancel):
        if language and language not in LANGUAGES:
            raise ValueError(f"Cohere 不支持语言 {language}")
        self.load()
        segments = []
        done = 0
        while done < len(chunks):
            cancel.raise_if_cancelled()
            free = devices.free_bytes(self.effective_device)
            size = self.batch_size
            if free is not None:
                size = min(size, max(1, (free - 2**30) // (512 * 2**20)))
            batch = chunks[done:done + size]
            try:
                results = self._generate(batch, language, cancel)
            except RuntimeError as exc:
                if not devices.is_oom_error(exc) or len(batch) == 1:
                    raise
                self.batch_size = len(batch) // 2
                self.info_messages.append(f"显存不足，Cohere 批大小降至 {self.batch_size}")
                results = None
            if results is None:
                devices.empty_cache()
                continue
            for chunk, result in zip(batch, results, strict=True):
                text = result["text"].strip()
                if not text:
                    continue
                if result["unaligned_words"] or not result["chunks"]:
                    self.warnings.append(f"{chunk.offset:.1f} 秒处对齐不完整，保留原文与分段时间")
                    segments.append(Segment(text, chunk.offset, chunk.end, language=language))
                    continue
                words = [Word(item["text"], chunk.offset + item["timestamp"][0],
                              chunk.offset + item["timestamp"][1]) for item in result["chunks"]]
                clamp_word_timestamps(words, chunk.offset, chunk.end)
                segments.extend(split_sentences(words, self.sentence_max_duration, language=language))
            done += len(batch)
            on_progress(done, len(chunks), "生成词级时间戳")
        return segments
