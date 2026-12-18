"""Phase 5: Local Voice Pipeline for Edith.

Components (100% free & local):
- Speech-to-Text: faster-whisper (base or small model) with timeout protection.
- Wake Word: openWakeWord detector + wake phrase matcher ("Hey Edith").
- Talk Back (TTS): built-in macOS `say` command.
- Push-to-Talk: keyboard fallback when wake word is muted or noisy.
- Speaker Verification: Resemblyzer voiceprint comparison (convenience filter ONLY).

SECURITY INVARIANT:
- Voice recognition NEVER approves or bypasses Touch ID for dangerous actions,
  because a recording can fool speaker verification. Every voice command goes
  directly through Agent.handle_message() -> Phase 4 SafetyGate (Touch ID).
"""

from __future__ import annotations

import concurrent.futures
import math
import re
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from mac_agent.config import EdithConfig
from mac_agent.language import (
    detect_language_switch_command,
    get_conversation_language,
    get_stt_language_code,
    has_devanagari,
    set_conversation_language,
)
from mac_agent.logging_setup import get_agent_logger, get_debug_logger


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors without requiring numpy."""
    if len(vec_a) != len(vec_b) or len(vec_a) == 0:
        raise ValueError("Embedding vectors must have the same non-zero length.")
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


DEFAULT_PRONUNCIATIONS: dict[str, str] = {
    "macOS": "Mac O S",
    "iOS": "I O S",
    "SSH": "S S H",
    "Ollama": "Oh-lah-mah",
    "Pyrogram": "Pie-roh-gram",
    "WhatsApp": "Watts-app",
    "ntfy.sh": "notify",
    "ntfy": "notify",
    "PID": "process I D",
    "API": "A P I",
    "DMG": "D M G",
    "CLI": "command line",
    "JSON": "Jason",
}

_KOKORO_CACHE: dict[str, Any] = {"instance": None, "path": None}


def prepare_text_for_speech(
    text: str,
    pronunciations: dict[str, str] | None = None,
) -> str:
    """Clean markdown, symbols, paths, and technical jargon for crisp, natural spoken pronunciation."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Strip markdown links [label](url) -> label, and bare URLs -> "a link"
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "a link", cleaned)

    # Convert snake_case identifiers (e.g. bot_status -> bot status) before stripping markdown underscores
    cleaned = re.sub(r"\b([a-zA-Z]+)_([a-zA-Z0-9_]+)\b", lambda m: f"{m.group(1)} {m.group(2).replace('_', ' ')}", cleaned)

    # Strip markdown formatting characters (bold, italics, backticks, headings, bullet prefixes)
    cleaned = re.sub(r"[`*_~]+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-•]\s+", "", cleaned)

    # Convert file paths like /Users/foo/bar.txt -> bar.txt so speech isn't robotic
    cleaned = re.sub(r"(?:/[\w.\-]+){2,}/([\w.\-]+)", r"\1", cleaned)

    # Replace arrows
    cleaned = cleaned.replace("->", " to ").replace("=>", " to ")

    # Expand units nicely (e.g., 35.2 GB -> 35.2 gigabytes, 85% -> 85 percent)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*GB\b", r"\1 gigabytes", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*MB\b", r"\1 megabytes", cleaned)
    cleaned = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", cleaned)

    # Apply pronunciation dictionary (longer keys first to avoid partial collisions)
    merged = dict(DEFAULT_PRONUNCIATIONS)
    if pronunciations:
        merged.update(pronunciations)
    for term in sorted(merged.keys(), key=len, reverse=True):
        spoken = merged[term]
        cleaned = re.sub(rf"\b{re.escape(term)}\b", spoken, cleaned, flags=re.IGNORECASE)

    # Normalize line breaks to gentle pauses and collapse excess spaces
    cleaned = re.sub(r"\s*\n+\s*", ". ", cleaned)
    cleaned = re.sub(r"\.\s*\.", ".", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def find_kokoro_files(data_dir: Path | None = None) -> tuple[Path, Path] | None:
    """Locate kokoro-v1.0.onnx and voices-v1.0.bin in local or Application Support model folders."""
    search_dirs: list[Path] = []
    if data_dir is not None:
        search_dirs.extend([data_dir / "models", data_dir])
    app_support = Path.home() / "Library" / "Application Support" / "Edith"
    search_dirs.extend([app_support / "models", app_support])
    project_root = Path(__file__).resolve().parent.parent
    search_dirs.extend([project_root / "models", project_root])

    for d in search_dirs:
        try:
            model_p = d / "kokoro-v1.0.onnx"
            voices_p = d / "voices-v1.0.bin"
            if model_p.exists() and voices_p.exists():
                return model_p, voices_p
        except OSError:
            continue
    return None


def get_kokoro_instance(data_dir: Path | None = None) -> Any | None:
    """Load and cache the local Kokoro neural TTS engine if installed and model files exist."""
    files = find_kokoro_files(data_dir)
    if files is None:
        return None
    model_p, voices_p = files
    if _KOKORO_CACHE["instance"] is not None and _KOKORO_CACHE["path"] == str(model_p):
        return _KOKORO_CACHE["instance"]
    try:
        from kokoro_onnx import Kokoro  # type: ignore

        inst = Kokoro(str(model_p), str(voices_p))
        _KOKORO_CACHE["instance"] = inst
        _KOKORO_CACHE["path"] = str(model_p)
        return inst
    except Exception as exc:
        get_debug_logger().debug("Kokoro TTS unavailable: %s", exc)
        return None


def speak_text(
    text: str,
    *,
    voice: str = "Samantha",
    rate: int | None = 178,
    timeout: float = 30.0,
    engine: str = "auto",
    kokoro_voice: str = "af_heart",
    kokoro_speed: float = 0.96,
    pronunciations: dict[str, str] | None = None,
    data_dir: Path | None = None,
    language: str = "english",
    hindi_voice: str = "Lekha",
    hindi_kokoro_voice: str = "hf_alpha",
) -> bool:
    """Speak text aloud with refined pronunciation (local Kokoro neural TTS first, macOS `say` fallback).

    Automatically switches to Kokoro neural Hindi (`hf_alpha`, `lang='hi'`) or macOS `Lekha`
    whenever the spoken text contains Devanagari Hindi script.
    """
    cleaned = prepare_text_for_speech(text, pronunciations=pronunciations)
    if not cleaned:
        return False

    use_hindi_tts = has_devanagari(cleaned)
    active_kokoro_voice = hindi_kokoro_voice if use_hindi_tts else kokoro_voice
    active_kokoro_lang = "hi" if use_hindi_tts else "en-us"
    active_say_voice = hindi_voice if use_hindi_tts else voice

    # 1. Prefer local neural Kokoro TTS when available for human-like refined pronunciation
    if engine in ("auto", "kokoro"):
        kokoro = get_kokoro_instance(data_dir)
        if kokoro is not None:
            try:
                import sounddevice as sd  # type: ignore

                samples, sr = kokoro.create(
                    cleaned,
                    voice=active_kokoro_voice,
                    speed=kokoro_speed,
                    lang=active_kokoro_lang,
                )
                sd.play(samples, sr)
                sd.wait()
                return True
            except Exception as exc:
                get_debug_logger().debug("Kokoro playback failed, falling back to say: %s", exc)

    # 2. Fallback: refined macOS `say` with measured rate
    cmd = ["say"]
    if active_say_voice:
        cmd.extend(["-v", active_say_voice])
    if rate is not None:
        cmd.extend(["-r", str(rate)])
    cmd.append(cleaned)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        get_agent_logger().warning("macOS `say` timed out after %.0fs.", timeout)
        return False
    except FileNotFoundError:
        get_agent_logger().warning("macOS `say` command not found.")
        return False


class LocalSTT:
    """Local Speech-to-Text backed by faster-whisper with timeout enforcement."""

    def __init__(self, config: EdithConfig, *, model_instance: Any | None = None) -> None:
        self.config = config
        self._model = model_instance
        self._injected_model = model_instance is not None
        self._loaded_model_size: str | None = None
        self._voice_cfg = config.raw.get("voice", {})

    def _ensure_model(self) -> Any:
        voice_cfg = self.config.raw.get("voice", {})
        model_size = str(voice_cfg.get("stt_model", "base"))
        # If Hindi or Hinglish/Auto is active, ensure we don't use an English-only (.en) Whisper model
        conv_lang = get_conversation_language(self.config)
        if conv_lang in ("hindi", "hinglish") and model_size.endswith(".en"):
            model_size = model_size[:-3] or "small"

        if self._model is not None and (self._injected_model or self._loaded_model_size == model_size):
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `pip install faster-whisper`."
            ) from exc
        device = voice_cfg.get("stt_device", "cpu")
        compute_type = voice_cfg.get("stt_compute_type", "int8")
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        self._loaded_model_size = model_size
        return self._model

    @staticmethod
    def _load_wav_float32(audio_path: str | Path) -> Any:
        """Read a mono 16-bit PCM WAV into a float32 numpy array (bypasses PyAV/FFmpeg)."""
        try:
            import numpy as np  # type: ignore

            with wave.open(str(audio_path), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                if sampwidth != 2:
                    return str(audio_path)
                raw = wf.readframes(wf.getnframes())
            pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if channels > 1:
                pcm = pcm.reshape(-1, channels).mean(axis=1)
            if rate != 16000 and len(pcm) > 0:
                target_len = max(1, int(round(len(pcm) * 16000 / rate)))
                x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
                x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
                pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
            return pcm
        except Exception:
            return str(audio_path)

    def _build_initial_prompt(self) -> str:
        """Build a domain prompt so Whisper accurately recognizes 'Edith', contacts, apps, and bots."""
        terms = [
            self.config.wake_phrase,
            self.config.agent_name,
            "Safari",
            "Nicegram",
            "WhatsApp",
            "Telegram",
            "Termius",
            "Antigravity",
            "Antigravity IDE",
            "Brave Browser",
            "Google Chrome",
            "Chrome",
            "Notes",
            "Touch ID",
            "busy mode",
            "deep voice",
            "heavy voice",
            "normal voice",
            "system status",
        ]
        terms.extend(self.config.raw.get("bots", {}).keys())
        terms.extend(self.config.raw.get("phone", {}).get("allowed_contacts", {}).keys())
        terms.extend(self.config.raw.get("messaging", {}).get("allowed_contacts", {}).keys())
        terms.extend(self.config.raw.get("phone", {}).get("allowed_shortcuts", []))
        deduped = list(dict.fromkeys(str(t) for t in terms if t))
        conv_lang = get_conversation_language(self.config)
        if conv_lang in ("hindi", "hinglish"):
            return (
                "हे एडिथ, एडिथ, हिंदी में बात करो, English में बात करो, Hinglish. "
                "Commands for " + ", ".join(deduped[:25]) + "."
            )
        return "Commands for " + ", ".join(deduped[:30]) + "."

    def transcribe_file(self, audio_path: str | Path, *, use_vad: bool = False) -> str:
        """Transcribe a local audio file within config.timeout('stt') with refined accuracy."""
        timeout = self.config.timeout("stt")
        model = self._ensure_model()
        audio_input = self._load_wav_float32(audio_path)
        voice_cfg = self.config.raw.get("voice", {})
        beam_size = int(voice_cfg.get("stt_beam_size", 5))
        language = get_stt_language_code(self.config)
        initial_prompt = self._build_initial_prompt()

        def _do_transcribe() -> str:
            try:
                segments, _info = model.transcribe(
                    audio_input,
                    beam_size=beam_size,
                    language=language,
                    vad_filter=use_vad,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.65,
                    initial_prompt=initial_prompt,
                )
            except TypeError:
                # Compatibility with minimal mock models in unit tests
                segments, _info = model.transcribe(audio_input, beam_size=beam_size)
            except Exception as exc:
                if "silero_vad" in str(exc) or "NO_SUCHFILE" in str(exc):
                    segments, _info = model.transcribe(
                        audio_input,
                        beam_size=beam_size,
                        language=language,
                        vad_filter=False,
                        condition_on_previous_text=False,
                        initial_prompt=initial_prompt,
                    )
                else:
                    raise
            return " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_do_transcribe)
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError as exc:
                msg = f"Speech recognition timed out after {timeout:.0f}s."
                get_agent_logger().error(msg)
                raise TimeoutError(msg) from exc


class WakeWordDetector:
    """Local wake word detector using openWakeWord with transcript fallback."""

    def __init__(self, config: EdithConfig, *, oww_model: Any | None = None) -> None:
        self.config = config
        self._voice_cfg = config.raw.get("voice", {})
        self.threshold = float(self._voice_cfg.get("wake_word_threshold", 0.5))
        self.wake_phrase = config.wake_phrase
        self._oww = oww_model

    def _ensure_oww(self) -> Any:
        if self._oww is not None:
            return self._oww
        try:
            from openwakeword.model import Model as OWWModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "openWakeWord is not installed. Run `pip install openwakeword`."
            ) from exc
        model_name = self._voice_cfg.get("wake_word_model", "hey_jarvis")
        self._oww = OWWModel(wakeword_models=[model_name])
        return self._oww

    def detect_audio_frame(self, pcm_int16_frame: Any) -> bool:
        """Return True if openWakeWord score on an audio chunk exceeds threshold."""
        oww = self._ensure_oww()
        scores: dict[str, float] = oww.predict(pcm_int16_frame)
        return any(float(score) >= self.threshold for score in scores.values())

    def extract_command_from_transcript(self, transcript: str) -> str | None:
        """Check for wake phrase ('Hey Edith', phonetic variants, or 'Edith') and return the trailing command."""
        text = transcript.strip()
        if not text:
            return None
        patterns = [
            re.escape(self.wake_phrase),
            re.escape(self.config.agent_name),
            r"(?:hey|hi|okay|ok)\s+edit(?:h)?",
            r"(?:hey|hi|okay|ok)\s+edie",
            r"(?:hey|hi|okay|ok)\s+adith",
            r"(?:hey|hi|okay|ok)\s+idith",
            r"(?:hey|hi|okay|ok)\s+eat\s+it",
            r"(?:हे|हाय|ओके|सुनो|अरे)\s+(?:एडिथ|ईडिथ|एडिट|आदिथ)",
            r"एडिथ",
            r"ईडिथ",
            r"edit(?:h)?",
            r"adith",
        ]
        # Allow optional brief filler or punctuation before the wake phrase
        regex = re.compile(rf"^(?:(?:uh|um|so|and|अरे|सुनो)[\s,]+)?(?:{'|'.join(patterns)})[\s,.:!?।-]+(.+)$", re.IGNORECASE)
        match = regex.match(text)
        if match:
            return match.group(1).strip()
        return None

    def is_wake_word_only(self, transcript: str) -> bool:
        """Return True if the user only said the wake phrase ('Hey Edith' / 'हे एडिथ') with no command yet."""
        text = re.sub(r"[^a-zA-Z\u0900-\u097F\s]", "", transcript).strip().lower()
        return text in {
            self.wake_phrase.lower(),
            self.config.agent_name.lower(),
            "hey edit",
            "hi edith",
            "hi edit",
            "okay edith",
            "ok edith",
            "hey edie",
            "hey adith",
            "hey idith",
            "adith",
            "edit",
            "हे एडिथ",
            "हाय एडिथ",
            "ओके एडिथ",
            "सुनो एडिथ",
            "एडिथ",
            "ईडिथ",
        }


class SpeakerVerifier:
    """Resemblyzer-based speaker verification (convenience filter ONLY — NEVER security auth)."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        encoder: Any | None = None,
    ) -> None:
        self.config = config
        self._voice_cfg = config.raw.get("voice", {})
        self.threshold = float(self._voice_cfg.get("speaker_threshold", 0.72))
        raw_vp = self._voice_cfg.get("voiceprint_path", "voiceprint.npy")
        vp_path = Path(raw_vp).expanduser()
        self.voiceprint_path = vp_path if vp_path.is_absolute() else (config.data_dir / vp_path)
        self._encoder = encoder
        self._cached_voiceprint: list[float] | None = None

    def _ensure_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from resemblyzer import VoiceEncoder  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Resemblyzer is not installed. Run `pip install resemblyzer`."
            ) from exc
        self._encoder = VoiceEncoder()
        return self._encoder

    def _embed_wav(self, wav_path: str | Path) -> list[float]:
        encoder = self._ensure_encoder()
        if hasattr(encoder, "embed_file"):
            vec = encoder.embed_file(str(wav_path))
            return [float(x) for x in vec]
        from resemblyzer import preprocess_wav  # type: ignore

        wav = preprocess_wav(Path(wav_path))
        vec = encoder.embed_utterance(wav)
        return [float(x) for x in vec]

    def enroll_from_files(self, sample_paths: list[str | Path]) -> Path:
        """Average embeddings from multiple user recordings and persist voiceprint."""
        if not sample_paths:
            raise ValueError("Provide at least one audio sample to enroll your voiceprint.")
        embeddings = [self._embed_wav(p) for p in sample_paths]
        dim = len(embeddings[0])
        mean_vec = [
            sum(emb[i] for emb in embeddings) / len(embeddings)
            for i in range(dim)
        ]
        self.save_voiceprint(mean_vec)
        return self.voiceprint_path

    def save_voiceprint(self, vector: Sequence[float]) -> Path:
        self.voiceprint_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import numpy as np  # type: ignore

            np.save(str(self.voiceprint_path), np.asarray(vector, dtype=np.float32))
        except ImportError:
            # Pure-Python JSON fallback if numpy isn't present
            import json

            self.voiceprint_path.write_text(json.dumps(list(vector)), encoding="utf-8")
        self._cached_voiceprint = [float(x) for x in vector]
        return self.voiceprint_path

    def load_voiceprint(self) -> list[float] | None:
        if self._cached_voiceprint is not None:
            return self._cached_voiceprint
        if not self.voiceprint_path.exists():
            return None
        try:
            import numpy as np  # type: ignore

            arr = np.load(str(self.voiceprint_path))
            self._cached_voiceprint = [float(x) for x in arr.tolist()]
            return self._cached_voiceprint
        except Exception:
            import json

            data = json.loads(self.voiceprint_path.read_text(encoding="utf-8"))
            self._cached_voiceprint = [float(x) for x in data]
            return self._cached_voiceprint

    def verify_file(self, wav_path: str | Path) -> tuple[bool, float]:
        """Compare utterance against enrolled voiceprint. Convenience filter ONLY."""
        enrolled = self.load_voiceprint()
        if enrolled is None:
            # If user hasn't enrolled yet, allow through (convenience filter)
            return True, 1.0
        candidate = self._embed_wav(wav_path)
        score = cosine_similarity(enrolled, candidate)
        return score >= self.threshold, score


@dataclass
class VoiceTurnResult:
    accepted: bool
    speaker_score: float
    transcript: str
    command: str
    reply: str
    spoken: bool


class VoiceAssistant:
    """End-to-end local voice loop: wake word -> speaker filter -> STT -> Agent -> macOS say."""

    def __init__(
        self,
        config: EdithConfig,
        agent: Any,
        *,
        stt: LocalSTT | None = None,
        wake_detector: WakeWordDetector | None = None,
        speaker_verifier: SpeakerVerifier | None = None,
        speak_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self.agent = agent
        self.stt = stt or LocalSTT(config)
        self.wake_detector = wake_detector or WakeWordDetector(config)
        self.speaker_verifier = speaker_verifier or SpeakerVerifier(config)
        self._voice_cfg = config.raw.get("voice", {})
        if speak_fn is not None:
            self._speak = speak_fn
        else:
            def _dynamic_speak(txt: str) -> bool:
                vcfg = self.config.raw.get("voice", {})
                return speak_text(
                    txt,
                    voice=str(vcfg.get("tts_voice", "Samantha")),
                    rate=int(vcfg.get("tts_rate", 178)),
                    engine=str(vcfg.get("tts_engine", "auto")),
                    kokoro_voice=str(vcfg.get("kokoro_voice", "af_heart")),
                    kokoro_speed=float(vcfg.get("kokoro_speed", 0.96)),
                    pronunciations=vcfg.get("pronunciations"),
                    data_dir=self.config.data_dir,
                    language=get_conversation_language(self.config),
                    hindi_voice=str(vcfg.get("hindi_tts_voice", "Lekha")),
                    hindi_kokoro_voice=str(vcfg.get("hindi_kokoro_voice", "hf_alpha")),
                )

            self._speak = _dynamic_speak
        self.muted = False
        self._stop_event = threading.Event()
        self._log = get_agent_logger()
        self._debug = get_debug_logger()

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        self._log.info("Microphone muted=%s", muted)

    def stop(self) -> None:
        self._stop_event.set()

    def process_audio_file(
        self,
        audio_path: str | Path,
        *,
        push_to_talk: bool = False,
        require_wake_word_in_transcript: bool = True,
    ) -> VoiceTurnResult:
        """Process a recorded utterance through speaker filter, STT, Agent (with Touch ID), and TTS."""
        if self.muted:
            return VoiceTurnResult(
                accepted=False,
                speaker_score=0.0,
                transcript="",
                command="",
                reply="Microphone is muted.",
                spoken=False,
            )

        # 1. Speaker verification (convenience filter only — NEVER replaces Touch ID!)
        verify_enabled = bool(self._voice_cfg.get("speaker_verification_enabled", True))
        score = 1.0
        if verify_enabled and self.speaker_verifier.load_voiceprint() is not None:
            matched, score = self.speaker_verifier.verify_file(audio_path)
            if not matched:
                self._log.info(
                    "Voice ignored: speaker score %.3f below threshold %.3f.",
                    score,
                    self.speaker_verifier.threshold,
                )
                return VoiceTurnResult(
                    accepted=False,
                    speaker_score=score,
                    transcript="",
                    command="",
                    reply="Unrecognized speaker ignored.",
                    spoken=False,
                )

        # 2. Transcribe locally with faster-whisper
        transcript = self.stt.transcribe_file(audio_path)
        self._debug.debug("STT transcript: %r", transcript)
        if not transcript:
            return VoiceTurnResult(
                accepted=False,
                speaker_score=score,
                transcript="",
                command="",
                reply="",
                spoken=False,
            )

        # 3. Extract command (wake word required unless push-to-talk)
        if push_to_talk or not require_wake_word_in_transcript:
            extracted = self.wake_detector.extract_command_from_transcript(transcript)
            command = extracted if extracted is not None else transcript
        else:
            command = self.wake_detector.extract_command_from_transcript(transcript) or ""
            if not command:
                return VoiceTurnResult(
                    accepted=False,
                    speaker_score=score,
                    transcript=transcript,
                    command="",
                    reply="",
                    spoken=False,
                )

        # 4. Run through Agent loop (dangerous tools STILL enforce Phase 4 Touch ID!)
        reply = self.agent.handle_message(command)

        # 5. Reply aloud via macOS `say`
        spoken = self._speak(reply)
        return VoiceTurnResult(
            accepted=True,
            speaker_score=score,
            transcript=transcript,
            command=command,
            reply=reply,
            spoken=spoken,
        )


def check_and_request_mic_permission() -> tuple[bool, str]:
    """Check macOS Microphone TCC status and trigger native prompt if not yet decided."""
    try:
        import AVFoundation  # type: ignore

        status = int(
            AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
                AVFoundation.AVMediaTypeAudio
            )
        )
        if status == 3:  # Authorized
            return True, "Authorized"
        if status == 0:  # NotDetermined -> trigger macOS permission prompt
            done = threading.Event()
            box = {"granted": False}

            def _cb(granted: bool) -> None:
                box["granted"] = bool(granted)
                done.set()

            AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
                AVFoundation.AVMediaTypeAudio, _cb
            )
            done.wait(timeout=15)
            if box["granted"]:
                return True, "Authorized"
            return False, "Microphone access was denied in the macOS prompt."
        # 1 = Restricted, 2 = Denied
        return (
            False,
            "macOS Microphone permission is DENIED for this app/terminal. "
            "Open System Settings -> Privacy & Security -> Microphone, turn ON "
            "Antigravity IDE / Terminal / Edith, then restart the app.",
        )
    except ImportError:
        return True, "AVFoundation not installed; skipping TCC check"


def record_microphone_wav(duration_seconds: float = 5.0, sample_rate: int = 16000) -> Path:
    """Record a short mono 16kHz WAV clip from the Mac microphone using sounddevice."""
    ok, reason = check_and_request_mic_permission()
    if not ok:
        raise PermissionError(reason)

    try:
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Audio recording requires sounddevice and numpy (`pip install sounddevice numpy`)."
        ) from exc

    frames = int(duration_seconds * sample_rate)
    audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="int16")
    sd.wait()

    arr = np.asarray(audio, dtype=np.int16)
    peak = int(np.max(np.abs(arr))) if arr.size else 0
    if peak < 20:
        get_agent_logger().warning("Microphone recording was silent (peak=%d).", peak)
        print(
            "[Audio Warning] Recorded silence (peak=0). "
            "Check System Settings -> Privacy & Security -> Microphone and Sound -> Input."
        )

    tmp = tempfile.NamedTemporaryFile(prefix="edith_rec_", suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(arr.tobytes())
    return Path(tmp.name)


_WHISPER_HALLUCINATIONS = {
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "subscribe",
    "bye",
    "goodbye",
    "you",
    "mbc",
    "amara.org",
    "subtitles by",
}

_QUIET_COMMAND_RE = re.compile(
    r"(?:\b(?:shut\s+up|be\s+quiet|keep\s+quiet|stop\s+listening|go\s+to\s+sleep|mute\s+yourself|quiet\s+down|never\s+mind|chup\s+raho|chup\s+ho\s+jao)\b"
    r"|चुप\s+रहो|चुप\s+हो\s+जाओ|शांत\s+रहो|सुनना\s+बंद\s+करो)",
    re.IGNORECASE,
)


def _is_whisper_hallucination(text: str) -> bool:
    if has_devanagari(text):
        dev = re.sub(r"[^\u0900-\u097F]", "", text)
        return len(dev) <= 1
    norm = re.sub(r"[^a-z\s.]", "", text.strip().lower()).strip(" .")
    return norm in _WHISPER_HALLUCINATIONS or len(norm) <= 1


class HandsFreeVoiceLoop:
    """Continuous background wake-word voice loop for hands-free Edith.app operation.

    - Continuously listens to the Mac microphone with lightweight energy VAD.
    - When speech ends, transcribes locally with faster-whisper and checks for
      'Hey Edith' / 'Edith' (or immediate follow-up after saying 'Hey Edith').
    - Pauses mic capture while Edith speaks so she never triggers herself.
    - Safe tools execute immediately in normal mode; dangerous actions ALWAYS
      pop the macOS Touch ID fingerprint gate.
    """

    def __init__(
        self,
        voice_assistant: VoiceAssistant,
        *,
        sample_rate: int = 16000,
        chunk_ms: int = 100,
        silence_seconds: float = 1.0,
        max_utterance_seconds: float = 12.0,
        speech_rms_threshold: float = 160.0,
        conversation_window_seconds: float = 14.0,
        on_status: Callable[[str], None] | None = None,
        on_turn: Callable[[VoiceTurnResult], None] | None = None,
    ) -> None:
        self.va = voice_assistant
        self.sample_rate = sample_rate
        self.chunk_frames = int(sample_rate * chunk_ms / 1000)
        self.silence_chunks = max(2, int(silence_seconds * 1000 / chunk_ms))
        self.max_chunks = max(10, int(max_utterance_seconds * 1000 / chunk_ms))
        self.speech_rms_threshold = speech_rms_threshold
        self.conversation_window_seconds = conversation_window_seconds
        self._on_status = on_status or (lambda _: None)
        self._on_turn = on_turn or (lambda _: None)
        self._stop_event = threading.Event()
        self._pause_capture = threading.Event()
        self._thread: threading.Thread | None = None
        self._awaiting_followup_until: float = 0.0
        self._snooze_until: float = 0.0
        self._log = get_agent_logger()

    @staticmethod
    def _play_chime() -> None:
        try:
            subprocess.Popen(
                ["afplay", "/System/Library/Sounds/Tink.aiff"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def start(self) -> bool:
        """Start continuous hands-free listening in a background daemon thread."""
        if self.is_running:
            return True
        ok, reason = check_and_request_mic_permission()
        if not ok:
            self._log.warning("Hands-free voice loop not started: %s", reason)
            self._on_status("mic_denied")
            return False
        self._stop_event.clear()
        self._pause_capture.clear()
        self._thread = threading.Thread(target=self._run_loop, name="edith-handsfree", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._on_status("stopped")

    def handle_recorded_wav(self, wav_path: Path) -> VoiceTurnResult | None:
        """Process a captured utterance, supporting both 'Hey Edith <cmd>' and two-step 'Hey Edith'."""
        import time as _time

        now = _time.monotonic()
        if now < self._snooze_until:
            return None
        in_followup = now <= self._awaiting_followup_until

        # Pause mic capture while processing & speaking so Edith never hears herself
        self._pause_capture.set()
        self._on_status("thinking")
        try:
            transcript = self.va.stt.transcribe_file(wav_path)
            if not transcript or _is_whisper_hallucination(transcript):
                return None

            # Instant quiet/snooze command (never let Edith keep talking when user asks her to be quiet!)
            if _QUIET_COMMAND_RE.search(transcript):
                self._awaiting_followup_until = 0.0
                mins_match = re.search(r"(\d+)\s*min", transcript, re.IGNORECASE)
                if mins_match:
                    mins = max(1, min(int(mins_match.group(1)), 120))
                    self._snooze_until = _time.monotonic() + (mins * 60)
                    self._log.info("Edith snoozed voice listening for %d minute(s).", mins)
                else:
                    self._log.info("Edith ended conversational listening on user quiet request.")
                return None

            if not in_followup:
                if self.va.wake_detector.is_wake_word_only(transcript):
                    self._play_chime()
                    self._awaiting_followup_until = _time.monotonic() + self.conversation_window_seconds
                    self._on_status("speaking")
                    wake_ack = (
                        "जी, मैं सुन रही हूँ।"
                        if get_conversation_language(self.va.config) == "hindi"
                        else "Yes? I am listening."
                    )
                    self.va._speak(wake_ack)
                    return VoiceTurnResult(
                        accepted=True,
                        speaker_score=1.0,
                        transcript=transcript,
                        command="",
                        reply=wake_ack,
                        spoken=True,
                    )
                cmd = self.va.wake_detector.extract_command_from_transcript(transcript)
                if not cmd:
                    return None
                self._play_chime()
            else:
                extracted = self.va.wake_detector.extract_command_from_transcript(transcript)
                cmd = extracted if extracted is not None else transcript

            # Optional speaker filter (convenience only — Touch ID still protects dangerous actions)
            verify_enabled = bool(self.va._voice_cfg.get("speaker_verification_enabled", True))
            score = 1.0
            if verify_enabled and self.va.speaker_verifier.load_voiceprint() is not None:
                matched, score = self.va.speaker_verifier.verify_file(wav_path)
                if not matched:
                    return None

            # Instant language switch for standalone switch commands (compound requests go to Agent)
            target_lang = detect_language_switch_command(cmd)
            if target_lang is not None and len(cmd.split()) <= 7 and " and " not in cmd.lower() and " और " not in cmd:
                _canonical, reply = set_conversation_language(self.va.config, target_lang)
                if hasattr(self.va.agent, "refresh_system_prompt"):
                    self.va.agent.refresh_system_prompt()
            else:
                reply = self.va.agent.handle_message(cmd)

            self._on_status("speaking")
            spoken = self.va._speak(reply)

            low_cmd = cmd.lower()
            if any(
                w in low_cmd
                for w in (
                    "thank you",
                    "thanks",
                    "that's all",
                    "nothing else",
                    "shukriya",
                    "dhanyawad",
                    "bas itna hi",
                    "धन्यवाद",
                    "शुक्रिया",
                    "बस इतना ही",
                )
            ):
                self._awaiting_followup_until = 0.0
            else:
                self._awaiting_followup_until = _time.monotonic() + self.conversation_window_seconds

            res = VoiceTurnResult(
                accepted=True,
                speaker_score=score,
                transcript=transcript,
                command=cmd,
                reply=reply,
                spoken=spoken,
            )
            self._on_turn(res)
            return res
        finally:
            _time.sleep(0.35)  # brief echo cooldown after speaking
            self._pause_capture.clear()
            if not self._stop_event.is_set():
                self._on_status("listening")

    def _run_loop(self) -> None:
        import collections
        import queue
        import time as _time

        try:
            import numpy as np  # type: ignore
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            self._log.error("Hands-free voice requires sounddevice and numpy: %s", exc)
            self._on_status("error")
            return

        # Preload Whisper STT model once so wake responses are instant
        self._on_status("loading")
        try:
            self.va.stt._ensure_model()
        except Exception as exc:
            self._log.error("Failed to load local Whisper model: %s", exc)
            self._on_status("error")
            return

        audio_q: queue.Queue[Any] = queue.Queue(maxsize=150)

        def _audio_cb(indata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
            if self._stop_event.is_set() or self._pause_capture.is_set() or self.va.muted:
                return
            try:
                audio_q.put_nowait(indata.copy())
            except queue.Full:
                pass

        self._on_status("listening")
        self._log.info("Hands-free voice listener active. Say '%s' followed by a command.", self.va.config.wake_phrase)

        pre_roll: collections.deque[Any] = collections.deque(maxlen=6)
        noise_samples: collections.deque[float] = collections.deque(maxlen=25)
        recording: list[Any] = []
        in_speech = False
        silent_count = 0
        dynamic_threshold = self.speech_rms_threshold

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="int16",
                blocksize=self.chunk_frames,
                callback=_audio_cb,
            ):
                while not self._stop_event.is_set():
                    try:
                        chunk = audio_q.get(timeout=0.25)
                    except queue.Empty:
                        continue

                    if self.va.muted or self._pause_capture.is_set():
                        in_speech = False
                        recording.clear()
                        continue

                    arr = np.asarray(chunk, dtype=np.float32)
                    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0

                    if not in_speech:
                        pre_roll.append(chunk)
                        if rms < dynamic_threshold:
                            noise_samples.append(rms)
                            if len(noise_samples) >= 8:
                                ambient = sorted(noise_samples)[len(noise_samples) // 2]
                                dynamic_threshold = max(self.speech_rms_threshold, min(ambient * 2.4 + 40.0, 500.0))
                        if rms >= dynamic_threshold:
                            in_speech = True
                            silent_count = 0
                            recording = list(pre_roll)
                    else:
                        recording.append(chunk)
                        if rms < dynamic_threshold * 0.72:
                            silent_count += 1
                        else:
                            silent_count = 0

                        if silent_count >= self.silence_chunks or len(recording) >= self.max_chunks:
                            utterance = np.concatenate(recording, axis=0)
                            in_speech = False
                            silent_count = 0
                            recording = []
                            pre_roll.clear()

                            # Drain stale queue items while we process
                            while not audio_q.empty():
                                try:
                                    audio_q.get_nowait()
                                except queue.Empty:
                                    break

                            tmp = tempfile.NamedTemporaryFile(prefix="edith_hf_", suffix=".wav", delete=False)
                            tmp.close()
                            wav_path = Path(tmp.name)
                            try:
                                with wave.open(str(wav_path), "wb") as wf:
                                    wf.setnchannels(1)
                                    wf.setsampwidth(2)
                                    wf.setframerate(self.sample_rate)
                                    wf.writeframes(np.asarray(utterance, dtype=np.int16).tobytes())
                                self.handle_recorded_wav(wav_path)
                            except Exception as exc:
                                self._log.error("Hands-free voice turn error: %s", exc)
                            finally:
                                wav_path.unlink(missing_ok=True)
                                _time.sleep(0.05)
        except Exception as exc:
            self._log.error("Hands-free audio stream error: %s", exc)
            self._on_status("error")


def run_voice_cli(config: EdithConfig) -> None:
    """Interactive push-to-talk / voice enrollment CLI for Edith."""
    from mac_agent.agent import build_default_agent

    agent = build_default_agent(config)
    va = VoiceAssistant(config, agent)
    print(f"=== {config.agent_name} Voice Mode (Push-to-Talk & Wake Word) ===")
    print("Loading local speech-to-text model (first run downloads ~145 MB once, then works 100% offline)...")
    try:
        va.stt._ensure_model()
        print("Speech model ready.")
    except Exception as exc:
        print(f"[Warning] Could not preload speech model yet: {exc}")
    print("Press ENTER to record a 5s command, type 'enroll' to save your voiceprint, or 'quit' to exit.\n")

    while True:
        try:
            cmd = input("[ENTER=talk | enroll | quit]> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if cmd in ("quit", "exit"):
            break
        if cmd == "enroll":
            samples: list[Path] = []
            try:
                for idx in range(1, 4):
                    input(f"Sample {idx}/3: Press ENTER and say '{config.wake_phrase}, check my system status'...")
                    samples.append(record_microphone_wav(duration_seconds=4.0))
                vp = va.speaker_verifier.enroll_from_files(samples)
                print(f"Voiceprint saved to {vp} (convenience filter only; Touch ID still protects dangerous actions).")
            except Exception as exc:
                print(f"[Voice Enrollment Error] {exc}")
            finally:
                for p in samples:
                    p.unlink(missing_ok=True)
            continue

        wav_path: Path | None = None
        try:
            print("Listening for 5 seconds...")
            wav_path = record_microphone_wav(duration_seconds=5.0)
            res = va.process_audio_file(wav_path, push_to_talk=True)
            print(f"Heard: {res.transcript}")
            print(f"{config.agent_name}> {res.reply}\n")
        except Exception as exc:
            print(f"[Voice Error] {exc}\n")
        finally:
            if wav_path is not None:
                wav_path.unlink(missing_ok=True)
