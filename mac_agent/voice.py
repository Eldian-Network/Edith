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


def speak_text(
    text: str,
    *,
    voice: str = "Samantha",
    rate: int | None = None,
    timeout: float = 30.0,
) -> bool:
    """Speak text aloud on macOS using the built-in `say` command."""
    cleaned = text.strip()
    if not cleaned:
        return False
    cmd = ["say"]
    if voice:
        cmd.extend(["-v", voice])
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
        self._voice_cfg = config.raw.get("voice", {})

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `pip install faster-whisper`."
            ) from exc
        model_size = self._voice_cfg.get("stt_model", "base")
        device = self._voice_cfg.get("stt_device", "cpu")
        compute_type = self._voice_cfg.get("stt_compute_type", "int8")
        self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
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

    def transcribe_file(self, audio_path: str | Path) -> str:
        """Transcribe a local audio file within config.timeout('stt')."""
        timeout = self.config.timeout("stt")
        model = self._ensure_model()
        audio_input = self._load_wav_float32(audio_path)

        def _do_transcribe() -> str:
            segments, _info = model.transcribe(audio_input, beam_size=1)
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
        """Check for wake phrase ('Hey Edith' or 'Edith') and return the trailing command."""
        text = transcript.strip()
        if not text:
            return None
        patterns = [
            re.escape(self.wake_phrase),
            re.escape(self.config.agent_name),
        ]
        regex = re.compile(rf"^(?:{'|'.join(patterns)})[\s,.:!?-]+(.+)$", re.IGNORECASE)
        match = regex.match(text)
        if match:
            return match.group(1).strip()
        return None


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
        tts_voice = self._voice_cfg.get("tts_voice", "Samantha")
        self._speak = speak_fn or (lambda txt: speak_text(txt, voice=tts_voice))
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
