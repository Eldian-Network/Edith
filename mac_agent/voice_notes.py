"""Phase 10: Voice Notes in Edith's Own Voice + Pitch-Shifting Voice Changer.

Part 1 — Voice Notes in Edith's Own Voice:
- Uses free local TTS (Piper CLI or Kokoro ONNX when installed, with macOS `say`
  WAV synthesis as guaranteed built-in local fallback).
- STRICT RULE: Zero voice cloning. Edith NEVER imitates the user or any other
  real person — she speaks strictly in her own single natural assistant voice.

Part 2 — Prank Voice Changer for Telegram Voice Chats:
- Routes microphone -> local pitch shifter (`pedalboard.PitchShift`) -> BlackHole
  virtual audio cable (`BlackHole 2ch`).
- Presets are generic pitch shifts of the user's own voice ONLY:
  * normal (0.0 semitones)
  * deep   (-3.5 semitones)
  * heavy  (-6.0 semitones)
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from mac_agent.config import EdithConfig
from mac_agent.language import has_devanagari
from mac_agent.logging_setup import get_agent_logger
from mac_agent.tools import ToolRegistry, ToolSpec
from mac_agent.voice import get_kokoro_instance, prepare_text_for_speech


@dataclass(frozen=True)
class VoiceChangerPreset:
    name: str
    semitones: float
    low_shelf_db: float
    description: str


VOICE_CHANGER_PRESETS: dict[str, VoiceChangerPreset] = {
    "normal": VoiceChangerPreset(
        name="normal",
        semitones=0.0,
        low_shelf_db=0.0,
        description="Unmodified natural microphone audio.",
    ),
    "deep": VoiceChangerPreset(
        name="deep",
        semitones=-3.5,
        low_shelf_db=2.0,
        description="Generic deeper version of your own voice (-3.5 semitones).",
    ),
    "heavy": VoiceChangerPreset(
        name="heavy",
        semitones=-6.0,
        low_shelf_db=4.5,
        description="Generic heavy bass version of your own voice (-6.0 semitones).",
    ),
}


class VoiceNoteGenerator:
    """Generates local audio voice notes in Edith's own fixed assistant voice (NO voice cloning)."""

    def __init__(
        self,
        config: EdithConfig,
        *,
        cmd_runner: Callable[[list[str], float], subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.config = config
        self._cmd_runner = cmd_runner or self._default_runner
        voice_cfg = config.raw.get("voice", {})
        raw_dir = voice_cfg.get("voice_note_dir", "voice_notes")
        p = Path(raw_dir).expanduser()
        self.output_dir = p if p.is_absolute() else (config.data_dir / p)
        self.tts_voice = str(voice_cfg.get("tts_voice", "Samantha"))
        self.engine = str(voice_cfg.get("voice_note_engine", "auto")).lower()
        self.piper_model = str(voice_cfg.get("piper_model", "")).strip()
        self._log = get_agent_logger()

    @staticmethod
    def _default_runner(cmd: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

    def _safe_output_path(self, filename: str = "") -> Path:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if filename.strip():
            stem = re.sub(r"[^a-zA-Z0-9_-]", "_", Path(filename).stem)[:60]
        else:
            stem = f"edith_note_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return (self.output_dir / f"{stem}.wav").resolve()

    def generate(self, text: str, filename: str = "") -> Path:
        """Synthesize text into a playable WAV voice note in Edith's own refined voice."""
        voice_cfg = self.config.raw.get("voice", {})
        cleaned = prepare_text_for_speech(text, pronunciations=voice_cfg.get("pronunciations"))
        if not cleaned:
            raise ValueError("Voice note text must not be empty.")
        out_path = self._safe_output_path(filename)

        # 1. Try Piper CLI if configured and installed
        piper_bin = shutil.which("piper")
        if self.engine in ("auto", "piper") and piper_bin and self.piper_model and Path(self.piper_model).exists():
            proc = subprocess.run(
                [piper_bin, "--model", self.piper_model, "--output_file", str(out_path)],
                input=cleaned,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode == 0 and out_path.exists():
                self._log.info("Generated Edith voice note via Piper: %s", out_path)
                return out_path

        # 2. Try Kokoro neural ONNX TTS for studio-quality pronunciation
        use_hindi = has_devanagari(cleaned)
        if self.engine in ("auto", "kokoro"):
            kokoro = get_kokoro_instance(self.config.data_dir)
            if kokoro is not None:
                try:
                    import soundfile as sf  # type: ignore

                    kvoice = str(
                        voice_cfg.get("hindi_kokoro_voice", "hf_alpha")
                        if use_hindi
                        else voice_cfg.get("kokoro_voice", "af_heart")
                    )
                    klang = "hi" if use_hindi else "en-us"
                    kspeed = float(voice_cfg.get("kokoro_speed", 0.96))
                    samples, sr = kokoro.create(cleaned, voice=kvoice, speed=kspeed, lang=klang)
                    sf.write(str(out_path), samples, sr)
                    self._log.info("Generated Edith voice note via Kokoro (%s): %s", kvoice, out_path)
                    return out_path
                except Exception:
                    pass

        # 3. Guaranteed built-in macOS local synthesis via `say` -> WAV
        tts_rate = str(int(voice_cfg.get("tts_rate", 178)))
        say_voice = str(voice_cfg.get("hindi_tts_voice", "Lekha")) if use_hindi else self.tts_voice
        cmd = [
            "say",
            "-v",
            say_voice,
            "-r",
            tts_rate,
            "-o",
            str(out_path),
            "--data-format=LEI16@22050",
            cleaned,
        ]
        proc = self._cmd_runner(cmd, 30.0)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip() or f"say exited with {proc.returncode}"
            raise RuntimeError(f"Failed to synthesize Edith voice note: {err}")
        self._log.info("Generated Edith voice note via macOS say: %s", out_path)
        return out_path


class VoiceChangerPipeline:
    """Real-time microphone -> pitch-shift (`pedalboard`) -> BlackHole virtual audio cable."""

    def __init__(self, config: EdithConfig) -> None:
        self.config = config
        vc_cfg = config.raw.get("voice", {}).get("voice_changer", {})
        initial = str(vc_cfg.get("preset", "normal")).lower()
        self.preset_name = initial if initial in VOICE_CHANGER_PRESETS else "normal"
        self.output_device = str(vc_cfg.get("output_device", "BlackHole 2ch"))
        self.sample_rate = int(vc_cfg.get("sample_rate", 44100))
        self._lock = threading.Lock()
        self._stream: Any | None = None
        self._running = False
        self._board: Any | None = None
        self._log = get_agent_logger()

    @property
    def active_preset(self) -> VoiceChangerPreset:
        with self._lock:
            return VOICE_CHANGER_PRESETS[self.preset_name]

    @property
    def is_running(self) -> bool:
        return self._running

    def _build_pedalboard(self, preset: VoiceChangerPreset) -> Any | None:
        if preset.semitones == 0.0:
            return None
        try:
            from pedalboard import LowShelfFilter, Pedalboard, PitchShift  # type: ignore

            effects: list[Any] = [PitchShift(semitones=preset.semitones)]
            if preset.low_shelf_db > 0:
                effects.append(LowShelfFilter(cutoff_frequency_hz=180.0, gain_db=preset.low_shelf_db))
            return Pedalboard(effects)
        except ImportError:
            return None

    def set_preset(self, preset_name: str) -> str:
        """Switch voice changer preset ('normal', 'deep', or 'heavy')."""
        clean = preset_name.strip().lower()
        if clean not in VOICE_CHANGER_PRESETS:
            allowed = ", ".join(sorted(VOICE_CHANGER_PRESETS.keys()))
            raise ValueError(f"Invalid voice changer preset '{preset_name}'. Allowed: {allowed}")
        preset = VOICE_CHANGER_PRESETS[clean]
        with self._lock:
            self.preset_name = clean
            self._board = self._build_pedalboard(preset)
        # Persist preference
        vc_cfg = self.config.raw.setdefault("voice", {}).setdefault("voice_changer", {})
        vc_cfg["preset"] = clean
        self.config.save()
        self._log.info("Voice changer preset set to '%s' (%+.1f semitones).", clean, preset.semitones)
        return f"Voice changer set to '{clean}' ({preset.description}). Output device: {self.output_device}."

    def process_chunk(self, audio_chunk: Any) -> Any:
        """Apply current pitch-shift preset to an audio buffer (float32 samples)."""
        with self._lock:
            preset = VOICE_CHANGER_PRESETS[self.preset_name]
            board = self._board
        if preset.semitones == 0.0:
            return audio_chunk
        if board is not None:
            return board(audio_chunk, self.sample_rate)
        # Lightweight deterministic fallback when pedalboard is not installed:
        # simple pitch-lowering resample + pad/truncate to keep frame length identical
        factor = 2.0 ** (preset.semitones / 12.0)  # < 1.0 lowers pitch
        if isinstance(audio_chunk, list):
            n = len(audio_chunk)
            return [audio_chunk[min(int(i * factor), n - 1)] for i in range(n)]
        return audio_chunk

    def find_blackhole_device_index(self) -> int | None:
        """Find BlackHole virtual output device index in sounddevice."""
        try:
            import sounddevice as sd  # type: ignore

            devices = sd.query_devices()
            target = self.output_device.lower()
            for idx, dev in enumerate(devices):
                name = str(dev.get("name", "")).lower()
                if target in name and int(dev.get("max_output_channels", 0)) > 0:
                    return idx
            return None
        except ImportError:
            return None

    def start(self) -> str:
        """Start streaming mic -> pitch shifter -> BlackHole virtual audio cable."""
        if self._running:
            return f"Voice changer is already running (preset='{self.preset_name}', output='{self.output_device}')."
        try:
            import sounddevice as sd  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "sounddevice is required for live voice changing (`pip install sounddevice pedalboard`)."
            ) from exc

        out_idx = self.find_blackhole_device_index()
        if out_idx is None:
            raise RuntimeError(
                f"Virtual audio device '{self.output_device}' not found. "
                "Install BlackHole (`brew install blackhole-2ch`), then select BlackHole 2ch as microphone in Telegram."
            )

        with self._lock:
            self._board = self._build_pedalboard(VOICE_CHANGER_PRESETS[self.preset_name])

        def _callback(indata: Any, outdata: Any, _frames: int, _time_info: Any, _status: Any) -> None:
            processed = self.process_chunk(indata)
            outdata[:] = processed

        self._stream = sd.Stream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=(None, out_idx),
            callback=_callback,
        )
        self._stream.start()
        self._running = True
        self._log.info("Voice changer started -> %s (preset=%s).", self.output_device, self.preset_name)
        return (
            f"Voice changer started (preset='{self.preset_name}', routing mic -> {self.output_device}). "
            "Select BlackHole 2ch as your microphone in Telegram."
        )

    def stop(self) -> str:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._running = False
        self._log.info("Voice changer stopped.")
        return "Voice changer stopped."


def register_voice_note_tools(
    registry: ToolRegistry,
    config: EdithConfig,
    *,
    safety_gate: Any | None = None,
    brain: Any | None = None,
    note_generator: VoiceNoteGenerator | None = None,
    voice_changer: VoiceChangerPipeline | None = None,
) -> tuple[VoiceNoteGenerator, VoiceChangerPipeline]:
    """Register Phase 10 voice note and voice changer tools."""
    notes = note_generator or VoiceNoteGenerator(config)
    changer = voice_changer or VoiceChangerPipeline(config)

    def create_voice_note(text: str, filename: str = "") -> str:
        out_path = notes.generate(text, filename=filename)
        return f"Created voice note in Edith's own voice: {out_path}"

    registry.register(
        ToolSpec(
            name="create_voice_note",
            description=(
                "Create a local playable audio voice note in Edith's own natural voice "
                "(no voice cloning). Returns the file path so you can play it or attach it to a draft chat."
            ),
            parameters={
                "text": {"type": "string", "description": "Text for Edith to speak in the voice note."},
                "filename": {"type": "string", "description": "Optional base filename without extension."},
            },
            required=["text"],
            func=create_voice_note,
            risk_level="safe",
            preview_fn=lambda a: f"Generate voice note in Edith's voice: {str(a.get('text', ''))[:60]!r}",
        )
    )
    registry.register(
        ToolSpec(
            name="set_voice_changer_preset",
            description=(
                "Switch the live Telegram voice changer pitch preset: 'deep', 'heavy', or 'normal' "
                "(generic pitch shifts of your own voice routed to BlackHole)."
            ),
            parameters={
                "preset": {
                    "type": "string",
                    "enum": ["normal", "deep", "heavy"],
                    "description": "Pitch preset name: 'normal', 'deep', or 'heavy'.",
                }
            },
            required=["preset"],
            func=changer.set_preset,
            risk_level="safe",
            preview_fn=lambda a: f"Switch voice changer preset to '{a.get('preset')}'",
        )
    )
    registry.register(
        ToolSpec(
            name="start_voice_changer",
            description="Start routing microphone through pitch shifter into BlackHole for Telegram voice chats.",
            parameters={},
            required=[],
            func=changer.start,
            risk_level="safe",
            preview_fn=lambda _: "Start live microphone pitch-shifter pipeline to BlackHole",
        )
    )
    registry.register(
        ToolSpec(
            name="stop_voice_changer",
            description="Stop the live voice changer audio pipeline.",
            parameters={},
            required=[],
            func=changer.stop,
            risk_level="safe",
            preview_fn=lambda _: "Stop live voice changer audio pipeline",
        )
    )
    return notes, changer
