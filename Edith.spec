# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for Edith.app (Phase 11).

NOTE: Does NOT bundle Ollama or any LLM model weights.
User config.yaml, logs, and trash_backup are stored at:
  ~/Library/Application Support/Edith
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None
ROOT = Path(SPECPATH)

extra_datas = []
for pkg in ("faster_whisper", "espeakng_loader", "kokoro_onnx"):
    try:
        extra_datas.extend(collect_data_files(pkg))
    except Exception:
        pass

a = Analysis(
    [str(ROOT / "mac_agent" / "app_entry.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "config.yaml"), "."),
        (str(ROOT / "TROUBLESHOOTING.md"), "."),
        *extra_datas,
    ],
    hiddenimports=[
        "LocalAuthentication",
        "Foundation",
        "Cocoa",
        "Quartz",
        "ApplicationServices",
        "AVFoundation",
        "rumps",
        "pynput",
        "yaml",
        "requests",
        "faster_whisper",
        "sounddevice",
        "soundfile",
        "kokoro_onnx",
        "espeakng_loader",
        "phonemizer",
        "mac_agent.project_tools",
        "mac_agent.system_controls",
        "mac_agent.phone",
        "mac_agent.messaging",
        "mac_agent.voice",
        "mac_agent.language",
        "mac_agent.voice_notes",
        "mac_agent.workspace_tools",
        "mac_agent.memory_notes",
        "mac_agent.input_control",
        "mac_agent.contact_matcher",
        "mac_agent.screen_control",
        "mac_agent.menubar",
        "mac_agent.setup_wizard",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["ollama", "torch", "tensorflow"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Edith",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Edith",
)

app = BUNDLE(
    coll,
    name="Edith.app",
    icon=None,
    bundle_identifier="com.edith.macagent",
    info_plist={
        "CFBundleName": "Edith",
        "CFBundleDisplayName": "Edith",
        "CFBundleVersion": "0.1.0",
        "CFBundleShortVersionString": "0.1.0",
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "Edith uses your microphone locally for wake-word detection, "
            "offline speech-to-text commands, and optional pitch-shifting."
        ),
        "NSAppleEventsUsageDescription": (
            "Edith uses macOS Automation to open or close apps, lock your screen, "
            "and draft messages in Messages, WhatsApp, or Telegram."
        ),
        "NSScreenCaptureUsageDescription": (
            "Edith uses Screen Recording only for local iPhone Mirroring fallback "
            "and macOS screen-control verification."
        ),
    },
)
