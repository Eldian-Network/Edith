# Edith — Local Mac AI Agent

**Edith** (wake phrase: **Hey Edith**) is a 100% free, local, open-source macOS AI agent powered by **Ollama** (`qwen2.5:7b`), protected by a mandatory **Touch ID Safety Gate** (`LocalAuthentication` / `LAContext`) for every dangerous action.

No paid APIs. No cloud accounts. No data leaves your MacBook (except optional key-based SSH to your own server and optional `ntfy.sh` phone notifications).

---

## Quick Start (Terminal)

```bash
# 1. Start local Ollama & ensure model is pulled
brew services start ollama
ollama pull qwen2.5:7b

# 2. Check your Mac environment
.venv/bin/python -m mac_agent doctor

# 3. Run the full regression test suite (Phases 1–11)
.venv/bin/python run_regression.py

# 4. Start Edith in confirm mode (default)
.venv/bin/python -m mac_agent chat

# Helpful flags:
.venv/bin/python -m mac_agent chat --debug      # print prompts, tool calls, and results
.venv/bin/python -m mac_agent chat --dry-run    # preview actions without running side effects
.venv/bin/python -m mac_agent voice             # local voice / push-to-talk mode
.venv/bin/python -m mac_agent menubar           # macOS menu bar app + global kill switch
.venv/bin/python -m mac_agent setup             # first-launch permission & Touch ID wizard
.venv/bin/python -m mac_agent summary           # daily audit summary
```

---

## Packaging & Installing `Edith.app` (DMG)

1. Optional: install `create-dmg` for a polished drag-to-Applications DMG window:
   ```bash
   brew install create-dmg
   ```
2. Build `dist/Edith.app` and `dist/Edith.dmg` (creates a clean venv, runs the full test suite, and stops if any test fails):
   ```bash
   chmod +x build_app.sh
   ./build_app.sh
   ```
3. Open `dist/Edith.dmg` and drag **Edith.app** into **Applications**.
4. **First-time Gatekeeper step (important!):**
   Because Edith is built locally with free tools and no paid Apple Developer account, the app is not notarized and macOS will warn that it is from an unidentified developer:
   - Open **Applications** in Finder.
   - **Right-click** (or Control-click) **Edith.app**, choose **Open**, and click **Open** once to confirm.
   - *(If macOS only shows a "Done" button, go to **System Settings → Privacy & Security**, scroll down, and click **Open Anyway** next to `Edith.app`.)*
5. On first launch, Edith checks that Ollama is running and `qwen2.5:7b` is pulled, walks you through Microphone, Accessibility, and Screen Recording permissions one at a time, and runs a Touch ID check. All your private files (`config.yaml`, `agent.log`, `debug.log`, `audit.log`, `trash_backup/`) are stored in:
   ```text
   ~/Library/Application Support/Edith
   ```
   never inside `Edith.app`.

---

## Optional Audio / Voice Extras

Install optional local voice libraries as needed:
```bash
# Phase 5: Local STT, Wake Word, Speaker Verification
.venv/bin/pip install faster-whisper openwakeword sounddevice numpy resemblyzer

# Phase 10: Voice Changer + BlackHole virtual audio cable
brew install blackhole-2ch
.venv/bin/pip install pedalboard
```

---

## Safety Architecture & Final Checklist

- **Confirm Mode Default:** Edith starts in `mode: confirm` (every tool call prints and waits for `yes`). Mode can only be changed in `config.yaml` or the menu bar—never by asking the model.
- **Permanent Touch ID Gate:** Dangerous actions (`write_file`, `delete_file`, `run_shell`, `close_app`, `bot_stop`, `bot_restart`, `server_restart_service`, `server_deploy`, dangerous iPhone actions, messaging with money/links/files/multiple recipients, trusted-list edits) ALWAYS require Touch ID (`LAPolicyDeviceOwnerAuthentication`, password fallback enabled).
- **Hard Blocks (never overridable):** `sudo`, `rm` on home or system folders, disk formatting, Keychain access, and killing processes Edith did not start.
- **Undo Backups:** Every overwritten or deleted file is copied to `trash_backup/` with a timestamp.
- **Global Kill Switch:** `<cmd>+<shift>+k` or menu bar **KILL SWITCH** immediately halts Edith and active child processes.
- **Draft-First Messaging:** WhatsApp and Telegram use macOS screen control only (no Telegram session strings or userbots), stopping so you tap Send yourself.
- **No Voice Cloning / No Voice Unlock:** Voice notes use Edith's own voice; the prank changer applies generic pitch shifts (`deep`, `heavy`, `normal`) to your own voice; Touch ID/password stays as your Mac lock.

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for common fixes.
