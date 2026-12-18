# Edith Troubleshooting Guide

Run `python -m mac_agent doctor` first — it checks all prerequisites and tells you exactly what failed.

---

## 1. Ollama Not Running or Model Not Pulled

**Symptoms:**
- `[FAIL] Ollama running` in `doctor`
- `Cannot connect to local Ollama at http://127.0.0.1:11434`

**Fixes:**
1. Start Ollama in the background or terminal:
   ```bash
   brew services start ollama
   # or run in a terminal window:
   ollama serve
   ```
2. Verify it responds locally:
   ```bash
   curl http://127.0.0.1:11434/api/tags
   ```
3. Pull the configured model (default `qwen2.5:7b`):
   ```bash
   ollama pull qwen2.5:7b
   ```
4. If using Phase 8 iPhone Mirroring screen reading, pull the vision model:
   ```bash
   ollama pull llama3.2-vision
   ```

---

## 2. macOS Permissions Missing (Accessibility, Screen Recording, Automation)

**Symptoms:**
- `[FAIL] Accessibility permission` or `[FAIL] Screen Recording permission`
- AppleScript `open_app` / `Messages` fails with `Not authorized to send Apple events`
- Screen control in WhatsApp/Telegram/iPhone Mirroring cannot click or type

**Fixes:**
1. Open **System Settings → Privacy & Security**:
   - **Accessibility**: Add and enable Terminal (or `Edith.app`).
   - **Screen Recording**: Add and enable Terminal (or `Edith.app`). Restart the app after toggling.
   - **Automation**: Under Terminal / `Edith.app`, allow control of **System Events**, **Messages**, **WhatsApp**, **Telegram**, and **iPhone Mirroring**.
2. Re-run `python -m mac_agent doctor` to confirm `[PASS]`.

---

## 3. Microphone Not Found or Denied

**Symptoms:**
- `[FAIL] Microphone access` in `doctor`
- Voice mode records silence or raises a PortAudio / sounddevice error

**Fixes:**
1. Open **System Settings → Privacy & Security → Microphone** and enable Terminal (or `Edith.app`).
2. Check **System Settings → Sound → Input** and confirm a working microphone is selected.
3. For the Phase 10 voice changer, install BlackHole 2ch (`brew install blackhole-2ch`), restart CoreAudio (`sudo killall coreaudiod` — run manually by you, never by Edith), and select **BlackHole 2ch** as the microphone in Telegram.

---

## 4. Touch ID Failing or Not Prompting

**Symptoms:**
- `[FAIL] Touch ID availability` in `doctor`
- Dangerous actions always return denied

**Fixes:**
1. Confirm Touch ID is enabled in **System Settings → Touch ID & Password**.
2. Edith uses `LAPolicyDeviceOwnerAuthentication`, so your macOS login password works automatically as a fallback if your lid is closed or Touch ID is temporarily unavailable.
3. Ensure PyObjC LocalAuthentication is installed in your virtual environment:
   ```bash
   pip install pyobjc-core pyobjc-framework-LocalAuthentication
   ```
4. **Never** try to disable Touch ID in `config.yaml` — `safety.require_touch_id` is enforced to stay `true`.

---

## 5. SSH Refusing Connection to Your Server

**Symptoms:**
- `[FAIL] SSH to server` in `doctor`
- `Permission denied (publickey)` or timeout

**Fixes:**
1. Verify `server.host`, `server.user`, `server.port`, and `server.key_path` in `config.yaml`.
2. Ensure your key has strict permissions:
   ```bash
   chmod 600 ~/.ssh/id_ed25519
   ```
3. Test non-interactive key login manually:
   ```bash
   ssh -i ~/.ssh/id_ed25519 -o BatchMode=yes user@host "echo ok"
   ```
4. If the server host key is not yet in `~/.ssh/known_hosts`, connect manually once to accept its fingerprint.

---

## 6. Edith.app Blocked by macOS Gatekeeper ("Unidentified Developer")

**Symptoms:**
- macOS shows *"Edith.app cannot be opened because it is from an unidentified developer"* or *"Apple could not verify Edith.app is free of malware"*.

**Fixes:**
Because Edith is packaged locally with free open-source tools and no paid Apple Developer account, it is not notarized.
1. In Finder, open **Applications**.
2. **Right-click** (or Control-click) **Edith.app** and choose **Open**.
3. Click **Open** in the confirmation dialog once. macOS remembers this approval for future launches.
4. On newer macOS versions where the dialog says "Done", go to **System Settings → Privacy & Security**, scroll down to the Security section, and click **Open Anyway** next to `Edith.app`.

---

## 7. Logs & Debug Mode

- `agent.log`: Quiet normal operational log (rotated automatically).
- `debug.log`: Detailed prompts, tool calls, and full Python tracebacks.
- `audit.log`: JSON-lines security record of every tool call, approval, denial, and Touch ID outcome.
- Run with `--debug` to stream prompts and tool results to the terminal.
- Run with `--dry-run` to preview what tools would do without executing side effects.
