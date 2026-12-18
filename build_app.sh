#!/usr/bin/env bash
# Phase 11 Build Script: builds Edith.app and Edith.dmg from a clean virtual environment.
# Stops immediately and prints the failing step if any check or test fails.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_VENV="${ROOT_DIR}/.build_venv"
DIST_DIR="${ROOT_DIR}/dist"
BUILD_DIR="${ROOT_DIR}/build"
DMG_PATH="${DIST_DIR}/Edith.dmg"

CURRENT_STEP="initialization"
trap 'echo "[BUILD FAILED] Step failed: ${CURRENT_STEP}" >&2' ERR

# Pick Python 3.12+ (or 3.11+)
if command -v python3.12 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.12)"
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.11)"
else
  PYTHON_BIN="$(command -v python3)"
fi

echo "=== Edith Build Pipeline (Python: ${PYTHON_BIN}) ==="

CURRENT_STEP="1/5 Create clean virtual environment"
echo "--> ${CURRENT_STEP}"
rm -rf "${BUILD_VENV}" "${BUILD_DIR}" "${DIST_DIR}"
"${PYTHON_BIN}" -m venv "${BUILD_VENV}"

CURRENT_STEP="2/5 Install requirements.txt and PyInstaller"
echo "--> ${CURRENT_STEP}"
"${BUILD_VENV}/bin/pip" install --upgrade pip
"${BUILD_VENV}/bin/pip" install -r "${ROOT_DIR}/requirements.txt" pyinstaller

CURRENT_STEP="3/5 Run full regression test suite (Phases 1-11)"
echo "--> ${CURRENT_STEP}"
"${BUILD_VENV}/bin/python" "${ROOT_DIR}/run_regression.py"

CURRENT_STEP="4/5 Build Edith.app via PyInstaller"
echo "--> ${CURRENT_STEP}"
cd "${ROOT_DIR}"
"${BUILD_VENV}/bin/pyinstaller" --clean --noconfirm "${ROOT_DIR}/Edith.spec"

if [[ ! -d "${DIST_DIR}/Edith.app" ]]; then
  echo "Expected ${DIST_DIR}/Edith.app was not created!" >&2
  exit 1
fi

CURRENT_STEP="5/5 Create Edith.dmg"
echo "--> ${CURRENT_STEP}"
rm -f "${DMG_PATH}"
if command -v create-dmg >/dev/null 2>&1; then
  create-dmg \
    --volname "Edith Installer" \
    --window-pos 200 120 \
    --window-size 600 400 \
    --icon-size 100 \
    --icon "Edith.app" 175 190 \
    --hide-extension "Edith.app" \
    --app-drop-link 425 190 \
    "${DMG_PATH}" \
    "${DIST_DIR}/Edith.app"
else
  echo "Note: 'create-dmg' not found (install via 'brew install create-dmg'); falling back to hdiutil."
  STAGING="${BUILD_DIR}/dmg_staging"
  rm -rf "${STAGING}"
  mkdir -p "${STAGING}"
  cp -R "${DIST_DIR}/Edith.app" "${STAGING}/Edith.app"
  ln -s /Applications "${STAGING}/Applications"
  hdiutil create -volname "Edith Installer" -srcfolder "${STAGING}" -ov -format UDZO "${DMG_PATH}"
  rm -rf "${STAGING}"
fi

echo "=== BUILD SUCCEEDED ==="
echo "App bundle: ${DIST_DIR}/Edith.app"
echo "Installer:  ${DMG_PATH}"
echo "Reminder: Right-click Edith.app -> Open on first launch (unsigned local build)."
