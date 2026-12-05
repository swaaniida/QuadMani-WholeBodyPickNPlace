#!/usr/bin/env bash
set -euo pipefail
umask 0002
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_dir}"
export PLAYWRIGHT_BROWSERS_PATH="${repo_dir}/.cache/gui-browsers"
export PLAYWRIGHT_SKIP_VALIDATE_HOST_REQUIREMENTS=1
export PW_TEST_SCREENSHOT_NO_FONTS_READY=1
export FONTCONFIG_FILE="${repo_dir}/.cache/gui-fonts.conf"
export LD_LIBRARY_PATH="${repo_dir}/.cache/gui-sysroot/lib/x86_64-linux-gnu:${repo_dir}/.cache/gui-sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
exec "${repo_dir}/.gui-tools/bin/python" tools/check_gui_browser.py
