#!/usr/bin/env bash
# Starts Tendril on Linux. First run installs everything into ./.venv
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
case "$(uname -s)" in
  Linux) ;;
  *) echo "start.sh is for Linux. On Windows, double-click start.bat instead (no password needed)."; exit 1 ;;
esac
RULE=/etc/udev/rules.d/70-spacemouse.rules

if [[ "${1:-}" == "--spacemouse-setup" ]]; then
  echo "Allowing the logged-in user to read 3Dconnexion devices (needs sudo)..."
  printf '%s\n' \
    'KERNEL=="hidraw*", SUBSYSTEM=="hidraw", ATTRS{idVendor}=="256f", TAG+="uaccess"' \
    'KERNEL=="hidraw*", SUBSYSTEM=="hidraw", KERNELS=="*:256F:*", TAG+="uaccess"' \
    'KERNEL=="hidraw*", SUBSYSTEM=="hidraw", ATTRS{idVendor}=="046d", ATTRS{idProduct}=="c6[0-2]*", TAG+="uaccess"' \
    | sudo tee "$RULE" >/dev/null
  sudo udevadm control --reload-rules
  sudo udevadm trigger --subsystem-match=hidraw
  echo "Done. Unplug the SpaceMouse and plug it back in."
  exit 0
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  if command -v pacman >/dev/null; then
    echo "Installing uv (Python package manager) with pacman..."
    sudo pacman -S --needed --noconfirm uv
  else
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
fi
# the GPU solver is only installed where there is an NVIDIA card
EXTRA=()
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then EXTRA=(--extra gpu); fi
uv sync --frozen --quiet "${EXTRA[@]}"
exec uv run --frozen --no-sync python -m topopt.server "$@"
