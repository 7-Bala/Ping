#!/bin/bash
# A local, camera-free evaluation. The audio device closes on completion.
set -eu
cd "$(dirname "$0")/.."
if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo 'Stop the Ping server before starting a separate sound test.'
  exit 1
fi
echo 'Use a short room name and participant alias. No audio or video is saved.'
read -r -p 'Room (for example room2)  ' room
read -r -p 'Participant (for example p1)  ' participant
if [[ -z "$room" || -z "$participant" ]]; then
  echo 'Both fields are needed to compare rooms and people.'
  exit 1
fi
echo 'Follow each prompt once. Keep your hands at rest between prompts.'
exec backend/.venv/bin/python -m ping_backend.live_trial --room "$room" --participant "$participant"
