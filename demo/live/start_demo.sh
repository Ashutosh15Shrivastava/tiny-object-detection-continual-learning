#!/usr/bin/env bash
# Starts the BTP live demo server; then open http://localhost:8765
cd "$HOME/btp_live" && source venv/bin/activate && exec python demo_server.py "$@"
