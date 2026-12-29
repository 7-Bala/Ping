# Google Colab MCP Setup (`googlecolab/colab-mcp`)

Ping Phase 3 runs GPU pretraining (`ISAC-GROUP/ISAC-Gesture`), native 48 kHz room-noise augmentation (`philgzl/demand`), `PingNet` training, and full Within-Room / LOUO / LORO + Option B (5-second adaptation) evaluation directly on a Google Colab GPU via **`googlecolab/colab-mcp` (Option 2)**.

## MCP Configuration (`~/.gemini/config/mcp_config.json`)

The following server entry is configured safely alongside existing MCP servers:

```json
"colab-mcp": {
  "command": "uvx",
  "args": ["git+https://github.com/googlecolab/colab-mcp"],
  "timeoutSeconds": 600
}
```

`uvx` pre-warms and caches `colab-mcp` cleanly via:
```bash
uvx git+https://github.com/googlecolab/colab-mcp --help
```

## Reload & Authentication Flow

1. Reload or restart **`colab-mcp`** in Antigravity (`/mcp` → Restart, or **Plugins → Installed → MCP Servers**).
2. Open a Google Colab notebook in your browser (`https://colab.research.google.com/`), select **Runtime → Change runtime type → T4 GPU**, and complete any Google OAuth / Colab sign-in prompt that appears.
3. Let the agent know you are `"authenticated"` / `"ready"` so it executes the GPU stages inside `ml/colab_train_pingnet.ipynb` and pulls back:
   - `ml/artifacts/pingnet.onnx`
   - `ml/artifacts/prototypes.npz`
   - `ml/reports/ablation_results.json`
   - `ml/reports/ablation_table.md`
   - `ml/reports/cross_room_ablation.png`
   - `ml/reports/confusion_matrix.png`
   - `ml/reports/latency_cdf.png`

## Re-Running Later on Real Team Recordings

1. Record real clips locally on MacBook Air (with **Mic Mode → Standard**):
   ```bash
   ml/.venv/bin/python -m ping_ml.record_dataset \
     --mode gesture --room bedroom_quiet --user bala --reps 20 --include-hard-negatives
   ```
2. Upload `ml/recordings/` (gitignored!) to Google Drive or Colab session storage (`/content/Ping/ml/recordings/`).
3. Run Stage C in `ml/colab_train_pingnet.ipynb` with `--data-dir ml/recordings` (and optionally mix native 48 kHz `philgzl/demand` room noise onto `rx_audio_i16` via `mix_48k_noise_and_reprocess`).
4. Pull the updated `pingnet.onnx` and `prototypes.npz` back into `ml/artifacts/` and verify local MacBook Air ONNX CPU latency stays `< 10 ms`.

> **Security Note:** Never commit `ml/recordings/`, Google Drive/OAuth tokens, or `.pt` checkpoints into git.
