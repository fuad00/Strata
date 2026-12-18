"""Run the dual-GPU profile with an ephemeral, private runtime configuration."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

profile = Path(__file__).resolve().parent
cfg = json.loads((profile / "config.example.json").read_text())
cfg.update(exe=str(profile / "protocol"), cwd=str(profile),
           tokenizer=str(profile / "tokenizer"), api_key=os.environ["STRATA_API_KEY"])
if not cfg["api_key"]:
    sys.exit("Set STRATA_API_KEY before starting the server.")
os.environ.setdefault("NEMO_ACTIVE_SLOTS", "4")
weights = Path(os.environ["NEMO_WEIGHTS"]).resolve()
os.environ["NEMO_WEIGHTS"] = str(weights)
if not (weights / "params.json").is_file():
    sys.exit("NEMO_WEIGHTS must contain the unpacked model.")
with tempfile.TemporaryDirectory(prefix="nemo-strata-") as runtime:
    config = Path(runtime) / "config.json"
    config.write_text(json.dumps(cfg))
    sys.exit(subprocess.call([sys.executable, str(profile / "serve.py"), "--engine", "strata",
                              "--config", str(config), "--port", str(cfg["port"])], cwd=profile))
