#!/usr/bin/env bash
# Start the Fin-Investigator app on DataLab (or any Linux machine).
# Models are cached inside the persistent vault so that a server restart does not
# trigger a 15 GB re-download (first question would otherwise take ~2 minutes).
#   bash start_app.sh            -> app on http://127.0.0.1:8504
# Then, in a second terminal, open a temporary public link:
#   ~/vault/visionlab/cloudflared tunnel --url http://127.0.0.1:8504 --no-autoupdate
cd "$(dirname "$0")"
source venv/bin/activate
export HF_HOME="$HOME/vault/hf_cache"
python -m scripts.warm_up
streamlit run app/streamlit_app.py --server.port 8504 --server.headless true
