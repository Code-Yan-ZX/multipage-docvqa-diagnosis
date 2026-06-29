#!/bin/bash
# ColQwen2.5 embedding server setup and launch
# Run on the A40 server (192.168.180.190)

# 1. Install dependencies (once)
pip install fastapi uvicorn colpali_engine

# 2. Start the embedding server
CUDA_VISIBLE_DEVICES=0 python server/colqwen_embedding_server.py \
  --port 8001 \
  --host 0.0.0.0 \
  --device cuda

# 3. Open firewall port (if needed, one-time):
# sudo ufw allow 8001/tcp
