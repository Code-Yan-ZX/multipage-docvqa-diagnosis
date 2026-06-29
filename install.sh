# ============================================================
# SimpleDoc local dev environment setup
# Remote LLM server: 192.168.180.190:8000 (Qwen3-VL-8B)
# ============================================================

# Core dependencies
pip install "ag2[openai]"
pip install pandas
pip install PyMuPDF
pip install torch
pip install tqdm
pip install pillow
pip install pdfminer.six==20250506
pip install "qwen-agent[rag]"
pip install "transformers>=4.45.0"
pip install joblib
pip install retry

# Optional: ColPali for local embedding generation (Linux only, requires GPU with >10GB VRAM)
# pip install git+https://github.com/illuin-tech/colpali
