#!/bin/bash
# Project 2: Noise Robustness Benchmark — 一键运行
set -e
source venv/bin/activate

echo "================================================"
echo "Project 2: Reward Noise Robustness Benchmark"
echo "================================================"

echo "[Step 1/2] Running benchmark..."
python run_benchmark.py

echo "[Step 2/2] Generating visualizations..."
python visualize.py

echo "Done! Check results/ for outputs."
