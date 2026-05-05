#!/bin/bash
set -e

echo "=== 激活虚拟环境 ==="
source /Users/eliza16/repositories/futures/venv/bin/activate

echo "=== 进入项目目录 ==="
cd /Users/eliza16/repositories/futures

echo "=== 开始运行新闻特征抽取 ==="

python scripts/build_news_features.py \
  --server-url http://127.0.0.1:8080 \
  --server-model-name qwen7b.gguf \
  --start 20240420 \
  --end 20240424 \
  --log-level INFO

echo "=== 运行完成 ==="