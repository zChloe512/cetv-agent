#!/usr/bin/env bash
# CETV 文稿 Agent 一键启动（离线交付版）
# 用法：bash 启动.sh
set -e
cd "$(dirname "$0")"

echo "=== 检查 Python ==="
command -v python3 >/dev/null || { echo "未找到 python3，请先安装 Python 3.9+"; exit 1; }
python3 --version

echo "=== 安装依赖 ==="
python3 -m pip install -r requirements.txt --quiet 2>/dev/null || \
  python3 -m pip install -r requirements.txt --quiet --break-system-packages

echo
echo "=== 启动服务 ==="
echo "浏览器打开：http://localhost:8848"
echo "按 Ctrl+C 停止"
echo
exec python3 engine/server.py
