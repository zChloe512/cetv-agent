#!/usr/bin/env bash
# CETV 文稿 Agent 常驻守护：服务挂了就拉起，隧道断了就重连。
# 用法：bash keepalive.sh            （前台运行）
#       bash keepalive.sh --daemon   （后台运行，日志见 /tmp/cetv_keepalive.log）
set -u

ROOT="$(cd "$(dirname "$0")" && pwd)"
PORT="${PORT:-8848}"
CF_BIN="${CF_BIN:-/tmp/cloudflared}"
LOG_SRV=/tmp/cetv_server.log
LOG_CF=/tmp/cf_tunnel.log
LOG_URL=/tmp/cetv_public_url.txt
CHECK_INTERVAL=30

[ "${1:-}" = "--daemon" ] && {
  nohup bash "$0" > /tmp/cetv_keepalive.log 2>&1 &
  echo "守护已后台启动 pid=$!"
  exit 0
}

log() { echo "[$(date '+%F %T')] $*"; }

# 单实例锁：防止多个守护互相抢隧道（会导致地址文件被旧实例覆盖）
PIDFILE=/tmp/cetv_keepalive.pid
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE" 2>/dev/null)" 2>/dev/null; then
  echo "守护已在运行 (pid $(cat "$PIDFILE"))，本次退出" >&2
  exit 0
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"' EXIT

srv_pid() { ss -tlnp 2>/dev/null | grep ":${PORT}\b" | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2; }
cf_pid()  { pgrep -x cloudflared 2>/dev/null | head -1; }

start_server() {
  log "启动服务 (port $PORT)"
  ( cd "$ROOT/engine" && nohup python3 server.py > "$LOG_SRV" 2>&1 & )
  sleep 5
}

start_tunnel() {
  log "启动隧道"
  : > "$LOG_CF"   # 清空旧日志，避免捞到上一条隧道的失效地址
  nohup "$CF_BIN" tunnel --url "http://127.0.0.1:${PORT}" \
    --no-autoupdate --protocol http2 > "$LOG_CF" 2>&1 &
  # 等地址分配
  for _ in $(seq 1 30); do
    sleep 2
    # 快速隧道有速率限制（429），撞上就退避，别每 30 秒硬撞
    if grep -q "status 429\|rate limit\|Tunnelstore request failed" "$LOG_CF" 2>/dev/null; then
      log "被 Cloudflare 限流 (429)，本轮放弃，稍后退避重试"
      kill "$(cf_pid)" 2>/dev/null
      return 2
    fi
    # 必须排除 api.trycloudflare.com —— 那是 Cloudflare 自己的 API 域名，
    # 会出现在日志里但不是分配给你的隧道地址
    u=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$LOG_CF" 2>/dev/null \
        | grep -v "api\.trycloudflare\.com" | tail -1)
    if [ -n "$u" ]; then
      echo "$u" > "$LOG_URL"
      log "公网地址: $u"
      TUNNEL_BORN=$(date +%s)
      return 0
    fi
  done
  log "隧道地址分配超时"
  kill "$(cf_pid)" 2>/dev/null
  return 1
}

log "守护启动，根目录 $ROOT"
# 接管已经在跑的隧道：从现有日志里捞地址，避免无谓重连（重连会换地址）
if [ -n "$(cf_pid)" ]; then
  u=$(grep -oE "https://[a-z0-9-]+\.trycloudflare\.com" "$LOG_CF" 2>/dev/null \
      | grep -v "api\.trycloudflare\.com" | tail -1)
  if [ -n "$u" ]; then
    echo "$u" > "$LOG_URL"
    log "接管已有隧道: $u"
  fi
fi
BACKOFF=0
FAIL=0
TUNNEL_BORN=0
GRACE=90   # 隧道建立后的宽限秒数：这段时间内不做公网自检，避免误判重连
while true; do
  if [ -z "$(srv_pid)" ]; then
    log "服务不在运行 -> 拉起"
    start_server
  fi
  if [ -z "$(cf_pid)" ]; then
    if [ "$BACKOFF" -gt 0 ]; then
      log "退避中，${BACKOFF}s 后重试建隧道"
      sleep "$BACKOFF"
    fi
    log "隧道不在运行 -> 重连（地址会变）"
    start_tunnel
    rc=$?
    if [ "$rc" -eq 2 ]; then
      # 限流：指数退避，上限 10 分钟
      BACKOFF=$(( BACKOFF == 0 ? 120 : BACKOFF * 2 ))
      [ "$BACKOFF" -gt 600 ] && BACKOFF=600
    elif [ "$rc" -eq 0 ]; then
      BACKOFF=0
    else
      BACKOFF=$(( BACKOFF == 0 ? 60 : BACKOFF * 2 ))
      [ "$BACKOFF" -gt 600 ] && BACKOFF=600
    fi
  else
    BACKOFF=0
    # 进程活着但链路可能已废，从公网侧实测
    u=$(cat "$LOG_URL" 2>/dev/null)
    age=$(( $(date +%s) - TUNNEL_BORN ))
    if [ -n "$u" ] && [ "$age" -ge "$GRACE" ]; then
      code=$(curl -4 -s -m 20 -o /dev/null -w "%{http_code}" "$u/api/health" 2>/dev/null)
      if [ "$code" != "200" ]; then
        # 连续两次失败才重连，避免单次抖动就换地址
        FAIL=$(( FAIL + 1 ))
        log "公网自检失败 (HTTP $code)，第 ${FAIL} 次"
        if [ "$FAIL" -ge 2 ]; then
          log "连续失败 -> 重连隧道"
          kill "$(cf_pid)" 2>/dev/null
          sleep 2
          FAIL=0
        fi
      else
        FAIL=0
      fi
    fi
  fi
  sleep "$CHECK_INTERVAL"
done
