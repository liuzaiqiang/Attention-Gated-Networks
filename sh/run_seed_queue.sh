#!/usr/bin/env bash
# Attention U-Net 多种子串行调度；仅支持本分支已实现的 Synapse 专项入口。
# 参考 EMCAD run_seed_queue.sh：每个 seed 单独启动，wait 取得实际退出状态，再进入下一个。
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# 默认失败停止；设置为1时继续剩余种子，但最终队列退出码仍为非零。
export CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-0}"
# 保持单次启动器的预检保护；RUN_MODE=train 明确启动训练，preflight 只检查列表和文件。
export RUN_MODE="${RUN_MODE:-preflight}"
# 真实训练默认每个 seed 完成后独立复测既定榜首；预检不测试。关闭时只保留训练内评价。
export QUEUE_TEST_ENABLED="${QUEUE_TEST_ENABLED:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# 目的仅用于日志，不影响训练或测试，便于区分复现、消融、重复实验等任务。
export RUN_PURPOSE="${RUN_PURPOSE:-unspecified}"
# 内部 worker 仅由 nohup 启动；用户入口始终后台运行并立即返回队列日志位置。
WORKER=0
if [[ "${1:-}" == --worker ]]; then WORKER=1; shift; fi
if (( $# < 2 )); then
  echo 'Usage: RUN_MODE=train bash sh/run_seed_queue.sh synapse 2222 3407 5678' >&2
  exit 2
fi
DATASET="${1,,}"
shift
if [[ "$DATASET" != synapse ]]; then
  echo '[ERROR] Only synapse has a seed-configurable launcher in this branch; no other dataset is extended.' >&2
  exit 2
fi
case "$CONTINUE_ON_ERROR" in 0|1) ;; *) echo '[ERROR] CONTINUE_ON_ERROR must be 0 or 1' >&2; exit 2;; esac
case "$RUN_MODE" in train|preflight) ;; *) echo '[ERROR] RUN_MODE must be train or preflight' >&2; exit 2;; esac
# NumPy 的随机种子允许 0..2^32-1；启动前验证整个列表并规范十进制；重复种子按输入顺序作为独立任务执行。
SEEDS=()
for seed in "$@"; do
  if [[ ! "$seed" =~ ^[0-9]{1,10}$ ]] || (( 10#$seed > 4294967295 )); then
    echo "[ERROR] Invalid seed: $seed" >&2; exit 2
  fi
  seed=$((10#$seed))
  SEEDS+=("$seed")
done
case "$QUEUE_TEST_ENABLED" in 0|1) ;; *) echo "[ERROR] QUEUE_TEST_ENABLED must be 0 or 1" >&2; exit 2;; esac
# 当前模型只用单卡；数字或 GPU UUID 为锁键，不接受多卡列表。
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^([0-9]+|GPU-[0-9a-fA-F-]+)$ ]]; then echo "[ERROR] Specify a single GPU index or UUID" >&2; exit 2; fi
command -v flock >/dev/null
command -v setsid >/dev/null
command -v nohup >/dev/null
LAUNCHER="${SCRIPT_DIR}/start_train_synapse.sh"
test -f "$LAUNCHER"
TEST_LAUNCHER="${SCRIPT_DIR}/start_test_synapse.sh"
test -f "$TEST_LAUNCHER"
if (( WORKER == 0 )); then
  # 队列摘要日志与单次训练日志均位于项目 logs；唯一目录防止同时提交两个队列时覆盖。
  QUEUE_LOG_ROOT="${QUEUE_LOG_ROOT:-${PROJECT_DIR}/logs}"
  mkdir -p "$QUEUE_LOG_ROOT"
  QUEUE_DIR="$(mktemp -d "${QUEUE_LOG_ROOT}/seed_queue_synapse_$(date +%Y%m%d_%H%M%S)_XXXXXXXX")"
  export QUEUE_DIR
  nohup bash "${SCRIPT_DIR}/run_seed_queue.sh" --worker "$DATASET" "${SEEDS[@]}" > "$QUEUE_DIR/queue.log" 2>&1 < /dev/null &
  QUEUE_PID=$!
  printf '%s\n' "$QUEUE_PID" > "$QUEUE_DIR/queue.pid"
  printf '[QUEUE STARTED] MODE=%s\nPID=%s\nLOG=%s/queue.log\nSUMMARY=%s/summary.tsv\nSTATUS=%s/exitcode\n' "$RUN_MODE" "$QUEUE_PID" "$QUEUE_DIR" "$QUEUE_DIR" "$QUEUE_DIR"
  exit 0
fi
: "${QUEUE_DIR:?internal worker requires QUEUE_DIR}"
ACTIVE_PID=""
ACTIVE_SEED=""
ACTIVE_TIMESTAMP=""
trap 'rc=$?; printf "%s\n" "$rc" > "$QUEUE_DIR/exitcode"' EXIT
printf 'seed\tmode\tstatus\texit_code\tstarted_at\n' > "$QUEUE_DIR/summary.tsv"
# 同一项目同一 CUDA 标识只允许一个真实训练队列；锁持有到所有种子结束。
if [[ "$RUN_MODE" == train ]]; then
  LOCK_ROOT="${QUEUE_LOCK_ROOT:-${PROJECT_DIR}/logs/.seed_queue_locks}"
  mkdir -p "$LOCK_ROOT"
  exec 9>"$LOCK_ROOT/gpu_${CUDA_VISIBLE_DEVICES}.lock"
  if ! flock -n 9; then echo "[QUEUE BLOCKED] GPU=$CUDA_VISIBLE_DEVICES already has a queue"; exit 75; fi
fi
ACTIVE_PHASE=""
# 每个子任务由 setsid 创建独立进程组，停止队列时同时终止该组的启动器、Python、DataLoader。
# 不使用全局 pkill，不影响其他队列、GPU 或服务器用户。wait 保证本队列不提前启动下一种子。
stop_queue() {
  local rc="$1"
  trap '' INT TERM
  if [[ -n "$ACTIVE_PID" ]]; then
    kill -TERM -- "-$ACTIVE_PID" 2>/dev/null || kill -TERM "$ACTIVE_PID" 2>/dev/null || true
    wait "$ACTIVE_PID" 2>/dev/null || true
    printf '%s\t%s\tCANCELLED\t%s\t%s\n' "$ACTIVE_SEED" "$RUN_MODE" "$rc" "$ACTIVE_TIMESTAMP" >> "$QUEUE_DIR/summary.tsv"
  fi
  echo "[QUEUE CANCELLED] exit=$rc"
  exit "$rc"
}
trap 'stop_queue 130' INT
trap 'stop_queue 143' TERM
cd "$PROJECT_DIR"
echo "[QUEUE] dataset=$DATASET seeds=${SEEDS[*]} mode=$RUN_MODE purpose=$RUN_PURPOSE continue_on_error=$CONTINUE_ON_ERROR"
FAILED=0
LAST_TIMESTAMP=""
for seed in "${SEEDS[@]}"; do
  ACTIVE_SEED="$seed"
  # 每次实际启动时取秒级时间戳；正式训练远超一秒。仅极短预检/模拟任务同秒时等下一秒。
  TASK_TIMESTAMP="$(date +%Y%m%d%H%M%S)"
  while [[ "$TASK_TIMESTAMP" == "$LAST_TIMESTAMP" || -e "$QUEUE_DIR/${TASK_TIMESTAMP}_seed_${seed}.train_log" ]]; do
    sleep 1
    TASK_TIMESTAMP="$(date +%Y%m%d%H%M%S)"
  done
  LAST_TIMESTAMP="$TASK_TIMESTAMP"
  ACTIVE_TIMESTAMP="$TASK_TIMESTAMP"
  echo "[QUEUE START] seed=$seed timestamp=$TASK_TIMESTAMP time=$(date '+%F %T')"
  ACTIVE_PHASE=train
  TRAIN_LOG_REF="$QUEUE_DIR/${TASK_TIMESTAMP}_seed_${seed}.train_log"
  # 启动同一份单次脚本，传递 SEED 和已有环境变量；--queue-wait 只改变等待行为，不复制训练逻辑。
  SEED="$seed" QUEUE_TRAIN_LOG_REF="$TRAIN_LOG_REF" setsid bash "$LAUNCHER" --queue-wait &
  ACTIVE_PID=$!
  if wait "$ACTIVE_PID"; then
    rc=0
    state=SUCCESS
  else
    rc=$?
    state=FAILED
    FAILED=1
  fi
  ACTIVE_PID=""
  # 训练进程已退出且成功，才允许读取本次日志中唯一的 [RUN] 路径。
  if (( rc == 0 )) && [[ "$RUN_MODE" == train && "$QUEUE_TEST_ENABLED" == 1 ]]; then
    ACTIVE_PHASE=test
    if [[ ! -s "$TRAIN_LOG_REF" ]]; then
      rc=3
    else
      IFS= read -r train_log < "$TRAIN_LOG_REF" || true
      if [[ ! -s "$train_log" ]]; then
        rc=3
      else
        mapfile -t run_paths < <(sed -n 's/^\[RUN\] //p' "$train_log")
        if (( ${#run_paths[@]} != 1 )) || [[ ! -d "${run_paths[0]:-}" ]]; then
          rc=3
        else
          echo "[QUEUE TEST START] timestamp=$TASK_TIMESTAMP seed=$seed run=${run_paths[0]}"
          # 清空手动 checkpoint/config 覆盖，保证使用当前 seed 的真实训练产物。
          SEED="$seed" CKPT="" TRAIN_CONFIG="" TEST_RUN_DIR="${run_paths[0]}" setsid bash "$TEST_LAUNCHER" --queue-wait &
          ACTIVE_PID=$!
          if wait "$ACTIVE_PID"; then rc=0; else rc=$?; fi
          ACTIVE_PID=""
          echo "[QUEUE TEST END] timestamp=$TASK_TIMESTAMP seed=$seed exit=$rc"
        fi
      fi
    fi
    if (( rc != 0 )); then state=FAILED; FAILED=1; echo "[QUEUE TEST FAILED] seed=$seed exit=$rc"; fi
  fi
  ACTIVE_PID=""
  ACTIVE_SEED=""
  ACTIVE_PHASE=""
  printf '%s\t%s\t%s\t%s\t%s\n' "$seed" "$RUN_MODE" "$state" "$rc" "$TASK_TIMESTAMP" >> "$QUEUE_DIR/summary.tsv"
  echo "[QUEUE END] timestamp=$TASK_TIMESTAMP seed=$seed status=$state exit=$rc time=$(date '+%F %T')"
  if (( rc != 0 )) && [[ "$CONTINUE_ON_ERROR" == 0 ]]; then
    echo '[QUEUE STOP] failure; remaining seeds were not started'
    exit "$rc"
  fi
done
echo "[QUEUE FINISHED] mode=$RUN_MODE failed=$FAILED"
exit "$FAILED"
