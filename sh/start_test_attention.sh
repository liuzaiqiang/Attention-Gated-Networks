#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if (( $# != 2 )); then echo 'Usage: CKPT=/path/weight.pth bash sh/start_test_attention.sh {synapse|acdc} {2d|3d}'; exit 2; fi
exec bash "$HERE/run_attention_queue.sh" "$1" "$2" test
