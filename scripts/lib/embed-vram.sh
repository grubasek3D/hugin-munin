# Judging the CPU embedder's VRAM in scripts/check-embed-router.sh (step CF2, 2026-11-16). Sourced,
# not run; plain functions, so that tests/test_check_embed_router.py can call them with fake values.
#
# The state is known before the measurement: every model is unloaded through the router's own
# API (POST /models/unload), the GPU settles, and the baseline must be a GPU with nothing of ours
# on it. From that baseline the CPU embedder may not raise VRAM by CPU_RISE_MAX MiB or more, and
# VRAM may not fall by more than FALL_NOISE MiB at all: with nothing loaded at the baseline, a
# fall has nothing to explain it (it would hide a rise, or mean someone else's process left).

CPU_RISE_MAX="${CPU_RISE_MAX:-128}"      # a rise of this much or more fails (the GPU embedder is > 1000)
FALL_NOISE="${FALL_NOISE:-64}"           # a fall larger than this fails, nothing is there to explain it
BASELINE_MAX="${BASELINE_MAX:-1024}"     # the GPU with no model loaded; above it the state is not known
SETTLE_SLEEP="${SETTLE_SLEEP:-1}"        # seconds between two readings (tests set 0)

# settle_vram: read VRAM until two readings in a row differ by at most 16 MiB (20 tries); print the last.
settle_vram() {
  local prev cur i
  prev="$(vram)"
  for ((i = 0; i < 20; i++)); do
    sleep "$SETTLE_SLEEP"
    cur="$(vram)"
    if ((cur - prev <= 16 && prev - cur <= 16)); then echo "$cur"; return 0; fi
    prev="$cur"
  done
  echo "$cur"
  return 1
}

# judge_baseline VRAM STILL_LOADED: 0 when the state is known; prints the reason either way.
judge_baseline() {
  local v="$1" left="$2"
  if [[ -n "$left" ]]; then
    echo "models still loaded after the unload: $left"; return 1
  fi
  if ((v > BASELINE_MAX)); then
    echo "baseline $v MiB with no model loaded is above $BASELINE_MAX MiB: not a known state"; return 1
  fi
  echo "baseline $v MiB, nothing loaded"
}

# judge_cpu_vram BASELINE LABEL=VRAM...: 0 only when every reading is within
# (-FALL_NOISE, CPU_RISE_MAX) of the baseline; names the first reading that is not.
judge_cpu_vram() {
  local base="$1" item label v d
  shift
  for item in "$@"; do
    label="${item%%=*}"; v="${item#*=}"; d=$((v - base))
    if ((d >= CPU_RISE_MAX)); then
      echo "VRAM rose by $d MiB at $label ($base -> $v), limit $CPU_RISE_MAX"; return 1
    fi
    if ((d < -FALL_NOISE)); then
      echo "VRAM fell by $((-d)) MiB at $label ($base -> $v) with nothing loaded at the baseline: unexplained"
      return 1
    fi
  done
  echo "VRAM within the limits of the baseline $base MiB at every reading"
}
