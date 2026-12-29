#!/usr/bin/env bash
# Reproduce every cross-engine benchmark row in docs/bench.md and the README SVGs.
#
# Usage:
#   ./tools/bench/reproduce.sh                      # M5 Max / Metal 4 full suite (Text, Multi-Turn, Vision)
#   RUN_SPLASH=0 RUN_STRATA=0 ./tools/bench/reproduce.sh  # Apple7-9 hosts (e.g. M2 Ultra)
#   RUN_AGENTX=1 ./tools/bench/reproduce.sh         # Also run M5 Max speculative AgentX replay (300s / c=2 / 128K)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

BENCH_HOME="${BENCH_HOME:-$HOME/.cache/genie-bench}"
RUN_SPLASH="${RUN_SPLASH:-1}"              # Set RUN_SPLASH=0 on M1-M4 (non-Metal-4 hosts)
RUN_STRATA="${RUN_STRATA:-${RUN_SPLASH}}"  # Set RUN_STRATA=1 to include Strata (.strata) on Inkling-2-Mini
RUN_AGENTX="${RUN_AGENTX:-0}"              # Set RUN_AGENTX=1 to run 300s c=2 128K speculative AgentX replay
AGENTX_DURATION="${AGENTX_DURATION:-300}"
BENCH="python3 tools/bench/run.py --home ${BENCH_HOME}"

# ---------------------------------------------------------------------------
# 0. Build genie + prepare all models, DFlash2 drafters, and rival engines
# ---------------------------------------------------------------------------
make build

PREPARE_ENGINES="genie,omlx,llama.cpp,mlx-lm,mlx-dspark,uzu"
PIN_FLAGS=(
  --pin omlx=46ffb230cb28
  --pin llama.cpp=94be107ac2f2
  --pin mlx-lm=3c5fda5c25b7
  --pin mlx-dspark=70dd0763b7e6
  --pin uzu=eaf044ebd8bb
)
if [[ "${RUN_SPLASH}" == "1" ]]; then
  PREPARE_ENGINES="${PREPARE_ENGINES},splash"
  PIN_FLAGS+=(--pin splash=63603d4664ba)
fi
if [[ "${RUN_STRATA}" == "1" ]]; then
  PREPARE_ENGINES="${PREPARE_ENGINES},strata"
  PIN_FLAGS+=(--pin strata=8db8753d5585)
fi

${BENCH} \
  --models qwen3.8-27b,inkling-2-mini,muse-glimmer-1.5-30b \
  --engines "${PREPARE_ENGINES}" \
  --suites prefill,decode,concurrent,multiturn,vision,vision_concurrent \
  --speculative-mode both \
  "${PIN_FLAGS[@]}" \
  --prepare-only

QWEN_MLX="${BENCH_HOME}/models/qwen3.8-27b/mlx"
QWEN_UZU="${BENCH_HOME}/models/qwen3.8-27b/uzu"
QWEN_DF2_BF16="${BENCH_HOME}/models/qwen3.8-27b/dflash2-bf16"

if [[ -z "${INKLING_MLX:-}" ]]; then
  if [[ -d "${BENCH_HOME}/models/inkling-2-mini/mlx-q4-dynamic" ]]; then
    INKLING_MLX="${BENCH_HOME}/models/inkling-2-mini/mlx-q4-dynamic"
  else
    INKLING_MLX="${BENCH_HOME}/models/inkling-2-mini/mlx"
  fi
fi
INKLING_DF2_BF16="${BENCH_HOME}/models/inkling-2-mini/dflash2-bf16"
INKLING_DF2_GENIE="${INKLING_DF2_GENIE:-${INKLING_DF2_BF16}}"

RUN_FLAGS=(--no-update --skip-build --align-concurrency --force-drafter --cooldown-s 30)

# ---------------------------------------------------------------------------
# 1. Qwen3.8-27B (4-bit) — Factory Defaults + Leveled Comparisons
# ---------------------------------------------------------------------------
# 1a. Text baseline & +dflash2 (Prefix Cache OFF, conc = 2, 4, 8)
${BENCH} --model qwen3.8-27b --engines genie,omlx,llama.cpp,mlx-lm,mlx-dspark \
  --speculative-mode both --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

# 1b. Multi-turn prefix similarity 0/20/50/80% (Prefix Cache ON, conc = 8)
${BENCH} --model qwen3.8-27b --engines genie,omlx \
  --speculative-mode both --suites multiturn --concurrencies 8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model qwen3.8-27b --engines llama.cpp,mlx-lm,mlx-dspark \
  --speculative-mode off --suites multiturn --concurrencies 8 \
  --prefix-cache on "${RUN_FLAGS[@]}"

# 1c. Same-model PK on uzu checkpoint (trymirai/Qwen3.8-27B-M, pure GPU)
${BENCH} --model qwen3.8-27b --engines uzu --speculative-mode on \
  --profile uzu --suites prefill,decode --prefix-cache off "${RUN_FLAGS[@]}"
${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
  --profile uzu --draft-dir "genie=${QWEN_DF2_BF16}" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off "${RUN_FLAGS[@]}"
${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
  --profile uzu --draft-dir "genie=${QWEN_DF2_BF16}" \
  --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
if [[ -d "${QWEN_UZU}/speculator" ]]; then
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
    --profile uzu --draft-dir "genie=${QWEN_UZU}/speculator" \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 \
    --prefix-cache off "${RUN_FLAGS[@]}"
fi

# 1d. Multimodal Vision (1024x1024, cold 1x-8x & multi-turn reuse)
${BENCH} --model qwen3.8-27b --engines genie,omlx,llama.cpp --speculative-mode both \
  --suites vision,vision_concurrent --concurrencies 2,4,8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

if [[ "${RUN_SPLASH}" == "1" ]]; then
  # genie (splash config): int8 KV + int8 W4A8 activations + int8 cached GDN state
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 \
    --prefix-cache off --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode both \
    --suites multiturn --concurrencies 8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
    --suites vision,vision_concurrent --concurrencies 2,4,8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 \
    --genie-cached-state-format int8 "${RUN_FLAGS[@]}"

  # splash factory & splash (genie config)
  for EXTRA in "" "--splash-aligned --splash-disable-ane"; do
    # shellcheck disable=SC2086
    ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
      --model-dir "splash=${QWEN_MLX}" ${EXTRA} \
      --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
      --model-dir "splash=${QWEN_MLX}" ${EXTRA} \
      --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
      --model-dir "splash=${QWEN_MLX}" ${EXTRA} \
      --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"
  done
fi

# ---------------------------------------------------------------------------
# 2. Inkling-2-Mini (4-bit Looped MoE) — Factory Defaults + Leveled Comparisons
# ---------------------------------------------------------------------------
# 2a. genie factory (text, multi-turn, vision)
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 \
  --prefix-cache off --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
  --suites multiturn --concurrencies 8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
  --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
  --suites vision,vision_concurrent --concurrencies 2,4,8 \
  --prefix-cache on --genie-kv-format bf16 --genie-activation-format bf16 "${RUN_FLAGS[@]}"

# 2b. omlx, mlx-dspark & llama.cpp factory (text, multi-turn, vision)
${BENCH} --model inkling-2-mini --engines omlx,mlx-dspark,llama.cpp --speculative-mode both \
  --model-dir "omlx=${INKLING_MLX}" --model-dir "mlx-dspark=${INKLING_MLX}" \
  --draft-dir "mlx-dspark=${INKLING_DF2_BF16}" \
  --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines omlx,mlx-dspark,llama.cpp --speculative-mode off \
  --model-dir "omlx=${INKLING_MLX}" --model-dir "mlx-dspark=${INKLING_MLX}" \
  --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
${BENCH} --model inkling-2-mini --engines omlx,llama.cpp --speculative-mode off \
  --model-dir "omlx=${INKLING_MLX}" \
  --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"

if [[ "${RUN_SPLASH}" == "1" ]]; then
  # genie (splash config)
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
    --suites prefill,decode,concurrent --concurrencies 2,4,8 \
    --prefix-cache off --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode both \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
    --suites multiturn --concurrencies 8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode on \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
    --suites vision,vision_concurrent --concurrencies 2,4,8 \
    --prefix-cache on --genie-kv-format int8 --genie-activation-format int8 "${RUN_FLAGS[@]}"

  # splash factory & splash (genie config)
  for EXTRA in "" "--splash-aligned"; do
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DF2_BF16}" \
      ${EXTRA} --suites prefill,decode,concurrent --concurrencies 2,4,8 --prefix-cache off "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DF2_BF16}" \
      ${EXTRA} --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    # shellcheck disable=SC2086
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DF2_BF16}" \
      ${EXTRA} --suites vision,vision_concurrent --concurrencies 2,4,8 --prefix-cache on "${RUN_FLAGS[@]}"
  done
fi

if [[ "${RUN_STRATA}" == "1" ]]; then
  STRATA_EXACT_PRESETS=(default)
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    STRATA_EXACT_PRESETS+=(m5-exact)
  fi
  for PRESET in "${STRATA_EXACT_PRESETS[@]}"; do
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites prefill,decode,concurrent --concurrencies 2,4,8 \
      --prefix-cache off "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset "${PRESET}" \
      --speculative-mode off --suites vision,vision_concurrent --concurrencies 2,4,8 \
      --prefix-cache on "${RUN_FLAGS[@]}"
  done
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites prefill,decode,concurrent --concurrencies 2,4,8 \
      --prefix-cache off "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites multiturn --concurrencies 8 --prefix-cache on "${RUN_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines strata --strata-preset m5-fast \
      --speculative-mode on --suites vision,vision_concurrent --concurrencies 2,4,8 \
      --prefix-cache on "${RUN_FLAGS[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# 3. Optional: AgentX Long-Horizon Coding Replay (Speculative ON, c=2, 128K)
# ---------------------------------------------------------------------------
if [[ "${RUN_AGENTX}" == "1" ]]; then
  AGENTX_FLAGS=(
    --agentx --suites agentx
    --agentx-duration "${AGENTX_DURATION}" --agentx-concurrency 2
    --context 131072 --align-concurrency --concurrency 2 --prefix-cache on
    --agentx-temperature 0.6 --agentx-top-p 0.95 --agentx-top-k 20 --agentx-seed 42
    "${RUN_FLAGS[@]}"
  )

  # Qwen3.8-27B: 2x2 config-aligned (genie/splash) + native mlx-dspark, llama.cpp
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
    --profile splash "${AGENTX_FLAGS[@]}"
  ${BENCH} --model qwen3.8-27b --engines genie --speculative-mode on \
    --profile genie "${AGENTX_FLAGS[@]}"
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
      --model-dir "splash=${QWEN_MLX}" --profile splash "${AGENTX_FLAGS[@]}"
    ${BENCH} --model qwen3.8-27b --engines splash --speculative-mode on \
      --model-dir "splash=${QWEN_MLX}" --profile genie "${AGENTX_FLAGS[@]}"
  fi
  ${BENCH} --model qwen3.8-27b --engines mlx-dspark,llama.cpp \
    --speculative-mode on --profile native "${AGENTX_FLAGS[@]}"

  # Inkling-2-Mini: 2x2 config-aligned (genie/splash) + native mlx-dspark
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode on \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
    --profile splash "${AGENTX_FLAGS[@]}"
  ${BENCH} --model inkling-2-mini --engines genie --speculative-mode on \
    --model-dir "genie=${INKLING_MLX}" --draft-dir "genie=${INKLING_DF2_GENIE}" \
    --profile genie "${AGENTX_FLAGS[@]}"
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DF2_BF16}" \
      --profile splash "${AGENTX_FLAGS[@]}"
    ${BENCH} --model inkling-2-mini --engines splash --speculative-mode on \
      --model-dir "splash=${INKLING_MLX}" --draft-dir "splash=${INKLING_DF2_BF16}" \
      --profile genie "${AGENTX_FLAGS[@]}"
  fi
  ${BENCH} --model inkling-2-mini --engines mlx-dspark --speculative-mode on \
    --model-dir "mlx-dspark=${INKLING_MLX}" --draft-dir "mlx-dspark=${INKLING_DF2_BF16}" \
    --profile native "${AGENTX_FLAGS[@]}"

  # Qwen4-35B-A3B: genie vs splash (RUN_SPLASH=1) vs kapitsa (RUN_KAPITSA=1)
  ${BENCH} --model qwen4-35b-a3b --engines genie --speculative-mode on \
    --profile splash "${AGENTX_FLAGS[@]}"
  ${BENCH} --model qwen4-35b-a3b --engines genie --speculative-mode on \
    --profile genie "${AGENTX_FLAGS[@]}"
  if [[ "${RUN_SPLASH}" == "1" ]]; then
    ${BENCH} --model qwen4-35b-a3b --engines splash --speculative-mode on \
      --profile splash "${AGENTX_FLAGS[@]}"
    ${BENCH} --model qwen4-35b-a3b --engines splash --speculative-mode on \
      --profile genie "${AGENTX_FLAGS[@]}"
  fi
  if [[ "${RUN_KAPITSA:-0}" == "1" ]]; then
    ${BENCH} --model qwen4-35b-a3b --engines kapitsa --speculative-mode on \
      --profile native "${AGENTX_FLAGS[@]}"
  fi
fi

# ---------------------------------------------------------------------------
# 4. Muse-Glimmer-1.5-30B (4-bit Dense) — genie vs splash (2x2 Matrix)
# ---------------------------------------------------------------------------
if [[ "${RUN_SPLASH}" == "1" ]]; then
  MUSE_TEXT_SUITES="prefill,decode,concurrent"
  MUSE_CACHE_SUITES="multiturn,vision"
  MUSE_CONC="2,4"
  # 4a. --profile splash: genie+df2 (splash config) vs splash factory (symmetric MLX)
  ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
    --profile splash --suites "${MUSE_TEXT_SUITES}" --concurrencies "${MUSE_CONC}" \
    --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
    --profile splash --suites "${MUSE_CACHE_SUITES}" --concurrencies "${MUSE_CONC}" \
    --prefix-cache on "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
    --speculative-mode on --profile splash --suites "${MUSE_TEXT_SUITES}" \
    --concurrencies "${MUSE_CONC}" --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
    --speculative-mode on --profile splash --suites "${MUSE_CACHE_SUITES}" \
    --concurrencies "${MUSE_CONC}" --prefix-cache on "${RUN_FLAGS[@]}"

  # 4b. --profile genie: genie+df2 factory vs splash+df2 (genie config, symmetric MLX)
  ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode both \
    --profile genie --suites "${MUSE_TEXT_SUITES}" --concurrencies "${MUSE_CONC}" \
    --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode both \
    --profile genie --suites "${MUSE_CACHE_SUITES}" --concurrencies "${MUSE_CONC}" \
    --prefix-cache on "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
    --speculative-mode on --profile genie --suites "${MUSE_TEXT_SUITES}" \
    --concurrencies "${MUSE_CONC}" --prefix-cache off "${RUN_FLAGS[@]}"
  ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
    --speculative-mode on --profile genie --suites "${MUSE_CACHE_SUITES}" \
    --concurrencies "${MUSE_CONC}" --prefix-cache on "${RUN_FLAGS[@]}"

  # 4c. Optional AgentX coding replay (128K, c = 2)
  if [[ "${RUN_AGENTX}" == "1" ]]; then
    MUSE_AGENTX_FLAGS=(
      --agentx --suites agentx
      --agentx-duration "${AGENTX_DURATION}" --agentx-concurrency 2
      --context 131072 --align-concurrency --concurrency 2 --prefix-cache on
      --agentx-temperature 0.6 --agentx-top-p 0.95 --agentx-top-k 20 --agentx-seed 42
      "${RUN_FLAGS[@]}"
    )
    ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
      --profile splash "${MUSE_AGENTX_FLAGS[@]}"
    ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
      --speculative-mode on --profile splash "${MUSE_AGENTX_FLAGS[@]}"
    ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
      --profile genie "${MUSE_AGENTX_FLAGS[@]}"
    ${BENCH} --model muse-glimmer-1.5-30b --engines splash --splash-model-format mlx \
      --speculative-mode on --profile genie "${MUSE_AGENTX_FLAGS[@]}"
    # Folded-Hadamard HqK4V3 global KV arms (factory W4A16 & splash-aligned W4A8 + masked EOS)
    ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
      --genie-kv-format hqk4v3 --genie-activation-format bf16 \
      --genie-prefix-cache-cold --genie-prefix-cache-disk-quota 8g \
      "${MUSE_AGENTX_FLAGS[@]}"
    ${BENCH} --model muse-glimmer-1.5-30b --engines genie --speculative-mode on \
      --genie-kv-format hqk4v3 --genie-activation-format auto \
      --genie-mask-eos-on-ignore-eos \
      --genie-prefix-cache-cold --genie-prefix-cache-disk-quota 8g \
      "${MUSE_AGENTX_FLAGS[@]}"
  fi
fi
