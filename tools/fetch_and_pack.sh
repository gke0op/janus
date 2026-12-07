#!/usr/bin/env bash
set -euo pipefail

# Stream-download and quantize Qwen3.8-27B (or Qwen3.5-27B) + native 1-layer MTP head
# + Qwen3.5-2B drafter into compact .jns / .jnsm packs without retaining raw multi-GB
# safetensors shards on disk.
#
# Usage:
#   ./tools/fetch_and_pack.sh                     # packs Qwen3.8-27B + MTP head + Qwen3.5-2B
#   ./tools/fetch_and_pack.sh --qwen35            # packs Qwen3.5-27B + Qwen3.5-2B
#   ./tools/fetch_and_pack.sh --mtp-only          # packs only Qwen3.8-27B native MTP head (228 MiB)
#   ./tools/fetch_and_pack.sh --draft-only        # packs only Qwen3.5-2B drafter

TARGET_REPO="mlx-community/Qwen3.8-27B-4bit"
TARGET_DIR="models/qwen38-27b"
MTP_REPO="Qwen/Qwen3.8-27B"
MTP_SHARD="model-00018-of-00018.safetensors"
MTP_PRESET="q4_had"
DRAFT_REPO="mlx-community/Qwen3.5-2B-4bit"
DRAFT_DIR="models/qwen35-2b"
PRESET="q2_attn_q3"
DRAFT_PRESET="q4_had"
DO_TARGET=1
DO_MTP=1
DO_DRAFT=1
BIN="./zig-out/bin/janus"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --qwen35)
      TARGET_REPO="mlx-community/Qwen3.5-27B-4bit"
      TARGET_DIR="models/qwen35-27b"
      DO_MTP=0
      shift
      ;;
    --target-repo)
      TARGET_REPO="$2"
      shift 2
      ;;
    --target-dir)
      TARGET_DIR="$2"
      shift 2
      ;;
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --mtp-only)
      DO_TARGET=0
      DO_DRAFT=0
      DO_MTP=1
      shift
      ;;
    --no-mtp)
      DO_MTP=0
      shift
      ;;
    --draft-only)
      DO_TARGET=0
      DO_MTP=0
      shift
      ;;
    --target-only)
      DO_DRAFT=0
      DO_MTP=0
      shift
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "Building janus first..."
  zig build --release=safe
fi

pack_hf_repo() {
  local repo="$1"
  local out_dir="$2"
  local preset="$3"
  local out_file="$out_dir/${preset}.jns"
  local tmp_dir="$out_dir/.shards_tmp"

  mkdir -p "$out_dir" "$tmp_dir"
  echo "=== Fetching metadata for $repo -> $out_file ==="
  curl -fL --retry 3 "https://huggingface.co/${repo}/resolve/main/config.json" -o "$out_dir/config.json"
  curl -fL --retry 3 "https://huggingface.co/${repo}/resolve/main/tokenizer.json" -o "$out_dir/tokenizer.json"

  "$BIN" init --config "$out_dir/config.json" --out "$out_file" --preset "$preset"

  if curl -fsL "https://huggingface.co/${repo}/resolve/main/model.safetensors.index.json" -o "$tmp_dir/index.json"; then
    local shards
    shards=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(sorted(set(d["weight_map"].values()))))' "$tmp_dir/index.json")
    for shard in $shards; do
      echo "--- Streaming shard: $shard ---"
      curl -fL --retry 3 --progress-bar "https://huggingface.co/${repo}/resolve/main/${shard}" -o "$tmp_dir/${shard}"
      "$BIN" pack-shard --pack "$out_file" --shard "$tmp_dir/${shard}"
      rm -f "$tmp_dir/${shard}"
    done
  else
    echo "--- Streaming single shard: model.safetensors ---"
    curl -fL --retry 3 --progress-bar "https://huggingface.co/${repo}/resolve/main/model.safetensors" -o "$tmp_dir/model.safetensors"
    "$BIN" pack-shard --pack "$out_file" --shard "$tmp_dir/model.safetensors"
    rm -f "$tmp_dir/model.safetensors"
  fi
  rm -rf "$tmp_dir"
  ls -lh "$out_file"
}

pack_mtp_head() {
  local repo="$1"
  local shard="$2"
  local out_dir="$3"
  local preset="$4"
  local out_file="$out_dir/mtp_q4.jnsm"
  local tmp_dir="$out_dir/.mtp_tmp"

  mkdir -p "$out_dir" "$tmp_dir"
  if [[ ! -f "$out_dir/config.json" ]]; then
    curl -fL --retry 3 "https://huggingface.co/${repo}/resolve/main/config.json" -o "$out_dir/config.json"
  fi
  echo "=== Streaming MTP shard $shard from $repo -> $out_file ($preset) ==="
  curl -fL --retry 3 --progress-bar "https://huggingface.co/${repo}/resolve/main/${shard}" -o "$tmp_dir/${shard}"
  "$BIN" pack-mtp --config "$out_dir/config.json" --shard "$tmp_dir/${shard}" --out "$out_file" --preset "$preset"
  rm -rf "$tmp_dir"
  ls -lh "$out_file"
}

if [[ "$DO_DRAFT" -eq 1 ]]; then
  pack_hf_repo "$DRAFT_REPO" "$DRAFT_DIR" "$DRAFT_PRESET"
fi
if [[ "$DO_TARGET" -eq 1 ]]; then
  pack_hf_repo "$TARGET_REPO" "$TARGET_DIR" "$PRESET"
fi
if [[ "$DO_MTP" -eq 1 ]]; then
  pack_mtp_head "$MTP_REPO" "$MTP_SHARD" "$TARGET_DIR" "$MTP_PRESET"
fi
