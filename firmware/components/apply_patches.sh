#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCHES_DIR="${SCRIPT_DIR}/patches"

shopt -s nullglob
for comp_dir in "${PATCHES_DIR}"/*/; do
  comp_name="$(basename "${comp_dir}")"
  target_dir="${SCRIPT_DIR}/${comp_name}"
  patches=("${comp_dir}"*.patch)

  if [[ ${#patches[@]} -eq 0 ]]; then
    continue
  fi

  if [[ ! -d "${target_dir}" ]]; then
    echo "ERRO: componente ausente: ${target_dir}" >&2
    exit 1
  fi

  for patch in "${patches[@]}"; do
    patch_name="$(basename "${patch}")"
    if git -C "${target_dir}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
      echo "[skip] ${comp_name}/${patch_name}"
    else
      git -C "${target_dir}" apply --check "${patch}"
      git -C "${target_dir}" apply "${patch}"
      echo "[applied] ${comp_name}/${patch_name}"
    fi
  done
done
