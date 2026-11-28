#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd "$(dirname "$0")" && pwd)
environment_name=${1:-rplu-rates-figures}

if ! command -v conda >/dev/null; then
    echo "Missing required command: conda" >&2
    exit 1
fi

conda env update \
    --name "${environment_name}" \
    --file "${script_dir}/rpchol_bounds_comp_environment.yml" \
    --prune

printf '\nRun the RPCholesky comparison from the repository root with\n'
printf 'conda run --no-capture-output --name "%s" python code/rpchol_bounds_comp.py\n' "${environment_name}"
