#!/bin/zsh
set -euo pipefail

script_dir=${0:A:h}
repository_root=${script_dir:h}
environment_name=${1:-rplu-rates-native}
rplu_commit=24f950698227e8db3333f048a2d7f537d7748db6
fmm2d_commit=550dae5b77b1e006c8ffae37fc832f8c2b536871

if [[ $(uname -s) != Darwin || $(uname -m) != arm64 ]]; then
    print -u2 "This setup script targets macOS on Apple silicon."
    exit 1
fi

for command_name in conda brew git; do
    if ! command -v ${command_name} >/dev/null; then
        print -u2 "Missing required command: ${command_name}"
        exit 1
    fi
done

conda env update \
    --name "${environment_name}" \
    --file "${script_dir}/cauchy_comp_fmm2d_environment.yml" \
    --prune
for formula in cmake boost tbb xsimd; do
    brew list --versions "${formula}" >/dev/null || brew install "${formula}"
done

build_dir=$(mktemp -d "${TMPDIR:-/tmp}/rplu-deps.XXXXXXXX")
trap 'rm -rf -- "${build_dir}"' EXIT
rakau_directory=${build_dir}/rplu/rakau
fmm2d_directory=${build_dir}/fmm2d

fetch_dependency() {
    local url=$1 revision=$2 directory=$3
    git init --quiet "${directory}"
    git -C "${directory}" fetch --quiet --depth=1 "${url}" "${revision}"
    git -C "${directory}" checkout --quiet --detach "${revision}"
}

fetch_dependency https://github.com/ma-gilles/rplu.git "${rplu_commit}" "${build_dir}/rplu"

cmake -S "${rakau_directory}" -B "${build_dir}/rakau-build" \
    -DCMAKE_PREFIX_PATH="$(brew --prefix)" \
    -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_C_COMPILER=/usr/bin/clang
cmake --build "${build_dir}/rakau-build" --target rakau_gb_ub --parallel

fetch_dependency https://github.com/flatironinstitute/fmm2d.git "${fmm2d_commit}" "${fmm2d_directory}"

cp "${fmm2d_directory}/make.inc.macos_arm64.gnu" \
    "${fmm2d_directory}/make.inc"
conda run --no-capture-output --name "${environment_name}" \
    sh -c 'exec make -C "$1" -j"$2" "FC=$FC" lib' \
    sh "${fmm2d_directory}" "$(sysctl -n hw.physicalcpu)"

conda run --no-capture-output --name "${environment_name}" \
    sh -c 'install -m 755 "$1" "$2" "$CONDA_PREFIX/lib/"' \
    sh "${rakau_directory}/librakau_gb_ub.so" "${fmm2d_directory}/lib/libfmm2d.so"

print
print "Setup complete. Reproduce the experiment and figure with:"
print -r -- "cd ${(q)repository_root}"
print "conda run --no-capture-output --name ${environment_name} \\"
print "  python code/benchmark_loewner_three_native.py"
