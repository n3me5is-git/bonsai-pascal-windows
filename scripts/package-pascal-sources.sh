#!/usr/bin/env bash
set -euo pipefail

readonly buun_source='1e50db7be8e87d80d660f6ea18e01f2a599ffcba'
readonly joris_source='2c106ec878efa05c086b2309515c7ac2190df2bb'
readonly prism_source='9470eb93d407b2f6457b18b5910e84c95a0bb041'
readonly buun_build_tag='pascal-preview-47229839794'
readonly prism_build_commit='730e2bd7f473c22da813d36b9ab76d612056d19d'
readonly buun_launcher_commit='80166cb18839335fe0d80a2e12966f1a522b907e'

root="$(pwd)"
work="$root/release-build"
source_bundle="$work/bonsai-pascal-sources"
mkdir -p "$source_bundle"/{buun,prismml,build-recipes/{buun,prismml,joris}} "$root/release"

git fetch --no-tags --depth=1 origin "$buun_build_tag"
buun_recipe="$(git rev-parse FETCH_HEAD)"
git fetch --no-tags --depth=1 origin "$prism_build_commit" "$buun_launcher_commit"

git archive "$buun_recipe" scripts/apply-joris.py scripts/port-pascal.py .github/workflows/build-joris.yml |
    tar -xf - -C "$source_bundle/build-recipes/buun"
git archive "$prism_build_commit" patches/prism-pascal-sm61.patch patches/prism-gdn-sm61.patch \
    patches/prism-turbo3-sm61.patch .github/workflows/build-prism-pascal.yml scripts/start-prism-pascal.ps1 |
    tar -xf - -C "$source_bundle/build-recipes/prismml"
git show "$buun_launcher_commit:scripts/start-joris.ps1" > "$source_bundle/build-recipes/buun/scripts/start-joris.ps1"
cp scripts/measure-prefix.ps1 scripts/measure-checkpoint.ps1 scripts/complete-windows-runtime.ps1 \
    .github/workflows/release-paired-pascal.yml "$source_bundle/build-recipes/"
cp -r licenses "$source_bundle/"

fetch_tree() {
    local url="$1" revision="$2" tree="$3"
    git init -q "$tree"
    git -C "$tree" config core.autocrlf false
    git -C "$tree" fetch --no-tags --depth=1 "$url" "$revision"
    git -C "$tree" checkout -q --detach FETCH_HEAD
    test "$(git -C "$tree" rev-parse HEAD)" = "$revision"
}

fetch_tree https://github.com/spiritbuun/buun-llama-cpp.git "$buun_source" "$work/buun"
fetch_tree https://github.com/joris-sta/llama-cpp-pascal.git "$joris_source" "$work/joris"
fetch_tree https://github.com/PrismML-Eng/llama.cpp.git "$prism_source" "$work/prismml"

git -C "$work/joris" archive HEAD -- LICENSE patches |
    tar -xf - -C "$source_bundle/build-recipes/joris"

python3 "$source_bundle/build-recipes/buun/scripts/apply-joris.py" "$work/buun" "$work/joris/patches"
python3 "$source_bundle/build-recipes/buun/scripts/port-pascal.py" "$work/buun"

for name in prism-pascal-sm61 prism-gdn-sm61 prism-turbo3-sm61; do
    overlay="$source_bundle/build-recipes/prismml/patches/$name.patch"
    git -C "$work/prismml" apply --check "$overlay"
    git -C "$work/prismml" apply "$overlay"
done

for name in buun prismml; do
    git -C "$work/$name" add -A
    git -C "$work/$name" diff --cached --check
    git -C "$work/$name" archive "$(git -C "$work/$name" write-tree)" |
        tar -xf - -C "$source_bundle/$name"
done

cat > "$source_bundle/README.txt" <<EOF
Pascal Windows source bundle

buun/ and prismml/ contain the engine sources with the release patches applied.
The build-recipes/ directory contains the pinned workflows, patches and launchers.
The embedded Web UI is built from the included upstream UI sources and lockfiles.

Buun upstream: $buun_source
Buun build recipe tag: $buun_build_tag
Joris patch revision: $joris_source
Buun launcher update: $buun_launcher_commit
PrismML upstream: $prism_source
PrismML build recipe commit: $prism_build_commit

CUDA 12.4.1, MSVC, native sm_61
EOF

tar -czf "$root/release/bonsai-pascal-sources.tar.gz" -C "$work" bonsai-pascal-sources
tar -tzf "$root/release/bonsai-pascal-sources.tar.gz" > "$work/source-files.txt"
for path in buun/CMakeLists.txt prismml/CMakeLists.txt \
    prismml/ggml/src/ggml-cuda/turbo3-pascal.cu \
    prismml/ggml/src/ggml-cuda/gdn-chunk-pascal.cuh; do
    grep -Fxq "bonsai-pascal-sources/$path" "$work/source-files.txt"
done
