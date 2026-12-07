#!/usr/bin/env bash
# Inside the oracle image (`just oracle-container`): the tree, mounted read-only at /src, is copied to
# a writable /work without its `target/` and `data/`; the workstation's `data/`, when mounted at
# /data, takes the place of the latter. The engines are held to `tools/tool-manifest.tsv`, allowing
# the image's own builds of the engines no rpm owns (Sollya and FPTaylor), and
# `derivations/verify.sh --strict` writes its check names to the file named by the one argument.
# Exits 1 if either is red.
set -uo pipefail
names=${1:?usage: run-strict.sh NAMES-FILE}
# The engines the image leaves out, as EXPECTED_SKIPS names verify.sh's allowed skips: no check of
# verify.sh runs Julia or Kani. Julia writes fixtures that the Rust tests read (`derivations/*.jl`),
# and Kani is `just kani`'s; both stay in the manifest, recorded on the workstation. Any other engine
# the image lacks is red.
EXPECTED_MISSING=(julia 'julia:*' kani)
mkdir -p /work/spacelab
tar -C /src --exclude=./target --exclude=./data --exclude=./.git -cf - . | tar -C /work/spacelab -xf - || exit 1
[ ! -d /data ] || ln -s /data /work/spacelab/data
cd /work/spacelab || exit 1
python3 -I tools/tool-manifest.py --check --allow-rebuilt "${EXPECTED_MISSING[@]/#/--expected-missing=}"
manifest=$?
start=$SECONDS
CARGO_TARGET_DIR=/work/target CARGO_BUILD_JOBS=4 derivations/verify.sh --strict --names "$names"
verify=$?
printf 'manifest check exit %d, verify.sh --strict exit %d after %d s\n' "$manifest" "$verify" "$((SECONDS - start))"
[ "$manifest" -eq 0 ] && [ "$verify" -eq 0 ]
