#!/usr/bin/env bash
# Install selected benchmark CLIs at the pinned Linux x86_64 versions.
set -euo pipefail
release_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$release_root"

usage() {
  printf '%s\n' 'Usage: scripts/install_runtimes.sh [--gvisor] [--codecs] claude-code|codex|dsh|openclaw ...'
}

runtimes=()
gvisor=false
codecs=false
for argument in "$@"; do
  case "$argument" in
    -h|--help) usage; exit 0 ;;
    --gvisor) gvisor=true ;;
    --codecs) codecs=true ;;
    claude-code) runtimes+=(claude) ;;
    dsh) runtimes+=(deepseek) ;;
    codex|openclaw) runtimes+=("$argument") ;;
    *) usage >&2; exit 2 ;;
  esac
done
if (( ${#runtimes[@]} == 0 )) && [[ $gvisor == false ]]; then
  usage >&2
  exit 2
fi
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
  printf '%s\n' 'The pinned CLI and codec packages require Linux x86_64.' >&2
  exit 1
fi
mkdir -p .tools/_install-cache/config
: > .tools/_install-cache/config/npm-user.conf
: > .tools/_install-cache/config/npm-global.conf
export npm_config_userconfig="$release_root/.tools/_install-cache/config/npm-user.conf"
export npm_config_globalconfig="$release_root/.tools/_install-cache/config/npm-global.conf"
export npm_config_update_notifier=false npm_config_audit=false npm_config_fund=false
export npm_config_cache="${CAMACT_INSTALL_CACHE:-$release_root/.tools/_install-cache/npm}"
downloads=()
if (( ${#runtimes[@]} > 0 )); then downloads+=(node); fi
if [[ $gvisor == true ]]; then downloads+=(gvisor); fi
python3 - "$release_root" "${downloads[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

root = Path(sys.argv[1])
lock = json.loads((root / 'harness/native_harness/runtimes.json').read_text())
for name in sys.argv[2:]:
    entry = lock[name]
    target = root / '.tools' / ('node' if name == 'node' else 'gvisor/' + entry['version'])
    binary = target / ('bin/node' if name == 'node' else 'runsc')
    if binary.is_file() and entry['version'] in subprocess.check_output([str(binary), '--version'], text=True):
        continue
    archive = root / '.tools/_install-cache' / entry['url'].rsplit('/', 1)[-1]
    algorithm = 'sha256' if 'sha256' in entry else 'sha512'

    def verified(path):
        if not path.is_file():
            return False
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, algorithm).hexdigest() == entry[algorithm]

    if not verified(archive):
        partial = archive.with_suffix(archive.suffix + '.partial')
        with urllib.request.urlopen(entry['url'], timeout=180) as response, partial.open('wb') as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        if not verified(partial):
            raise SystemExit(f'{name}: archive digest mismatch')
        partial.replace(archive)
    target.mkdir(parents=True, exist_ok=True)
    if name == 'node':
        subprocess.run(['tar', '-xJf', str(archive), '--strip-components=1', '-C', str(target)], check=True)
    else:
        with tarfile.open(archive) as package:
            package.extractall(target, filter='data')
    if not binary.is_file():
        raise SystemExit(f'{name}: executable missing after extraction')
PY
export PATH="$release_root/.tools/node/bin:$PATH"
for runtime_name in "${runtimes[@]}"; do
  package_dir="$release_root/.tools/$runtime_name"
  mkdir -p "$package_dir"
  cp "harness/native_harness/packages/$runtime_name/package.json" \
     "harness/native_harness/packages/$runtime_name/package-lock.json" "$package_dir/"
  npm ci --prefix "$package_dir" --no-audit --no-fund
  case "$runtime_name" in
    claude)
      python3 -B -m harness.native_harness.codecs.build claude
      ;;
    codex)
      if [[ $codecs == true ]]; then python3 -B -m harness.native_harness.codecs.build codex; fi
      ;;
  esac
done
