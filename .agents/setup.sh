#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Strip non-interactive early-return guard from ~/.bashrc and persist PATH idempotently
touch "$HOME/.bashrc"
sed -i '/case \$- in/,/esac/d' "$HOME/.bashrc" 2>/dev/null || true
PATH_EXPORT='export PATH="$HOME/.juliaup/bin:$HOME/.local/bin:/opt/pipx/bin:$PATH"'
if ! grep -qxF "$PATH_EXPORT" "$HOME/.bashrc"; then
  printf '\n%s\n' "$PATH_EXPORT" >> "$HOME/.bashrc"
fi
export PATH="$HOME/.juliaup/bin:$HOME/.local/bin:/opt/pipx/bin:$PATH"
mkdir -p "$HOME/.local/bin"

# Install lightweight system packages needed for headless plotting and LaTeX
APT_PACKAGES=(
  dvipng
  ghostscript
  cm-super
  texlive-latex-recommended
  texlive-latex-extra
  texlive-fonts-recommended
  texlive-luatex
  latexmk
  libxt6
  libxrender1
  libxext6
  libgl1
)
is_pkg_installed() {
  local pkg="$1"
  if dpkg -s "$pkg" 2>/dev/null | grep -q '^Status: install ok installed'; then
    return 0
  fi
  if [ "$pkg" = "libxt6" ] && dpkg -s libxt6t64 2>/dev/null | grep -q '^Status: install ok installed'; then
    return 0
  fi
  return 1
}

MISSING_PACKAGES=()
for pkg in "${APT_PACKAGES[@]}"; do
  if ! is_pkg_installed "$pkg"; then
    MISSING_PACKAGES+=("$pkg")
  fi
done
if [ "${#MISSING_PACKAGES[@]}" -gt 0 ]; then
  SUDO=""
  if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
  fi
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "${MISSING_PACKAGES[@]}"
fi

# Install Julia 1.13.5 (matching lectures/Manifest.toml and .github/workflows/ci.yml)
JULIA_VERSION="1.13.5"

install_julia_fallback() {
  echo "Falling back to direct Julia ${JULIA_VERSION} tarball installation..." >&2
  local arch tmp_tgz install_dir
  arch="$(uname -m)"
  if [ "$arch" != "x86_64" ]; then
    echo "Unsupported architecture for Julia fallback tarball: $arch" >&2
    return 1
  fi
  install_dir="$HOME/.local/julia-${JULIA_VERSION}"
  if [ ! -x "$install_dir/bin/julia" ]; then
    tmp_tgz="$(mktemp "/tmp/julia-${JULIA_VERSION}.XXXXXX.tar.gz")"
    curl -fsSL "https://julialang-s3.julialang.org/bin/linux/x64/1.13/julia-${JULIA_VERSION}-linux-x86_64.tar.gz" -o "$tmp_tgz"
    mkdir -p "$install_dir"
    tar -xzf "$tmp_tgz" -C "$install_dir" --strip-components=1
    rm -f "$tmp_tgz"
  fi
  ln -sfn "$install_dir/bin/julia" "$HOME/.local/bin/julia"
  if [ -e "$HOME/.juliaup/bin/julia" ] && ! "$HOME/.juliaup/bin/julia" --version 2>/dev/null | grep -qF "julia version ${JULIA_VERSION}"; then
    rm -f "$HOME/.juliaup/bin/julia"
  fi
}

if ! command -v julia >/dev/null 2>&1 || ! julia --version 2>/dev/null | grep -qF "julia version ${JULIA_VERSION}"; then
  if ! command -v juliaup >/dev/null 2>&1; then
    if ! curl -fsSL https://install.julialang.org | sh -s -- -y --add-to-path no; then
      echo "juliaup installation failed" >&2
    fi
  fi
  if command -v juliaup >/dev/null 2>&1; then
    if ! (juliaup add "${JULIA_VERSION}" && juliaup default "${JULIA_VERSION}"); then
      install_julia_fallback
    fi
  else
    install_julia_fallback
  fi
fi

julia --version

# Set up Python 3.11 virtual environment at $REPO_ROOT/.venv via uv
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 UV_INSTALL_DIR="$HOME/.local/bin" sh
fi

uv python install 3.11

if [ ! -x "$REPO_ROOT/.venv/bin/python" ] || ! "$REPO_ROOT/.venv/bin/python" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)' 2>/dev/null; then
  rm -rf "$REPO_ROOT/.venv"
  uv venv --python 3.11 --seed "$REPO_ROOT/.venv"
fi

uv pip install --python "$REPO_ROOT/.venv/bin/python" -r "$REPO_ROOT/requirements.txt"

# Idempotently install IJulia and JuliaFormatter in the default @v1.13 env and register version-free kernel
JULIA_PKG_PRECOMPILE_TASKS="${JULIA_PKG_PRECOMPILE_TASKS:-2}" \
  julia --startup-file=no -e '
using Pkg
pkgs = ["IJulia", "JuliaFormatter"]
missing_pkgs = filter(p -> !haskey(Pkg.project().dependencies, p), pkgs)
if !isempty(missing_pkgs)
    Pkg.add(missing_pkgs)
end
using IJulia, JuliaFormatter
installkernel("Julia", "--project=@.", specname="julia")
'

# Instantiate and precompile the lectures Julia environment (including IJulia+Plots IJuliaExt)
JULIA_PKG_PRECOMPILE_TASKS="${JULIA_PKG_PRECOMPILE_TASKS:-2}" \
  julia --project=lectures --threads=auto --startup-file=no \
  -e 'using Pkg; Pkg.instantiate(); using IJulia, Plots; Pkg.precompile()'
