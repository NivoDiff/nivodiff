#!/usr/bin/env bash
# Build SLF SNOWPACK 3.7.0 with NivoDiff's zero-regression anti-crash & memory-safety backport
# (patches/snowpack-3.7.0-safety.patch) against official MeteoIO 2.11.0.
#
# Installs into `tools/snowpack/usr/{bin,lib,include}` (same layout as the WSL .deb packages)
# so `snowpack_runner.py`, `daily-update.yml`, and local runs use it transparently.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH_FILE="${REPO_ROOT}/patches/snowpack-3.7.0-safety.patch"
TARGET_DIR="${1:-${REPO_ROOT}/tools/snowpack}"
WORK_DIR="${TMPDIR:-/tmp}/nivodiff-snowpack-370-build"

if [ ! -f "${PATCH_FILE}" ]; then
  echo "ERROR: Missing patch file ${PATCH_FILE}" >&2
  exit 1
fi

mkdir -p "${TARGET_DIR}" "${WORK_DIR}"

# 1. Ensure official MeteoIO 2.11.0 headers + shared library are installed under TARGET_DIR/usr
if [ ! -f "${TARGET_DIR}/usr/lib/libmeteoio.so" ] || [ ! -d "${TARGET_DIR}/usr/include/meteoio" ]; then
  echo "[snowpack-3.7.0] Downloading official WSL MeteoIO 2.11.0 package..."
  curl -fsSL "https://gitlabext.wsl.ch/api/v4/projects/30/packages/generic/meteoio/2.11.0/MeteoIO-2.11.0-x86_64.deb" \
    -o "${WORK_DIR}/meteoio.deb"
  dpkg-deb -x "${WORK_DIR}/meteoio.deb" "${TARGET_DIR}"
fi

# MeteoIO-2.11.0-x86_64.deb omits the extensionless Eigen wrapper files (Dense, Sparse, Core, ...)
if [ ! -f "${TARGET_DIR}/usr/include/meteoio/thirdParty/Eigen/Dense" ]; then
  echo "[snowpack-3.7.0] Restoring Eigen wrapper headers from MeteoIO-2.11.0..."
  MIO_EIGEN="${WORK_DIR}/meteoio-eigen"
  rm -rf "${MIO_EIGEN}"
  git clone --depth 1 --filter=blob:none --sparse --branch MeteoIO-2.11.0 \
    https://gitlabext.wsl.ch/snow-models/meteoio.git "${MIO_EIGEN}"
  git -C "${MIO_EIGEN}" sparse-checkout set meteoio/thirdParty/Eigen
  mkdir -p "${TARGET_DIR}/usr/include/meteoio/thirdParty/Eigen"
  cp -a "${MIO_EIGEN}/meteoio/thirdParty/Eigen/." "${TARGET_DIR}/usr/include/meteoio/thirdParty/Eigen/"
fi

# 2. Clone Snowpack-3.7.0 tag (shallow) and apply surgical stability & safety patch
SRC_DIR="${WORK_DIR}/snowpack-src"
BUILD_DIR="${WORK_DIR}/snowpack-build"
rm -rf "${SRC_DIR}" "${BUILD_DIR}"

echo "[snowpack-3.7.0] Cloning official SLF Snowpack-3.7.0 tag..."
git clone --depth 1 --branch Snowpack-3.7.0 https://gitlabext.wsl.ch/snow-models/snowpack.git "${SRC_DIR}"

echo "[snowpack-3.7.0] Applying ${PATCH_FILE}..."
git -C "${SRC_DIR}" apply --check "${PATCH_FILE}"
git -C "${SRC_DIR}" apply "${PATCH_FILE}"

# 3. Compile Release binary & libsnowpack.so against MeteoIO 2.11.0
mkdir -p "${BUILD_DIR}" "${SRC_DIR}/bin" "${SRC_DIR}/lib"
cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMETEOIO_INCLUDE_DIR="${TARGET_DIR}/usr/include" \
  -DMETEOIO_LIBRARY="${TARGET_DIR}/usr/lib/libmeteoio.so" \
  -DBUILD_TESTING=OFF
cmake --build "${BUILD_DIR}" -j"$(nproc)" --target snowpack.app

# 4. Install into TARGET_DIR/usr/{bin,lib}
mkdir -p "${TARGET_DIR}/usr/bin" "${TARGET_DIR}/usr/lib"
cp -a "${SRC_DIR}/bin/snowpack" "${TARGET_DIR}/usr/bin/snowpack"
cp -a "${SRC_DIR}/lib"/libsnowpack.so* "${TARGET_DIR}/usr/lib/"
sha256sum "${PATCH_FILE}" > "${TARGET_DIR}/usr/.nivodiff_patch.sha256"

# 5. Cleanup & smoke-check
rm -rf "${WORK_DIR}"
LD_LIBRARY_PATH="${TARGET_DIR}/usr/lib" "${TARGET_DIR}/usr/bin/snowpack" --version || true
test -x "${TARGET_DIR}/usr/bin/snowpack"
echo "[snowpack-3.7.0] Installed patched SNOWPACK 3.7.0 into ${TARGET_DIR}/usr"
