#!/bin/bash
set -e

# Build script for pccl GitHub CI (ubuntu24_hggcrt13).
# The pccl compile command is delegated to pccl/.github/workflows/scripts/pccl_build.sh.
# pccl-tests is also built so that the run_*.sh test scripts can exercise the freshly
# built pccl libraries; its compile commands are inlined below (bash build.sh --use_mpi)
# because the cross-repo pccl-tests checkout (baseline branch) does not carry .github
# CI wrapper scripts.

# The worker has already configured and refreshed its Ubuntu mirror.
# cmake is required by tests/graph_search_test/setup_3rd.sh, which builds
# googletest from source when the native test targets are enabled.
apt-get install -y libboost-program-options-dev cmake

# Validate required environment variables.
if [ -z "${source_home}" ]; then
    echo "Error: source_home environment variable is not set"
    exit 1
fi
if [ -z "${build_output}" ]; then
    echo "Error: build_output environment variable is not set"
    exit 1
fi

echo $PWD
echo "pwd has:"
ls
echo "copy test runner scripts to build output"
SCRIPT_DIR="${source_home}/pccl/.github/workflows/scripts"
PCCL_TESTS_DIR="${source_home}/pccl-tests"
mkdir -p ${build_output}
cp ${SCRIPT_DIR}/pr-ut-runner.py ${build_output}
cp ${SCRIPT_DIR}/casecmd.list ${build_output}
cp ${SCRIPT_DIR}/setup_test_env.sh ${build_output}
cp ${SCRIPT_DIR}/run_*.sh ${build_output}
cp ${PCCL_TESTS_DIR}/run_test.py ${build_output}
cp ${PCCL_TESTS_DIR}/run_test_config.py ${build_output}

echo "######################### $(date +%Y%m%d%H%M%S) Setup PPU SDK ##########################"
source /usr/local/PPU_SDK/envsetup.sh
which hgcc || true

echo "######################### $(date +%Y%m%d%H%M%S) Build pccl ##########################"
bash ${source_home}/pccl/.github/workflows/scripts/pccl_build.sh

echo "######################### $(date +%Y%m%d%H%M%S) Collect pccl artifacts ##########################"
mkdir -p ${build_output}/lib
find ${source_home}/pccl/build/lib -name "lib*.so*" ! -name "*.dbginfo" | xargs -i cp -arv {} ${build_output}/lib/
mkdir -p ${build_output}/include
cp -arv ${source_home}/pccl/build/include/* ${build_output}/include/
export PCCL_HOME=${source_home}/pccl/build

echo "######################### $(date +%Y%m%d%H%M%S) Build pccl-tests ##########################"
cd ${source_home}/pccl-tests
bash build.sh --use_mpi

echo "######################### $(date +%Y%m%d%H%M%S) Build PCCL native unit tests ##########################"
# pccl_build.sh builds the unit tests through --enable_tests, but multi-process
# Cases need the MPI-capable variants. make does not rebuild on a flag change,
# so the shared outputs are removed before the MPI build.
NATIVE_UNIT_BUILD=${source_home}/pccl/tests/unit_test/build
GRAPH_SEARCH_BUILD=${source_home}/pccl/tests/graph_search_test/build
rm -f ${NATIVE_UNIT_BUILD}/collPcclUnitTest \
  ${NATIVE_UNIT_BUILD}/hggcGraphUnitTest \
  ${NATIVE_UNIT_BUILD}/pcclCommAbortTest
make -C ${source_home}/pccl/tests/unit_test/src \
  PCCL_HOME=${source_home}/pccl/build \
  MPI=1 \
  BUILDDIR=${NATIVE_UNIT_BUILD} \
  ${NATIVE_UNIT_BUILD}/collPcclUnitTest \
  ${NATIVE_UNIT_BUILD}/hggcGraphUnitTest \
  ${NATIVE_UNIT_BUILD}/pcclCommAbortTest \
  ${NATIVE_UNIT_BUILD}/pcclSymkGroupTest \
  ${NATIVE_UNIT_BUILD}/pcclCommShrinkTest \
  ${NATIVE_UNIT_BUILD}/pcclCommGrowTest \
  ${NATIVE_UNIT_BUILD}/pcclCommRevokeTest
make -C "${source_home}/pccl/tests/unit_test/src" PCCL_HOME="$PCCL_HOME" ce_oki_mixed

echo "######################### $(date +%Y%m%d%H%M%S) Stage test binaries ##########################"
mkdir -p ${source_home}/pccl-tests/build
cp ${NATIVE_UNIT_BUILD}/collPcclUnitTest \
  ${NATIVE_UNIT_BUILD}/hggcGraphUnitTest \
  ${NATIVE_UNIT_BUILD}/pcclCommAbortTest \
  ${NATIVE_UNIT_BUILD}/pcclSymkGroupTest \
  ${NATIVE_UNIT_BUILD}/pcclCommShrinkTest \
  ${NATIVE_UNIT_BUILD}/pcclCommGrowTest \
  ${NATIVE_UNIT_BUILD}/pcclCommRevokeTest \
  ${GRAPH_SEARCH_BUILD}/graphSearchTest \
  ${source_home}/pccl-tests/build/

echo "######################### $(date +%Y%m%d%H%M%S) Collect final output ##########################"
mv ${source_home}/pccl ${build_output}
mv ${source_home}/pccl-tests ${build_output}

echo "######################### $(date +%Y%m%d%H%M%S) Build finished ##########################"
