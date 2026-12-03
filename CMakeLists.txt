cmake_minimum_required(VERSION 3.25)

# Version information
# Read makefiles/version.mk file
file(READ ${CMAKE_SOURCE_DIR}/makefiles/version.mk VERSION_CONTENT)
string(REGEX REPLACE ".*PCCL_MAJOR[ ]*:=[ ]*([0-9]+).*" "\\1" PCCL_MAJOR "${VERSION_CONTENT}")
string(REGEX REPLACE ".*PCCL_MINOR[ ]*:=[ ]*([0-9]+).*" "\\1" PCCL_MINOR "${VERSION_CONTENT}")
string(REGEX REPLACE ".*PCCL_PATCH[ ]*:=[ ]*([0-9]+).*" "\\1" PCCL_PATCH "${VERSION_CONTENT}")
string(REGEX REPLACE ".*PCCL_SUFFIX[ ]*:=[ ]*([a-zA-Z0-9]*).*" "\\1" PCCL_SUFFIX "${VERSION_CONTENT}")
string(REGEX REPLACE ".*PKG_REVISION[ ]*:=[ ]*([0-9]+).*" "\\1" PKG_REVISION "${VERSION_CONTENT}")
math(EXPR PCCL_VERSION_CODE "(${PCCL_MAJOR} * 1000) + (${PCCL_MINOR} * 100) + ${PCCL_PATCH}")

# Make version information available to C++ source files
add_compile_definitions(
    PCCL_USE_CMAKE
    PCCL_MAJOR=${PCCL_MAJOR}
    PCCL_MINOR=${PCCL_MINOR}
    PCCL_PATCH=${PCCL_PATCH}
    PCCL_VERSION_CODE=${PCCL_VERSION_CODE}
)

set(ENV{PCCL_USE_CMAKE} "1")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/../cmake-hgcc/cmake/Modules")

set(CMAKE_HG_ENABLE_CU_EXTENSION ON CACHE BOOL "" FORCE)

# Detect HGGC runtime API version from hgcc --version (fallback to VERSION.txt)
unset(HGGCRT_VERSION CACHE)
set(HGGCRT_VERSION "")
if(DEFINED CMAKE_HG_COMPILER AND EXISTS "${CMAKE_HG_COMPILER}")
    set(_hgcc_probe "${CMAKE_HG_COMPILER}")
elseif(DEFINED ENV{HGCC} AND EXISTS "$ENV{HGCC}")
    set(_hgcc_probe "$ENV{HGCC}")
elseif(DEFINED ENV{PPU_SDK} AND EXISTS "$ENV{PPU_SDK}/bin/hgcc")
    set(_hgcc_probe "$ENV{PPU_SDK}/bin/hgcc")
else()
    find_program(_hgcc_probe NAMES hgcc)
endif()
if(_hgcc_probe)
    execute_process(
        COMMAND "${_hgcc_probe}" --version
        OUTPUT_VARIABLE _hgcc_ver_probe
        ERROR_VARIABLE _hgcc_ver_probe
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(_hgcc_ver_probe MATCHES "Runtime API version (v[0-9]+)")
        set(HGGCRT_VERSION "${CMAKE_MATCH_1}")
    else()
        get_filename_component(_hgcc_bin_dir "${_hgcc_probe}" DIRECTORY)
        if(EXISTS "${_hgcc_bin_dir}/../VERSION.txt")
            file(READ "${_hgcc_bin_dir}/../VERSION.txt" _sdk_ver_txt)
            if(_sdk_ver_txt MATCHES "hggcrt_version:(v[0-9]+)")
                set(HGGCRT_VERSION "${CMAKE_MATCH_1}")
            endif()
        endif()
    endif()
endif()
unset(_hgcc_probe)
unset(_hgcc_probe CACHE)

# HGGCRT v3 requires C++17
if(HGGCRT_VERSION STREQUAL "v3")
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_HG_STANDARD 17)
else()
    set(CMAKE_CXX_STANDARD 14)
    set(CMAKE_HG_STANDARD 14)
endif()

set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HG_STANDARD_REQUIRED ON)

# HGGC architecture flags
if(NOT DEFINED CMAKE_HG_ARCHITECTURES OR CMAKE_HG_ARCHITECTURES STREQUAL "")
    set(CMAKE_HG_ARCHITECTURES "ppu_10;ppu_15")
endif()
message(STATUS "Using HG_ARCHITECTURES: ${CMAKE_HG_ARCHITECTURES}")

project(PCCL VERSION ${PCCL_MAJOR}.${PCCL_MINOR}.${PCCL_PATCH}
        LANGUAGES CXX C HG)

include(GNUInstallDirs)

# Make CMAKE_BUILD_TYPE to release by default if not set
if(DEBUG)
    set(CMAKE_BUILD_TYPE "Debug")
elseif(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release")
elseif(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(DEBUG ON)
endif()

# Package building options
option(BUILD_DEBIAN_PACKAGE "Build Debian package" OFF)
option(BUILD_REDHAT_PACKAGE "Build Redhat package" OFF)
option(BUILD_TXZ_PACKAGE "Build TXZ package" OFF)
option(BUILD_SRCTXZ_PACKAGE "Build source tarball package" OFF)
option(BUILD_PACKAGES "Build all packages" OFF)
option(VERBOSE "Enable verbose output" OFF)
option(KEEP "Keep intermediate files" OFF)
option(DEBUG "Enable debug build" OFF)
option(ASAN "Enable Address Sanitizer" OFF)
option(UBSAN "Enable Undefined Behavior Sanitizer" OFF)
option(TSAN "Enable Thread Sanitizer" OFF)
option(TRACE "Enable tracing" OFF)
option(PROFAPI "Enable profiling API" OFF)
option(HGTX "Enable HGTX" ON)
option(NO_EXT_KERNEL "Skip building ext-kernel, ext-tuner, and ext-profiler plugins" OFF)
option(KERNEL_LOOPBACK "Build pccl with kernel_loopback enabled for single PPU" OFF)
option(NO_EXTRA_WARP "Build pccl Simple proto kernel without extra warp for sync" OFF)
option(NO_TSM "Not using TSM to implement kernels" OFF)
option(DOCA_DEBUG "Enable DOCA GPUNetIO debug mode" OFF)
option(USE_DLTO "Use dlto to do device code compiling" OFF)
option(USE_SIMT "Use SIMT warp execution mode" OFF)
option(CODE_COVERAGE "Build pccl for code coverage test" OFF)
option(LOAD_BYPASS "Enable load operation bypass" OFF)
option(STORE_BYPASS "Enable store operation bypass" OFF)
option(NET_BYPASS "Enable network bypass" OFF)

set(MAX_VREGS "96" CACHE STRING "Max vreg counts used on a warp level (0 disables limit)")
set(PPU_OPTION "" CACHE STRING "Extra hgcc options for compiler optimize & bug fix (semicolon or space separated)")
set(HGCC_THREADS "1" CACHE STRING "Number of threads for hgcc parallel compilation")
set(PACKAGE_VERSION "" CACHE STRING "Package version in the form a.b.c-xxxxxx for release.yaml")
set(TEST_DT "" CACHE STRING "Build kernels of specified data types (empty = all)")
set(TEST_OP "" CACHE STRING "Build specified collective kernels (empty = all)")

# Detect OS
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(PCCL_OS_LINUX ON)
    add_compile_definitions(PCCL_OS_LINUX)
else()
    message(FATAL_ERROR "Unsupported OS: ${CMAKE_SYSTEM_NAME}")
endif()

# Detect compiler
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(PCCL_COMPILER_GCC ON)
    add_compile_definitions(PCCL_COMPILER_GCC)
else()
    message(FATAL_ERROR "Unsupported compiler: ${CMAKE_CXX_COMPILER_ID}")
endif()

find_package(HGGCToolkit REQUIRED)
include(HGGCUtilities)
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# HGGC version detection
string(REGEX MATCH "([0-9]+\\.[0-9]+\\.[0-9]+)" HGGC_VERSION "${HGGCToolkit_VERSION}")

# Extract major, minor and patch version numbers
string(REGEX MATCH "([0-9]+)" HGGC_MAJOR "${HGGC_VERSION}")
string(REGEX REPLACE "^[0-9]+\\.([0-9]+)\\.[0-9]+$" "\\1" HGGC_MINOR "${HGGC_VERSION}")
string(REGEX REPLACE ".*\\.([0-9]+)$" "\\1" HGGC_PATCH "${HGGC_VERSION}")

math(EXPR PCCL_HGGC_VERSION "(${HGGC_MAJOR} * 10000) + (${HGGC_MINOR} * 100) + ${HGGC_PATCH}")

# Add HGGC version definitions after find_package
add_compile_definitions(
    HGGC_MAJOR=${HGGC_MAJOR}
    HGGC_MINOR=${HGGC_MINOR}
    PCCL_HGGC_VERSION=${PCCL_HGGC_VERSION}
)

# Check if HGGC has OKI support (>= 2.2.0)
if(PCCL_HGGC_VERSION GREATER_EQUAL 20200)
    set(HGGC_HAS_OKI ON)
    message(STATUS "HGGC has OKI support")
else()
    set(HGGC_HAS_OKI OFF)
endif()

# GCC/Clang-specific flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -Wall -Wno-unused-function -Wno-sign-compare -Wno-deprecated-declarations -Wvla -g")
set(CMAKE_HG_FLAGS "${CMAKE_HG_FLAGS} --expt-extended-lambda -Xhgfatbin -compress-all -fPIC -maxrregcount=${MAX_VREGS}")
if(NOT PPU_OPTION STREQUAL "")
    string(REPLACE ";" " " _ppu_option_str "${PPU_OPTION}")
    set(CMAKE_HG_FLAGS "${CMAKE_HG_FLAGS} ${_ppu_option_str}")
endif()
set(CMAKE_HG_FLAGS "${CMAKE_HG_FLAGS} --threads ${HGCC_THREADS}")

if(VERBOSE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -fpermissive")
    set(CMAKE_HG_FLAGS "${CMAKE_HG_FLAGS} -Xcompiler -Wall,-Wextra,-Wno-unused-parameter")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Werror")
endif()

set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -ggdb3" CACHE STRING "" FORCE)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -g" CACHE STRING "" FORCE)
set(CMAKE_HG_FLAGS_DEBUG "-dopt 0 -G -g" CACHE STRING "" FORCE)
set(CMAKE_HG_FLAGS_RELEASE "-dopt 3" CACHE STRING "" FORCE)

# Code coverage
if(CODE_COVERAGE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --coverage")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} --coverage")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")
endif()

if(PCCL_COMPILER_GCC)
    if(ASAN)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address -static-libasan")
    endif()

    if(UBSAN)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=undefined")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=undefined -static-libubsan")
    endif()

    if(TSAN)
        if(ASAN)
            message(FATAL_ERROR "TSAN and ASAN cannot be enabled simultaneously")
        endif()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=thread")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=thread -static-libtsan")
    endif()
endif()

# Additional options
if(TRACE)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:ENABLE_TRACE>)
endif()

if(PROFAPI)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:PROFAPI>)
endif()

if(NOT HGTX)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:HGTX_DISABLE>)
elseif(EXISTS "/etc/os-release")
    file(READ "/etc/os-release" _os_release_content)
    string(TOLOWER "${_os_release_content}" _os_release_lower)
    if(_os_release_lower MATCHES "alios")
        add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:HGTX3_USE_CHECKED_OVERLOADS_FOR_GET=0>)
    endif()
endif()

if(KERNEL_LOOPBACK)
    add_compile_definitions(KERNEL_LOOPBACK)
endif()

if(NO_EXTRA_WARP)
    add_compile_definitions(NO_EXTRA_WARP)
endif()

if(NO_TSM)
    add_compile_definitions(NO_TSM)
endif()

if(LOAD_BYPASS)
    add_compile_definitions(LOAD_BYPASS)
endif()

if(STORE_BYPASS)
    add_compile_definitions(STORE_BYPASS)
endif()

if(NET_BYPASS)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CXX>:NET_BYPASS>)
endif()

if(KEEP)
    set(CMAKE_HG_FLAGS "${CMAKE_HG_FLAGS} -keep -lineinfo")
endif()

if(DOCA_DEBUG)
    add_compile_definitions($<$<COMPILE_LANGUAGE:HG>:PCCL_DEVICE_GIN_GDAKI_ENABLE_DEBUG>)
endif()

# Library dependencies
set(EXTRA_LIBS)
find_library(RT_LIBRARY NAMES rt)
if(RT_LIBRARY)
    list(APPEND EXTRA_LIBS rt)
endif()
if(HGGC_HAS_OKI)
    if(USE_SIMT)
        set(_oki_device_lib_name "liblt_oki_device_simt.a")
    else()
        set(_oki_device_lib_name "liblt_oki_device_simd.a")
    endif()
    find_library(OKI_LIBRARY NAMES lt_oki HINTS "${HGGCToolkit_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    find_library(OKI_DEVICE_LIBRARY NAMES "${_oki_device_lib_name}" HINTS "${HGGCToolkit_LIBRARY_DIR}" NO_DEFAULT_PATH REQUIRED)
    list(APPEND EXTRA_LIBS "${OKI_LIBRARY}" "${OKI_DEVICE_LIBRARY}")
endif()

if(NOT NO_EXT_KERNEL)
    add_subdirectory(plugins/kernel)
    add_subdirectory(plugins/tuner/example)
    add_subdirectory(plugins/profiler)
endif()

add_subdirectory(plugins/gin)
add_subdirectory(plugins/net)

add_subdirectory(src)

# Add package building subdirectories
if(BUILD_DEBIAN_PACKAGE OR BUILD_PACKAGES)
  add_subdirectory(pkg/debian)
endif()

if(BUILD_REDHAT_PACKAGE OR BUILD_PACKAGES)
  add_subdirectory(pkg/redhat)
endif()

if(BUILD_TXZ_PACKAGE OR BUILD_PACKAGES)
  add_subdirectory(pkg/txz)
endif()

if(BUILD_SRCTXZ_PACKAGE OR BUILD_PACKAGES)
  add_subdirectory(pkg/srctxz)
endif()

###################### CMake package config for find_package(PCCL) ######################
include(CMakePackageConfigHelpers)

set(PCCL_CMAKE_CONFIG_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/PCCL")

# Export installed targets (PCCL::pccl, PCCL::pccl_static)
install(EXPORT PCCLTargets
    FILE PCCLTargets.cmake
    NAMESPACE PCCL::
    DESTINATION "${PCCL_CMAKE_CONFIG_DIR}"
)

# Generate & install PCCLConfig.cmake / PCCLConfigVersion.cmake
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/PCCLConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/PCCLConfig.cmake"
    INSTALL_DESTINATION "${PCCL_CMAKE_CONFIG_DIR}"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/PCCLConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/PCCLConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PCCLConfigVersion.cmake"
    DESTINATION "${PCCL_CMAKE_CONFIG_DIR}"
)

# Also export targets for build-tree usage
export(EXPORT PCCLTargets
    FILE "${CMAKE_CURRENT_BINARY_DIR}/PCCLTargets.cmake"
    NAMESPACE PCCL::
)
