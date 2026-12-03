# Source files
set(LIBSRCFILES
    allocator.cc
    bootstrap.cc
    ce_coll.cc
    channel.cc
    check_items.cc
    collectives.cc
    debug.cc
    dev_runtime.cc
    enqueue.cc
    group.cc
    init.cc
    init_hgtx.cc
    mem_manager.cc
    mnnvl.cc
    net.cc
    p2p_dma.cc
    proxy.cc
    sym_kernels.cc
    transport.cc
    u2mm.cc
)

if(HGGC_HAS_OKI)
    list(APPEND LIBSRCFILES ce_coll_oki.cc)
endif()

# Configure pkg-config file
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/pccl.pc.in" _pc_content)
string(REPLACE "\${pccl:Prefix}" "${CMAKE_INSTALL_PREFIX}" _pc_content "${_pc_content}")
string(REPLACE "\${exec_prefix}/lib" "\${exec_prefix}/${CMAKE_INSTALL_LIBDIR}" _pc_content "${_pc_content}")
string(REPLACE "\${pccl:Major}" "${PCCL_MAJOR}" _pc_content "${_pc_content}")
string(REPLACE "\${pccl:Minor}" "${PCCL_MINOR}" _pc_content "${_pc_content}")
string(REPLACE "\${pccl:Patch}" "${PCCL_PATCH}" _pc_content "${_pc_content}")
file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/lib/pkgconfig/pccl.pc" CONTENT "${_pc_content}" @ONLY)

# Add files from subdirectories
add_subdirectory(collectives/device)
add_subdirectory(rma)
add_subdirectory(transport)
add_subdirectory(misc)
add_subdirectory(register)
add_subdirectory(graph)
add_subdirectory(plugin)
add_subdirectory(ras)
add_subdirectory(pccl_device)
add_subdirectory(scheduler)
add_subdirectory(param)
add_subdirectory(gin)

add_compile_options(-fmacro-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=)

# Add all source files
list(APPEND LIBSRCFILES
    ${RMA_SOURCES}
    ${TRANSPORT_SOURCES}
    ${MISC_SOURCES}
    ${REGISTER_SOURCES}
    ${GRAPH_SOURCES}
    ${PLUGIN_SOURCES}
    ${RAS_SOURCES}
    ${SYM_SOURCES}
    ${SCHEDULER_SOURCES}
    ${PARAM_SOURCES}
    ${GIN_SOURCES}
    ${DOCA_SOURCES}
)

###################### Create a shared PCCL library ############################
add_library(pccl SHARED)

target_sources(pccl PRIVATE ${LIBSRCFILES})
target_sources(pccl PRIVATE $<TARGET_OBJECTS:pccl_device>)

# Include directories
set(PCCL_PRIVATE_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/plugin
    ${HGGCToolkit_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/obj/include
)
if(DOCA_HOME)
    list(APPEND PCCL_PRIVATE_INCLUDES ${DOCA_HOME}/include)
endif()
target_include_directories(pccl
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${PCCL_PRIVATE_INCLUDES}
)

add_custom_command(
    OUTPUT ${CMAKE_BINARY_DIR}/include/pccl.h
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/include
    COMMAND ${CMAKE_COMMAND} -DPCCL_MAJOR=${PCCL_MAJOR} -DPCCL_MINOR=${PCCL_MINOR} -DPCCL_PATCH=${PCCL_PATCH} -DPCCL_SUFFIX=${PCCL_SUFFIX} -DPCCL_VERSION_CODE=${PCCL_VERSION_CODE} -DINPUT_FILE=${CMAKE_CURRENT_SOURCE_DIR}/pccl.h.in -DOUTPUT_FILE=${CMAKE_BINARY_DIR}/include/pccl.h -P ${CMAKE_CURRENT_SOURCE_DIR}/generate_header.cmake
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/pccl.h.in ${CMAKE_CURRENT_SOURCE_DIR}/generate_header.cmake
)

file(GLOB_RECURSE SRC_DEVICE_HEADERS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include/pccl_device/*.h)

# Copy all device header files to the destination
foreach(HEADER_FILE ${SRC_DEVICE_HEADERS})
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/${HEADER_FILE} ${CMAKE_BINARY_DIR}/${HEADER_FILE} COPYONLY)
    list(APPEND DEVICE_HEADERS ${CMAKE_BINARY_DIR}/${HEADER_FILE})
endforeach()

configure_file(${CMAKE_CURRENT_SOURCE_DIR}/include/pccl_device.h ${CMAKE_BINARY_DIR}/include/pccl_device.h COPYONLY)

set(PCCL_HEADER_DEPS ${CMAKE_BINARY_DIR}/include/pccl.h ${CMAKE_BINARY_DIR}/include/pccl_device.h ${DEVICE_HEADERS})
if(DEVICE_DOCA_HEADERS)
    list(APPEND PCCL_HEADER_DEPS ${DEVICE_DOCA_HEADERS})
endif()
add_custom_target(pccl_header DEPENDS ${PCCL_HEADER_DEPS})

add_dependencies(pccl pccl_header)
add_dependencies(pccl_device pccl_header)

# Set version and output name
# On Linux, use libpccl.so (PREFIX "lib" for Unix convention)
set_target_properties(pccl PROPERTIES
    VERSION ${PCCL_MAJOR}.${PCCL_MINOR}.${PCCL_PATCH}
    SOVERSION ${PCCL_MAJOR}
    OUTPUT_NAME "pccl"
    PREFIX "lib"
)

#
# Generate pccl_git_version.h
#
set(GIT_VERSION_FILE "${CMAKE_BINARY_DIR}/obj/include/pccl_git_version.h")
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/obj/include")
add_custom_target(generate_git_version ALL
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/src/misc/generate_git_version.py ${GIT_VERSION_FILE}
  COMMENT "Checking git version"
  BYPRODUCTS ${GIT_VERSION_FILE}
)
add_dependencies(pccl generate_git_version)

# Git version overrides (set via cmake -DPCCL_GIT_BRANCH=xxx -DPCCL_GIT_COMMIT_HASH=yyy)
set(PCCL_GIT_BRANCH "" CACHE STRING "Override git branch name")
set(PCCL_GIT_COMMIT_HASH "" CACHE STRING "Override git commit hash")
if(PCCL_GIT_BRANCH)
    target_compile_definitions(pccl PRIVATE PCCL_GIT_BRANCH="${PCCL_GIT_BRANCH}")
endif()
if(PCCL_GIT_COMMIT_HASH)
    target_compile_definitions(pccl PRIVATE PCCL_GIT_COMMIT_HASH="${PCCL_GIT_COMMIT_HASH}")
endif()

# Set HGGC specific flags (separable compilation + device link for cross-TU device symbols).
set_target_properties(pccl PROPERTIES
    HG_SEPARABLE_COMPILATION ON
    HG_ARCHITECTURES "${CMAKE_HG_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON
    LINKER_LANGUAGE HG
)

# Link libraries
target_link_libraries(pccl
    PRIVATE
    Threads::Threads
    ${CMAKE_DL_LIBS}
    HGGC::hggcrt
    HGGC::hggc
    ${EXTRA_LIBS}
)

if(USE_DLTO)
    target_link_options(pccl PRIVATE "-dlto")
endif()

# Set output directories for pccl shared library
set_target_properties(pccl PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

###################### Create a ras binary executable ############################
set(RAS_BINSRCFILES
    ras/client.cc
    ras/analyzer.cc
    ras/offline_dump.cc
)

add_executable(pcclras ${RAS_BINSRCFILES})

target_include_directories(pcclras
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${HGGCToolkit_INCLUDE_DIR}
)

add_dependencies(pcclras pccl_header)

target_link_libraries(pcclras
    PRIVATE
    pthread
    ${CMAKE_DL_LIBS}
)

# Set output directory for pcclras executable
set_target_properties(pcclras PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

###################### Create a param tool binary executable #####################
add_executable(pcclparam param/pcclparam.cc)

target_include_directories(pcclparam
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/plugin
    ${HGGCToolkit_INCLUDE_DIR}
)

add_dependencies(pcclparam pccl_header)

target_link_libraries(pcclparam
    PRIVATE
    pccl
    HGGC::hggcrt
)

set_target_properties(pcclparam PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

###################### Create a static PCCL library ############################
set(_pccl_static_dlink_flags "-Xcompiler" "-fPIC")
if(USE_DLTO)
    list(APPEND _pccl_static_dlink_flags "-dlto")
endif()
if(NOT PPU_OPTION STREQUAL "")
    string(REPLACE ";" " " _ppu_opt_str "${PPU_OPTION}")
    separate_arguments(_ppu_opt_tokens UNIX_COMMAND "${_ppu_opt_str}")
    list(APPEND _pccl_static_dlink_flags ${_ppu_opt_tokens})
endif()
if(KEEP)
    set(_pccl_static_keep_dir "${CMAKE_CURRENT_BINARY_DIR}/keep")
    file(MAKE_DIRECTORY "${_pccl_static_keep_dir}")
    list(APPEND _pccl_static_dlink_flags "-keep" "-keep-dir=${_pccl_static_keep_dir}/")
endif()
if(CMAKE_HG_HOST_COMPILER)
    list(APPEND _pccl_static_dlink_flags "-ccbin" "${CMAKE_HG_HOST_COMPILER}")
endif()
foreach(_arch IN LISTS CMAKE_HG_ARCHITECTURES)
    list(APPEND _pccl_static_dlink_flags "-arch=${_arch}")
endforeach()

set(_pccl_static_devlink "${CMAKE_CURRENT_BINARY_DIR}/pccl_static.devlink.o")
set(_pccl_static_devlink_libs)
if(OKI_DEVICE_LIBRARY)
    list(APPEND _pccl_static_devlink_libs "${OKI_DEVICE_LIBRARY}")
endif()
add_custom_command(
    OUTPUT "${_pccl_static_devlink}"
    COMMAND "${CMAKE_HG_COMPILER}" -dlink
        ${_pccl_static_dlink_flags}
        $<TARGET_OBJECTS:pccl_device>
        ${_pccl_static_devlink_libs}
        -o "${_pccl_static_devlink}"
    DEPENDS pccl_device $<TARGET_OBJECTS:pccl_device>
    COMMENT "Device-linking pccl_static.devlink.o"
    COMMAND_EXPAND_LISTS
)
add_custom_target(pccl_static_devlink DEPENDS "${_pccl_static_devlink}")

set_source_files_properties("${_pccl_static_devlink}" PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE
)

add_library(pccl_static STATIC ${LIBSRCFILES})
target_sources(pccl_static PRIVATE $<TARGET_OBJECTS:pccl_device> "${_pccl_static_devlink}")

# Include directories
target_include_directories(pccl_static
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/plugin
    transport/net_ib/gdaki/doca-gpunetio/include
    ${HGGCToolkit_INCLUDE_DIR}
    ${CMAKE_BINARY_DIR}/obj/include
)

# Add dependency on pccl_header
add_dependencies(pccl_static pccl_header pccl_static_devlink)
add_dependencies(pccl_static generate_git_version)

# Git version overrides for static lib
if(PCCL_GIT_BRANCH)
    target_compile_definitions(pccl_static PRIVATE PCCL_GIT_BRANCH="${PCCL_GIT_BRANCH}")
endif()
if(PCCL_GIT_COMMIT_HASH)
    target_compile_definitions(pccl_static PRIVATE PCCL_GIT_COMMIT_HASH="${PCCL_GIT_COMMIT_HASH}")
endif()

# Link libraries
target_link_libraries(pccl_static
    PUBLIC
    Threads::Threads
    ${CMAKE_DL_LIBS}
    HGGC::hggcrt
    HGGC::hggc
    ${EXTRA_LIBS}
)

# Set HGGC specific flags (match pccl shared library for consistency).
set_target_properties(pccl_static PROPERTIES
    OUTPUT_NAME "pccl_static"
    HG_SEPARABLE_COMPILATION ON
    HG_ARCHITECTURES "${CMAKE_HG_ARCHITECTURES}"
    POSITION_INDEPENDENT_CODE ON
)

# Set output directory for pccl_static library
set_target_properties(pccl_static PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

###################### Generate release.yaml ###################################
set(PCCL_VERSION_STR "${PCCL_MAJOR}.${PCCL_MINOR}.${PCCL_PATCH}")
if(NOT PACKAGE_VERSION STREQUAL "")
    string(REGEX REPLACE "-.*$" "" PACKAGE_VERSION_ABC "${PACKAGE_VERSION}")
    if(PACKAGE_VERSION_ABC STREQUAL PCCL_VERSION_STR)
        set(RELEASE_YAML_VERSION "${PACKAGE_VERSION}")
    else()
        message(WARNING "PACKAGE_VERSION a.b.c (${PACKAGE_VERSION_ABC}) does not match version.mk (${PCCL_VERSION_STR}), falling back to ${PCCL_VERSION_STR}")
        set(RELEASE_YAML_VERSION "${PCCL_VERSION_STR}")
    endif()
else()
    set(RELEASE_YAML_VERSION "${PCCL_VERSION_STR}")
endif()

if(HGGCRT_VERSION)
    set(RELEASE_YAML_HGGCRT_VERSION "${HGGCRT_VERSION}")
else()
    set(RELEASE_YAML_HGGCRT_VERSION "unknown")
endif()

add_custom_command(
    OUTPUT "${CMAKE_BINARY_DIR}/release.yaml"
    COMMAND ${CMAKE_COMMAND} -E echo "version: ${RELEASE_YAML_VERSION}" > "${CMAKE_BINARY_DIR}/release.yaml"
    COMMAND ${CMAKE_COMMAND} -E echo "name: pccl" >> "${CMAKE_BINARY_DIR}/release.yaml"
    COMMAND ${CMAKE_COMMAND} -E echo "hggcrt_version: ${RELEASE_YAML_HGGCRT_VERSION}" >> "${CMAKE_BINARY_DIR}/release.yaml"
    COMMENT "Generating ${CMAKE_BINARY_DIR}/release.yaml"
)
add_custom_target(release_yaml ALL DEPENDS "${CMAKE_BINARY_DIR}/release.yaml")

###################### Install targets / headers / pkg-config ############################
install(TARGETS pccl pccl_static
  EXPORT PCCLTargets
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)

# Install tools, but do not export them as linkable imported targets.
install(TARGETS pcclras pcclparam
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

# Install generated + copied public headers from the build tree.
install(DIRECTORY "${CMAKE_BINARY_DIR}/include/"
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)

# Install pkg-config metadata generated during configure.
install(FILES "${CMAKE_BINARY_DIR}/lib/pkgconfig/pccl.pc"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

install(FILES "${CMAKE_BINARY_DIR}/release.yaml"
  DESTINATION "."
)
