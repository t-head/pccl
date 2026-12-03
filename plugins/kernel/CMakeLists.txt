set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/plugin.c
    ${CMAKE_CURRENT_SOURCE_DIR}/src/customAllReduceKernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/customAllGatherKernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/customReduceScatterKernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/customKernels.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/customDeviceUtils.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ext_kernel_dispatch.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ext_topo.c
)

set_source_files_properties(${SRC_FILES} PROPERTIES LANGUAGE HG)

# Create shared library
add_library(pccl-ext-kernel SHARED ${SRC_FILES})
add_dependencies(pccl-ext-kernel pccl_header)

# Set include directories
target_include_directories(pccl-ext-kernel PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${HGGCToolkit_INCLUDE_DIR}"
)

set(_ext_kernel_hg_opts
    "SHELL:-dopt 3"
    "-O3"
    "-g"
    "--no-simt"
    "SHELL:-Xcompiler -Werror,-Wno-address-of-temporary,-fPIC"
)
if(NOT HGTX)
    list(APPEND _ext_kernel_hg_opts "SHELL:-Xcompiler -DHGTX_DISABLE")
endif()

target_compile_options(pccl-ext-kernel PRIVATE ${_ext_kernel_hg_opts})

# Link libraries
target_link_libraries(pccl-ext-kernel PRIVATE
    HGGC::hggcrt
    HGGC::hggc
)

# Set output name to match Makefile
set_target_properties(pccl-ext-kernel PROPERTIES
    OUTPUT_NAME "pccl-ext-kernel"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LINKER_LANGUAGE CXX
)

install(TARGETS pccl-ext-kernel
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
