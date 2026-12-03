set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.c
)

set_source_files_properties(${SRC_FILES} PROPERTIES LANGUAGE CXX)

# Create shared library
add_library(pccl-net SHARED ${SRC_FILES})
add_dependencies(pccl-net pccl_header)

# Set include directories
target_include_directories(pccl-net PRIVATE
    ${CMAKE_BINARY_DIR}/include
    ${CMAKE_SOURCE_DIR}/src/include
    ${HGGCToolkit_INCLUDE_DIR}
)

# Set output name to match Makefile
set_target_properties(pccl-net PROPERTIES
    OUTPUT_NAME "pccl-net"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
)
