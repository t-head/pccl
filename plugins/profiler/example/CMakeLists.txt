# Find all C source files in current directory
set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/print_event.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/profiler_plugin_ce.cc
)

# Create shared library
add_library(pccl-profiler-example SHARED ${SRC_FILES})
add_dependencies(pccl-profiler-example pccl_header)

# Set include directories
target_include_directories(pccl-profiler-example PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/pccl"
    "${CMAKE_BINARY_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/include/plugin/profiler"
    "${CMAKE_SOURCE_DIR}/src/include"
    "${HGGCToolkit_INCLUDE_DIR}"
)

# Set output name to match Makefile
set_target_properties(pccl-profiler-example PROPERTIES
    OUTPUT_NAME "pccl-profiler-example"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

install(TARGETS pccl-profiler-example
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
