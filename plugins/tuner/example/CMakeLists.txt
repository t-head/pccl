# Find all C source files in current directory
set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin.c
)
set_source_files_properties(${SRC_FILES} PROPERTIES LANGUAGE CXX)

# Create shared library
add_library(pccl-tuner SHARED ${SRC_FILES})
add_dependencies(pccl-tuner pccl_header)

# Set include directories
target_include_directories(pccl-tuner PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/pccl"
    "${CMAKE_BINARY_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/include"
    "${HGGCToolkit_INCLUDE_DIR}"
)

target_compile_options(pccl-tuner PRIVATE -Wno-error)

# Set output name to match Makefile
set_target_properties(pccl-tuner PROPERTIES
    OUTPUT_NAME "pccl-tuner"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

install(TARGETS pccl-tuner
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
