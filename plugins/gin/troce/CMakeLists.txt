set(TROCE_SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/gin_troce.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/gin_host_troce.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/trocedvwrap.cc
)

# Create shared library
add_library(pccl-gin-troce SHARED ${TROCE_SRC_FILES})
add_dependencies(pccl-gin-troce pccl_header pccl)

# Set include directories
target_include_directories(pccl-gin-troce PRIVATE
    "${CMAKE_SOURCE_DIR}/src/include"
    "${CMAKE_SOURCE_DIR}/src/include/plugin"
    "${CMAKE_SOURCE_DIR}/src"
    "${CMAKE_BINARY_DIR}/include"
)

target_link_options(pccl-gin-troce PRIVATE
    "-Wl,-z,defs"
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
)

# Link libraries
target_link_libraries(pccl-gin-troce PRIVATE
    pccl
    HGGC::hggcrt
    HGGC::hggc
    Threads::Threads
    ${CMAKE_DL_LIBS}
)

# Set output name to match Makefile
set_target_properties(pccl-gin-troce PROPERTIES
    OUTPUT_NAME "pccl-gin-troce"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "\$ORIGIN"
)

install(TARGETS pccl-gin-troce
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
