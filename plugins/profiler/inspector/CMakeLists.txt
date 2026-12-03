set(SRC_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/inspector.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/inspector_prom.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/inspector_plugin.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/inspector_hggcwrap.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/json.cc
)

set(INSPECTOR_VERSION_CC "${CMAKE_CURRENT_BINARY_DIR}/version.cc")
set(INSPECTOR_GEN_SCRIPT "${CMAKE_CURRENT_BINARY_DIR}/generate_version.cmake")
set(_gen_script_content "
execute_process(
    COMMAND \"${CMAKE_CURRENT_SOURCE_DIR}/utils/extract_git_version.sh\"
    WORKING_DIRECTORY \"${CMAKE_CURRENT_SOURCE_DIR}\"
    OUTPUT_VARIABLE GIT_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(_new_content \"#include \\\"version.h\\\"\\nconst char* get_git_version_info() { return \\\"\${GIT_VERSION}\\\"; }\\n\")
set(_need_write TRUE)
if(EXISTS \"${INSPECTOR_VERSION_CC}\")
    file(READ \"${INSPECTOR_VERSION_CC}\" _old_content)
    if(_old_content STREQUAL _new_content)
        set(_need_write FALSE)
    endif()
endif()
if(_need_write)
    file(WRITE \"${INSPECTOR_VERSION_CC}\" \"\${_new_content}\")
endif()
")
set(_gen_script_need_write TRUE)
if(EXISTS "${INSPECTOR_GEN_SCRIPT}")
    file(READ "${INSPECTOR_GEN_SCRIPT}" _gen_script_old)
    if(_gen_script_old STREQUAL _gen_script_content)
        set(_gen_script_need_write FALSE)
    endif()
endif()
if(_gen_script_need_write)
    file(WRITE "${INSPECTOR_GEN_SCRIPT}" "${_gen_script_content}")
endif()

add_custom_command(
    OUTPUT "${INSPECTOR_VERSION_CC}"
    COMMAND ${CMAKE_COMMAND} -P "${INSPECTOR_GEN_SCRIPT}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/utils/extract_git_version.sh"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating inspector version.cc"
    VERBATIM
)

# Create shared library
add_library(pccl-profiler-inspector SHARED ${SRC_FILES} "${INSPECTOR_VERSION_CC}")
add_dependencies(pccl-profiler-inspector pccl_header)

# Set include directories
target_include_directories(pccl-profiler-inspector PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/pccl"
    "${CMAKE_BINARY_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/include"
    "${CMAKE_SOURCE_DIR}/src/include/plugin"
    "${CMAKE_SOURCE_DIR}/src/include/plugin/profiler"
    "${CMAKE_SOURCE_DIR}/src"
    "${HGGCToolkit_INCLUDE_DIR}"
)

# Set output name to match Makefile
set_target_properties(pccl-profiler-inspector PROPERTIES
    OUTPUT_NAME "pccl-profiler-inspector"
    PREFIX "lib"
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

install(TARGETS pccl-profiler-inspector
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
)
