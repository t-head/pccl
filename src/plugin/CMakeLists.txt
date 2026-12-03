# Add plugin subdirectories
add_subdirectory(profiler)
add_subdirectory(gin)

# Plugin sources
set(PLUGIN_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/gin.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/plugin_open.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/profiler.cc
    ${PLUGIN_PROFILER_SOURCES}
    ${PLUGIN_GIN_SOURCES}
)

# Add plugin sources to parent scope
set(PLUGIN_SOURCES ${PLUGIN_SOURCES} PARENT_SCOPE)
