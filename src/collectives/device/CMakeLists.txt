set(DEVICE_GENSRC_DIR "${CMAKE_CURRENT_BINARY_DIR}/gensrc")
set(SYMMETRIC_GENSRC_DIR "${DEVICE_GENSRC_DIR}/symmetric")
file(MAKE_DIRECTORY "${DEVICE_GENSRC_DIR}")
file(MAKE_DIRECTORY "${SYMMETRIC_GENSRC_DIR}")

set(_coll_ops_full   sendrecv all_reduce all_gather broadcast reduce reduce_scatter)
set(_reduct_ops_full sum prod max min premulsum sumpostdiv)
set(_data_types_full i8 u8 i32 u32 i64 u64 f16 f32 f64 bf16 f8e4m3 f8e5m2)

if(TEST_OP STREQUAL "" OR TEST_OP STREQUAL "none")
    set(_active_coll_ops ${_coll_ops_full})
else()
    string(REGEX REPLACE "[, \t]+" ";" _active_coll_ops "${TEST_OP}")
endif()

if(TEST_DT STREQUAL "" OR TEST_DT STREQUAL "none")
    set(_active_data_types ${_data_types_full})
else()
    string(REGEX REPLACE "[, \t]+" ";" _active_data_types "${TEST_DT}")
endif()

set(COLLECTIVE_GEN_FILES "")
foreach(_base IN LISTS _coll_ops_full)
    set(_opn 0)
    foreach(_op IN LISTS _reduct_ops_full)
        if(_base STREQUAL "sendrecv" OR _base STREQUAL "all_gather" OR _base STREQUAL "broadcast")
            if(NOT _op STREQUAL "sum")
                continue()
            endif()
        endif()

        set(_dtn 0)
        foreach(_dt IN LISTS _data_types_full)
            if(_base IN_LIST _active_coll_ops AND _dt IN_LIST _active_data_types)
                set(_fake 0)
            else()
                set(_fake 1)
            endif()

            set(_gen_file "${DEVICE_GENSRC_DIR}/${_base}_${_op}_${_dt}.cu")
            set(_gen_content
                "#define NCCL_OP ${_opn}\n#define NCCL_TYPE ${_dtn}\n#define FAKE_KERNEL ${_fake}\n#include \"${_base}.cu\"\n"
            )

            set(_need_write TRUE)
            if(EXISTS "${_gen_file}")
                file(READ "${_gen_file}" _existing_content)
                if(_existing_content STREQUAL _gen_content)
                    set(_need_write FALSE)
                endif()
            endif()
            if(_need_write)
                file(WRITE "${_gen_file}" "${_gen_content}")
            endif()

            if(KEEP)
                set(_keep_subdir "${CMAKE_CURRENT_BINARY_DIR}/keep/${_base}_${_op}_${_dt}")
                file(MAKE_DIRECTORY "${_keep_subdir}")
                set_source_files_properties("${_gen_file}" PROPERTIES
                    COMPILE_OPTIONS "-keep-dir=${_keep_subdir}"
                )
            endif()

            list(APPEND COLLECTIVE_GEN_FILES "${_gen_file}")
            math(EXPR _dtn "${_dtn} + 1")
        endforeach()
        math(EXPR _opn "${_opn} + 1")
    endforeach()
endforeach()

# Run the scripts once during configuration to get the file lists
set(_sym_stage_dir "${DEVICE_GENSRC_DIR}/symmetric_stage")
file(MAKE_DIRECTORY "${_sym_stage_dir}")
execute_process(
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py" "${_sym_stage_dir}"
    RESULT_VARIABLE _sym_gen_res
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
)
if(NOT _sym_gen_res EQUAL 0)
    message(FATAL_ERROR "Failed to generate symmetric device sources (exit code ${_sym_gen_res})")
endif()

file(STRINGS "${_sym_stage_dir}/rules.mk" _sym_rules_line REGEX "^LIB_OBJS_SYM_GEN[ ]*=")
string(REGEX REPLACE ".*\\.o,([^)]+)\\).*" "\\1" _sym_names_str "${_sym_rules_line}")
separate_arguments(_sym_names UNIX_COMMAND "${_sym_names_str}")

set(_sym_stage_files ${_sym_names})
list(TRANSFORM _sym_stage_files PREPEND "${_sym_stage_dir}/")
execute_process(
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_sym_stage_files} "${SYMMETRIC_GENSRC_DIR}/"
)

set(SYMMETRIC_GEN_FILES ${_sym_names})
list(TRANSFORM SYMMETRIC_GEN_FILES PREPEND "${SYMMETRIC_GENSRC_DIR}/")

# Create custom commands to generate source files with proper dependencies
add_custom_command(
    OUTPUT ${SYMMETRIC_GEN_FILES}
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py" "${_sym_stage_dir}"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_sym_stage_files} "${SYMMETRIC_GENSRC_DIR}/"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/symmetric/generate.py"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    COMMENT "Generating symmetric device source files"
)

set_source_files_properties("${SYMMETRIC_GENSRC_DIR}/symmetric_kernels.cc" PROPERTIES
    LANGUAGE HG
)

add_library(pccl_device OBJECT
    ${COLLECTIVE_GEN_FILES}
    ${SYMMETRIC_GEN_FILES}
    "${CMAKE_CURRENT_SOURCE_DIR}/functions.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/onerank.cu"
    "${CMAKE_CURRENT_SOURCE_DIR}/symmetric/ce_kernel.cu"
)

set_target_properties(pccl_device PROPERTIES
    HG_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(pccl_device PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
    "${CMAKE_CURRENT_SOURCE_DIR}/symmetric"
    "${CMAKE_BINARY_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src/include"
    "${HGGCToolkit_INCLUDE_DIR}"
)

set(_device_hg_opts "")
if(USE_DLTO)
    list(APPEND _device_hg_opts "-dlto" "-O3")
endif()
if(NOT MAX_VREGS STREQUAL "0")
    list(APPEND _device_hg_opts
        "-maxrregcount=${MAX_VREGS}"
        "SHELL:-Xllvm -ppu-patch-tsm-atm-cas=false"
    )
endif()
if(NOT USE_SIMT)
    list(APPEND _device_hg_opts "--no-simt")
endif()
list(APPEND _device_hg_opts
    "SHELL:-Xllvm -ppu-patch-fence-ppu=false"
    "SHELL:-Xllvm -ppu-disable-complexsync-cum=true"
)
if(KEEP)
    set(_keep_base_dir "${CMAKE_CURRENT_BINARY_DIR}/keep")
    file(MAKE_DIRECTORY "${_keep_base_dir}")
    list(APPEND _device_hg_opts "-keep" "-keep-dir=${_keep_base_dir}/")
else()
    list(APPEND _device_hg_opts "SHELL:--hgfatbinary-options -compress-all")
endif()

target_compile_options(pccl_device PRIVATE ${_device_hg_opts})
