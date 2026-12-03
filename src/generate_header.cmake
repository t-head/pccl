# CMake script to generate pccl.h from pccl.h.in

file(READ ${INPUT_FILE} CONTENT)

# Replace placeholders with actual values
string(REPLACE "\${pccl:Major}" "${PCCL_MAJOR}" CONTENT "${CONTENT}")
string(REPLACE "\${pccl:Minor}" "${PCCL_MINOR}" CONTENT "${CONTENT}")
string(REPLACE "\${pccl:Patch}" "${PCCL_PATCH}" CONTENT "${CONTENT}")
string(REPLACE "\${pccl:Suffix}" "${PCCL_SUFFIX}" CONTENT "${CONTENT}")
string(REPLACE "\${pccl:Version}" "${PCCL_VERSION_CODE}" CONTENT "${CONTENT}")

file(WRITE ${OUTPUT_FILE} "${CONTENT}")
