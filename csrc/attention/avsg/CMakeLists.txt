# SPDX-License-Identifier: Apache-2.0

foreach(OP_NAME IN ITEMS avsg_match avsg_copy)
    if(NOT ASCEND_OP_NAME OR ASCEND_OP_NAME STREQUAL "ALL" OR ASCEND_OP_NAME STREQUAL "all"
       OR OP_NAME IN_LIST ASCEND_OP_NAME)
        add_subdirectory(${OP_NAME}/op_host)
    endif()
endforeach()
