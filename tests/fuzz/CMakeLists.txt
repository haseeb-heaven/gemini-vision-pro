# ReUnix project code; not part of original Research Unix V7.
# Host-side fuzz and adversarial harnesses for issue #574.

set(REUNIX_FUZZ_SAN_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
if(CMAKE_C_COMPILER_ID STREQUAL "Clang")
    set(REUNIX_FUZZ_SAN_FLAGS ${REUNIX_FUZZ_SAN_FLAGS} -fno-sanitize-recover=all)
endif()

function(reunix_add_fuzz target source)
    add_executable(${target} ${source} ${ARGN})
    target_include_directories(${target} PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/os/kernel/reunix)
    target_compile_options(${target} PRIVATE ${REUNIX_FUZZ_SAN_FLAGS})
    target_link_options(${target} PRIVATE ${REUNIX_FUZZ_SAN_FLAGS})
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES TIMEOUT 300)
endfunction()

reunix_add_fuzz(fuzz-net-stack net_fuzz.c
    ${CMAKE_SOURCE_DIR}/os/kernel/reunix/net_core.c
    ${CMAKE_SOURCE_DIR}/os/kernel/reunix/net_tcp.c)

reunix_add_fuzz(fuzz-svr4-elf svr4_elf_fuzz.c
    ${CMAKE_SOURCE_DIR}/src/svr4/svr4_elf.c)

reunix_add_fuzz(fuzz-svr4-ipc svr4_ipc_fuzz.c
    ${CMAKE_SOURCE_DIR}/src/svr4/svr4_ipc.c)
