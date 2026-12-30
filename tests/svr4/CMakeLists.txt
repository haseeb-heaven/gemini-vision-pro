add_executable(svr4-elf-test
    test_svr4_elf.c
    ${CMAKE_SOURCE_DIR}/src/svr4/svr4_elf.c
)
target_include_directories(svr4-elf-test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME svr4-elf COMMAND svr4-elf-test)

add_executable(svr4-vm-test
    test_svr4_vm.c
    ${CMAKE_SOURCE_DIR}/src/svr4/svr4_vm.c
)
target_include_directories(svr4-vm-test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME svr4-vm COMMAND svr4-vm-test)

add_executable(svr4-ipc-test
    test_svr4_ipc.c
    ${CMAKE_SOURCE_DIR}/src/svr4/svr4_ipc.c
)
target_include_directories(svr4-ipc-test PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME svr4-ipc COMMAND svr4-ipc-test)

add_executable(svr4-png-loader-config-test
    test_svr4_png_loader.c
)
target_compile_definitions(svr4-png-loader-config-test
    PRIVATE REUNIX_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME svr4-png-loader-config COMMAND svr4-png-loader-config-test)

add_test(NAME mate-apps-hybrid
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/svr4/test_mate_apps.sh")
