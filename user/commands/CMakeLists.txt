# ReUnix project code; not part of original Research Unix V7.

set(REUNIX_V10_SINGLE_COMMANDS
    cut
    paste
    head
    tail
    fold
    expand
    unexpand
    fmt
    xargs
    dirname
    printenv
    strings
    seq
    printf
    id
    groups
    vmstat
    renice
    ps
    mk
    useradd
    userdel
    hoc
    cpio
)

foreach(cmd IN LISTS REUNIX_V10_SINGLE_COMMANDS)
    add_executable(cmd_${cmd} ${cmd}.c)
    set_target_properties(cmd_${cmd} PROPERTIES OUTPUT_NAME ${cmd})
    target_compile_features(cmd_${cmd} PRIVATE c_std_11)
    target_compile_definitions(cmd_${cmd} PRIVATE _POSIX_C_SOURCE=200809L)
    target_compile_options(cmd_${cmd} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()

# POSIX utilities that are also built for the IA-32 guest image by
# tools/build-v7-userland.sh; building them on the host keeps their behaviour
# under CTest without needing a QEMU boot.
set(REUNIX_POSIX_SINGLE_COMMANDS
    env
    locale
    getconf
    mkfifo
    grep
    od
    cat
    cp
    mv
    mkdir
    touch
)

foreach(cmd IN LISTS REUNIX_POSIX_SINGLE_COMMANDS)
    add_executable(cmd_${cmd} ${cmd}.c)
    set_target_properties(cmd_${cmd} PROPERTIES OUTPUT_NAME ${cmd})
    target_compile_features(cmd_${cmd} PRIVATE c_std_11)
    target_compile_definitions(cmd_${cmd} PRIVATE _POSIX_C_SOURCE=200809L)
    target_compile_options(cmd_${cmd} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()

add_library(v10_termlib STATIC
    ${CMAKE_SOURCE_DIR}/userland/v10/libtermlib/termlib.c
)
target_include_directories(v10_termlib PUBLIC ${CMAKE_SOURCE_DIR}/userland/v10/include)
target_compile_options(v10_termlib PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(v10_curses STATIC
    ${CMAKE_SOURCE_DIR}/userland/v10/libcurses/curses.c
)
target_link_libraries(v10_curses PUBLIC v10_termlib)
target_compile_options(v10_curses PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(cmd_tput tput.c)
set_target_properties(cmd_tput PROPERTIES OUTPUT_NAME tput)
target_link_libraries(cmd_tput PRIVATE v10_termlib)
target_compile_features(cmd_tput PRIVATE c_std_11)
target_compile_definitions(cmd_tput PRIVATE _POSIX_C_SOURCE=200809L)
target_compile_options(cmd_tput PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_executable(cmd_compress compress/compress.c)
set_target_properties(cmd_compress PROPERTIES OUTPUT_NAME compress)
target_compile_features(cmd_compress PRIVATE c_std_11)
target_compile_definitions(cmd_compress PRIVATE _POSIX_C_SOURCE=200809L)
target_compile_options(cmd_compress PRIVATE -Wall -Wextra -Wpedantic -Werror)

add_library(reunix_auth_host STATIC
    ${CMAKE_SOURCE_DIR}/os/user/v7_auth.c
)
target_include_directories(reunix_auth_host PUBLIC ${CMAKE_SOURCE_DIR}/os/user/libauth)
target_include_directories(cmd_useradd PRIVATE ${CMAKE_SOURCE_DIR}/os/user/libauth)
target_include_directories(cmd_userdel PRIVATE ${CMAKE_SOURCE_DIR}/os/user/libauth)
target_compile_features(reunix_auth_host PRIVATE c_std_11)
target_compile_options(reunix_auth_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(reunix_auth_host PUBLIC reunix_crypt)
target_link_libraries(cmd_useradd PRIVATE reunix_auth_host)
target_link_libraries(cmd_userdel PRIVATE reunix_auth_host)
