cmake_minimum_required(VERSION 3.16)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" REUNIX_VERSION_LINE LIMIT_COUNT 1)
string(STRIP "${REUNIX_VERSION_LINE}" REUNIX_VERSION_LINE)
string(REGEX REPLACE "-[^-]*$" "" REUNIX_VERSION_NUMERIC "${REUNIX_VERSION_LINE}")

project(ReUnix VERSION ${REUNIX_VERSION_NUMERIC} LANGUAGES C)

add_library(reunix_crypt INTERFACE)
if(UNIX AND NOT APPLE)
    find_library(REUNIX_CRYPT_LIBRARY crypt)
    if(REUNIX_CRYPT_LIBRARY)
        target_link_libraries(reunix_crypt INTERFACE ${REUNIX_CRYPT_LIBRARY})
    else()
        target_link_libraries(reunix_crypt INTERFACE crypt)
    endif()
endif()

set(REUNIX_IMAGE_NAME "reunix-${REUNIX_VERSION_NUMERIC}-x86.iso")
message(STATUS "ReUnix version ${REUNIX_VERSION_LINE} (image ${REUNIX_IMAGE_NAME})")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic -Werror)

option(REUNIX_ENABLE_COVERAGE "Instrument C sources for LLVM source-based coverage" OFF)

if(REUNIX_ENABLE_COVERAGE)
    set(REUNIX_LLVM_COV "" CACHE FILEPATH "llvm-cov matching the coverage compiler")
    set(REUNIX_LLVM_PROFDATA "" CACHE FILEPATH "llvm-profdata matching the coverage compiler")

    if(NOT REUNIX_LLVM_COV OR NOT REUNIX_LLVM_PROFDATA)
        # Use the toolchain that matches the compiler. Apple clang pairs with
        # the Command Line Tools' xcrun tools; upstream clang pairs with
        # llvm-cov/llvm-profdata next to the compiler or on PATH.
        execute_process(COMMAND "${CMAKE_C_COMPILER}" --version
                        OUTPUT_VARIABLE REUNIX_CC_VERSION
                        OUTPUT_STRIP_TRAILING_WHITESPACE
                        ERROR_QUIET)
        if(REUNIX_CC_VERSION MATCHES "Apple clang")
            execute_process(COMMAND xcrun --find llvm-cov
                            OUTPUT_VARIABLE REUNIX_XCRUN_LLVM_COV
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_QUIET)
            execute_process(COMMAND xcrun --find llvm-profdata
                            OUTPUT_VARIABLE REUNIX_XCRUN_LLVM_PROFDATA
                            OUTPUT_STRIP_TRAILING_WHITESPACE
                            ERROR_QUIET)
            if(REUNIX_XCRUN_LLVM_COV)
                set(REUNIX_LLVM_COV "${REUNIX_XCRUN_LLVM_COV}")
            endif()
            if(REUNIX_XCRUN_LLVM_PROFDATA)
                set(REUNIX_LLVM_PROFDATA "${REUNIX_XCRUN_LLVM_PROFDATA}")
            endif()
        endif()
        if(NOT REUNIX_LLVM_COV)
            get_filename_component(REUNIX_CC_BINDIR "${CMAKE_C_COMPILER}" DIRECTORY)
            find_program(REUNIX_LLVM_COV NAMES llvm-cov
                         HINTS "${REUNIX_CC_BINDIR}" /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin)
        endif()
        if(NOT REUNIX_LLVM_PROFDATA)
            get_filename_component(REUNIX_CC_BINDIR "${CMAKE_C_COMPILER}" DIRECTORY)
            find_program(REUNIX_LLVM_PROFDATA NAMES llvm-profdata
                         HINTS "${REUNIX_CC_BINDIR}" /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin)
        endif()
    endif()

    if(NOT REUNIX_LLVM_COV OR NOT REUNIX_LLVM_PROFDATA)
        message(FATAL_ERROR "llvm-cov and llvm-profdata are required for REUNIX_ENABLE_COVERAGE")
    endif()
    message(STATUS "Coverage tools: ${REUNIX_LLVM_COV}, ${REUNIX_LLVM_PROFDATA}")
    file(WRITE "${CMAKE_BINARY_DIR}/coverage-tools.txt"
         "${REUNIX_LLVM_COV}\n${REUNIX_LLVM_PROFDATA}\n${CMAKE_C_COMPILER}\n")
    add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
    add_link_options(-fprofile-instr-generate -fcoverage-mapping)
endif()

add_executable(reunix-info
    src/reunix_info.c
)
target_include_directories(reunix-info PRIVATE include)

add_executable(elf2aout
    src/tools/elf2aout.c
)

add_executable(v7fs_tool
    src/tools/v7fs_tool.c
)

add_executable(v7mon
    src/tools/v7mon.c
)

add_executable(reunix-pwhash
    src/reunix_pwhash.c
    os/user/v7_auth.c
)
add_executable(reunix-integrity
    src/reunix_integrity.c
)
target_include_directories(reunix-pwhash PRIVATE os/user/libauth)
target_compile_options(reunix-pwhash PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(reunix-pwhash PRIVATE reunix_crypt)

# The IA-32 userland is assembled by the AT&T True Unix cross build script.
add_custom_target(v7-userland
    COMMAND ${CMAKE_SOURCE_DIR}/tools/build-v7-userland.sh
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Building the IA-32 AT&T True Unix userland utilities"
    VERBATIM)
add_dependencies(v7-userland elf2aout)

add_subdirectory(user/commands)

enable_testing()
add_subdirectory(tests/vendor)
add_subdirectory(tests/tools)
add_subdirectory(system-monitor)
add_subdirectory(gui/ude)
add_subdirectory(tests/ude)
add_subdirectory(tests/v10)
add_subdirectory(tests/svr4)
add_subdirectory(tests/desktop)
add_subdirectory(tests/auth)
add_subdirectory(tests/memory)
add_subdirectory(tests/networking)
add_subdirectory(tests/fuzz)

add_test(NAME reunix-info-smoke COMMAND reunix-info)
add_test(NAME reunix-accounts
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/commands/test_accounts.sh"
            "${CMAKE_BINARY_DIR}/user/commands")
add_test(NAME v10-userland-commands
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/commands/test_v10_commands.sh"
            "${CMAKE_BINARY_DIR}/user/commands")
add_test(NAME posix-options
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/apps/test_posix_options.sh"
            "user/commands")
add_test(NAME apps-userland-integration
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/apps/test_userland_apps.sh"
            "${CMAKE_BINARY_DIR}/user/commands")
add_test(NAME docs-evidence-consistency
    COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/tools/test_doc_evidence.sh")

if(REUNIX_ENABLE_COVERAGE)
    add_custom_target(coverage
        COMMAND /bin/sh "${CMAKE_SOURCE_DIR}/tests/coverage.sh"
                --build-dir "${CMAKE_BINARY_DIR}" --no-build
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        USES_TERMINAL
        VERBATIM
    )
endif()

