cmake_minimum_required(VERSION 3.16)
project(orthog_physguard VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OPG_BUILD_TESTS "Build standalone C++17 unit tests" ON)
option(OPG_BUILD_CLI "Build physguard_cli executable" ON)

add_library(orthog_physguard_core SHARED
    cpp/src/c_api.cpp
)

target_include_directories(orthog_physguard_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)

target_compile_definitions(orthog_physguard_core
    PRIVATE
        OPG_BUILDING_SHARED=1
)

if(MSVC)
    target_compile_options(orthog_physguard_core PRIVATE /W4 /O2 /EHsc)
else()
    target_compile_options(orthog_physguard_core PRIVATE -Wall -Wextra -Wpedantic -O3 -fvisibility=hidden)
endif()

set_target_properties(orthog_physguard_core PROPERTIES
    OUTPUT_NAME "orthog_physguard_core"
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

if(OPG_BUILD_CLI)
    add_executable(physguard_cli cpp/src/cli_main.cpp)
    target_include_directories(physguard_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
    if(MSVC)
        target_compile_options(physguard_cli PRIVATE /W4 /O2 /EHsc)
    else()
        target_compile_options(physguard_cli PRIVATE -Wall -Wextra -Wpedantic -O3)
    endif()
endif()

if(OPG_BUILD_TESTS)
    enable_testing()
    add_executable(test_core cpp/tests/test_core.cpp)
    target_include_directories(test_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
    if(MSVC)
        target_compile_options(test_core PRIVATE /W4 /O2 /EHsc)
    else()
        target_compile_options(test_core PRIVATE -Wall -Wextra -Wpedantic -O3)
    endif()
    add_test(NAME orthog_physguard_core_tests COMMAND test_core)
endif()

install(TARGETS orthog_physguard_core
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
if(OPG_BUILD_CLI)
    install(TARGETS physguard_cli RUNTIME DESTINATION bin)
endif()
install(DIRECTORY cpp/include/orthog_physguard DESTINATION include)
