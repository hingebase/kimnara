cmake_minimum_required(VERSION 4.4)

if(APPLE AND NOT DEFINED ENV{CONDA_BUILD})
    set(CMAKE_LINKER_TYPE LLD)
endif()

project(
    ${SKBUILD_PROJECT_NAME}
    VERSION ${SKBUILD_PROJECT_VERSION}
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 20)

include(CheckIPOSupported)
check_ipo_supported()
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)

find_package(kimnara REQUIRED CONFIG)

add_library(test SHARED src/test_package_cmake/test.cpp)
target_link_libraries(test PRIVATE kimnara::kimnara)

kimnara_module(
    "${SKBUILD_PROJECT_NAME}._test_module"
    "${SKBUILD_PROJECT_NAME}._test_module:_module"
    PYTHONPATH "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

if(
    CMAKE_SYSTEM_PROCESSOR STREQUAL "AMD64"
    OR CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"
)
    kimnara_module(
        "${SKBUILD_PROJECT_NAME}.test_module"
        "${SKBUILD_PROJECT_NAME}._test_module:_module"
        PYTHONPATH "${CMAKE_CURRENT_SOURCE_DIR}/src"
        TARGET_CPU x86-64-v2
    )
endif()

install(
    TARGETS test
    DESTINATION "${SKBUILD_PROJECT_NAME}"
)
