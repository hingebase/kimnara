cmake_minimum_required(VERSION 4.4)

if(APPLE AND NOT DEFINED ENV{CONDA_BUILD})
    set(CMAKE_LINKER_TYPE LLD)
endif()

project(
    ${SKBUILD_PROJECT_NAME}
    VERSION ${SKBUILD_PROJECT_VERSION}
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)

include(CheckIPOSupported)
check_ipo_supported()
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)

find_package(kimnara REQUIRED CONFIG)

add_library(test SHARED src/test_package_cmake/test.cpp)
target_link_libraries(test PRIVATE kimnara::kimnara)

install(
    TARGETS test
    DESTINATION "${SKBUILD_PROJECT_NAME}"
)
