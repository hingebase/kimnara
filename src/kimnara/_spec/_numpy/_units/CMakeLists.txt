kimnara_add_module(_accel accel.cpp)
target_link_libraries(_accel PRIVATE Python::NumPy)
install(TARGETS _accel DESTINATION "${SKBUILD_PROJECT_NAME}/_spec/_numpy/_units")
