cmake_minimum_required(VERSION 3.16)
project(numerical_optimization_library VERSION 0.1.0 LANGUAGES CXX)

option(BUILD_PYTHON "Build the optional pybind11 Python module" OFF)

add_library(numerical_core
  src/matrix.cpp
  src/lu.cpp
  src/qr.cpp
  src/cholesky.cpp
  src/cg.cpp
  src/advanced.cpp
  src/optimization.cpp)
target_include_directories(numerical_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(numerical_core PUBLIC cxx_std_20)
set_target_properties(numerical_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(numerical_core PUBLIC Threads::Threads)

include(CTest)
if(BUILD_TESTING)
  add_executable(numerical_core_tests tests/test_core.cpp)
  target_link_libraries(numerical_core_tests PRIVATE numerical_core)
  add_test(NAME numerical_core_tests COMMAND numerical_core_tests)
endif()

if(BUILD_PYTHON)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(numerical_core_python bindings/python.cpp)
  target_link_libraries(numerical_core_python PRIVATE numerical_core)
  set_target_properties(numerical_core_python PROPERTIES OUTPUT_NAME numerical_core)
  install(TARGETS numerical_core_python LIBRARY DESTINATION . COMPONENT python
          RUNTIME DESTINATION . COMPONENT python)
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(src/matrix.cpp PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:-fopt-info-vec-optimized>")
endif()

include(GNUInstallDirs)
install(TARGETS numerical_core ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
