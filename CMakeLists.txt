cmake_minimum_required(VERSION 3.18)

project(argos_cpp LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cpp
    cpp/argos/bindings.cpp
    cpp/argos/actuators/rcs_bank.cpp
    cpp/argos/gnc/builtins.cpp
    cpp/argos/gnc/gnc_bindings.cpp
    cpp/argos/gnc/pipeline.cpp
    cpp/argos/gnc/plugin_loader.cpp
    cpp/argos/history/history_buffer.cpp
    cpp/argos/mission/builtins.cpp
    cpp/argos/mission/mission_bindings.cpp
    cpp/argos/mission/mission_manager.cpp
    cpp/argos/sensors/absolute_sensor_bank.cpp
    cpp/argos/solvers/rk45.cpp
    cpp/argos/propagators/dynamic_models.cpp
    cpp/argos/propagators/dynamics_factory.cpp
    cpp/argos/propagators/propagator.cpp
)

target_include_directories(_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/cpp/include"
)

target_compile_features(_cpp PRIVATE cxx_std_17)

if(UNIX AND NOT APPLE)
    target_link_libraries(_cpp PRIVATE ${CMAKE_DL_LIBS})
endif()

install(
    TARGETS _cpp
    DESTINATION argos
)

install(
    DIRECTORY cpp/include/
    DESTINATION argos/include
)

install(
    FILES cpp/cmake/argosConfig.cmake
    DESTINATION argos/cmake
)
