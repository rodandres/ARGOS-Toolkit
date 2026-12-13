# CMake package configuration for ARGOS C++ GNC SDK
# Usage:
#   find_package(argos REQUIRED)
#   add_library(my_gnc_plugin SHARED my_controller.cpp)
#   target_link_libraries(my_gnc_plugin PRIVATE argos::gnc_sdk)

if(NOT TARGET argos::gnc_sdk)
    get_filename_component(_ARGOS_CMAKE_DIR "${CMAKE_CURRENT_LIST_FILE}" PATH)
    get_filename_component(_ARGOS_ROOT_DIR "${_ARGOS_CMAKE_DIR}/.." ABSOLUTE)

    add_library(argos::gnc_sdk INTERFACE IMPORTED)
    set_target_properties(argos::gnc_sdk PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_ARGOS_ROOT_DIR}/include"
        INTERFACE_COMPILE_FEATURES "cxx_std_17"
    )
    set(argos_INCLUDE_DIRS "${_ARGOS_ROOT_DIR}/include")
endif()
