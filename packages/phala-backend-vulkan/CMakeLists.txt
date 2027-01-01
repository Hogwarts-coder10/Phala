cmake_minimum_required(VERSION 3.20)
project(phala_backend_vulkan VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PHALA_VULKAN_BUILD_TESTS "Build standalone C11 ABI smoke test" ON)

find_path(VULKAN_INCLUDE_DIR vulkan/vulkan.h REQUIRED)
find_program(GLSL_COMPILER NAMES glslc glslangValidator REQUIRED)

set(SHADER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/vec_add.comp")
set(SHADER_SPV "${CMAKE_CURRENT_BINARY_DIR}/vec_add.spv")
set(SHADER_HDR "${CMAKE_CURRENT_BINARY_DIR}/generated/vec_add_spv.hpp")

if(GLSL_COMPILER MATCHES "glslc$")
    set(GLSL_ARGS "${SHADER_SRC}" -o "${SHADER_SPV}")
else()
    set(GLSL_ARGS -V "${SHADER_SRC}" -o "${SHADER_SPV}")
endif()

add_custom_command(
    OUTPUT "${SHADER_SPV}" "${SHADER_HDR}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND "${GLSL_COMPILER}" ${GLSL_ARGS}
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT=${SHADER_SPV}"
        "-DOUTPUT=${SHADER_HDR}"
        "-DSYMBOL=kVecAddSpv"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake"
    DEPENDS "${SHADER_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spv.cmake"
    COMMENT "Compiling and embedding vec_add.comp SPIR-V"
    VERBATIM
)

add_library(phala_vulkan SHARED
    src/vulkan_context.cpp
    src/backend_abi.cpp
    "${SHADER_HDR}"
)

target_include_directories(phala_vulkan PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/include"
    "${VULKAN_INCLUDE_DIR}"
)

target_link_libraries(phala_vulkan PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(phala_vulkan PROPERTIES
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

if(PHALA_VULKAN_BUILD_TESTS)
    add_executable(test_vulkan_abi tests/test_vulkan_abi.c)
    target_include_directories(test_vulkan_abi PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/include"
    )
    target_link_libraries(test_vulkan_abi PRIVATE phala_vulkan)
    target_compile_options(test_vulkan_abi PRIVATE -Wall -Wextra)
endif()

install(TARGETS phala_vulkan
    LIBRARY DESTINATION phala_backend_vulkan
)
