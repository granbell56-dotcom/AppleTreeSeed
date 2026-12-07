cmake_minimum_required(VERSION 3.10)
project(AppleTreeSeed LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2")
endif()

# ── Bibliothèque cœur (grandira au fil des couches) ──
add_library(appletree_core
  src/core/Tensor.cpp
  src/core/ops.cpp
)
target_include_directories(appletree_core PUBLIC src)

# ── Tests ──
enable_testing()

add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor appletree_core)
add_test(NAME test_tensor COMMAND test_tensor)

add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops appletree_core)
add_test(NAME test_ops COMMAND test_ops)