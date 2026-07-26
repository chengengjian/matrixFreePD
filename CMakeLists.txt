cmake_minimum_required(VERSION 3.20)
project(matrixFreePD LANGUAGES CXX CUDA)

# ---- Options ----
set(CUDA_ARCH 86 CACHE STRING "CUDA compute capability (RTX 3090 = 86, Turing = 75, Ada = 89)")
option(MFPD_DOUBLE "Use double precision (slower on consumer GPUs)" OFF)

set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---- CUDA flags ----
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math -lineinfo")
if(MSVC)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler /std:c++17 /W3 /utf-8")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /utf-8")
else()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler -std=c++17")
endif()

# ---- Dependencies ----
find_package(CUDAToolkit REQUIRED)

# ---- Sources ----
set(SRC
  src/main.cu
  src/mesh.cu
  src/pairs.cu
  src/tfa.cu
  src/famf.cu
  src/pamf.cu
  src/cg.cu
  src/bc.cu
  src/rhs.cu
)

add_executable(mfpd ${SRC})
target_include_directories(mfpd PRIVATE src)

# PAMF kernel: cap registers to hit the thesis 64-reg/thread occupancy target
set_source_files_properties(src/pamf.cu PROPERTIES
  CUDA_OPTIONS "-maxrregcount=64")

target_link_libraries(mfpd PRIVATE CUDA::cudart CUDA::cublas)

if(MFPD_DOUBLE)
  target_compile_definitions(mfpd PRIVATE MFPD_DOUBLE=1)
endif()
