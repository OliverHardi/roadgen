cmake_minimum_required(VERSION 3.20)
project(roadgen CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()

include(FetchContent)

# SDL3: window, input and the GPU API (Metal on macOS, Vulkan / D3D12 elsewhere).
set(SDL_SHARED OFF CACHE BOOL "" FORCE)
set(SDL_STATIC ON CACHE BOOL "" FORCE)
set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(SDL3 URL https://github.com/libsdl-org/SDL/releases/download/release-3.4.22/SDL3-3.4.22.tar.gz)
FetchContent_MakeAvailable(SDL3)

# Shaders are GLSL, compiled at startup: glslang -> SPIR-V, then (Metal)
# SPIRV-Cross -> MSL with the binding layout SDL_gpu expects.
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_GLSLANG_BINARIES OFF CACHE BOOL "" FORCE)
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(BUILD_EXTERNAL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glslang URL https://github.com/KhronosGroup/glslang/archive/refs/tags/16.7.0.tar.gz)
FetchContent_MakeAvailable(glslang)
set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_SHARED OFF CACHE BOOL "" FORCE)
set(SPIRV_CROSS_STATIC ON CACHE BOOL "" FORCE)
set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
FetchContent_Declare(spirv_cross URL https://github.com/KhronosGroup/SPIRV-Cross/archive/refs/tags/vulkan-sdk-1.4.363.0.tar.gz)
FetchContent_MakeAvailable(spirv_cross)

# Dear ImGui for the tuning panel (no CMake of its own, so build it here).
FetchContent_Declare(imgui URL https://github.com/ocornut/imgui/archive/refs/tags/v1.91.8.tar.gz)
FetchContent_MakeAvailable(imgui)
add_library(imgui_lib STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_sdlgpu3.cpp)
target_include_directories(imgui_lib PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui_lib PUBLIC SDL3::SDL3)

# Image loading for the ground textures (assets/textures): stb_image (JPG,
# PNG) and tinyexr (EXR, with its bundled miniz). Header-only; their
# implementations are compiled in src/images.cpp (and miniz here).
FetchContent_Declare(stb URL https://github.com/nothings/stb/archive/21866938dc8288aec83f31bb02e655a0d3847cd7.tar.gz SOURCE_SUBDIR none)
FetchContent_Declare(tinyexr URL https://github.com/syoyo/tinyexr/archive/refs/tags/v1.0.12.tar.gz SOURCE_SUBDIR none)
FetchContent_MakeAvailable(stb tinyexr)
# glTF (the cars' models, assets/cars/*.glb): cgltf, header-only (its
# implementation in src/carmodel.cpp).
FetchContent_Declare(cgltf URL https://github.com/jkuhlmann/cgltf/archive/refs/tags/v1.14.tar.gz SOURCE_SUBDIR none)
FetchContent_MakeAvailable(cgltf)
# Mesh simplification (the traffic's cars' far versions, carmodel.cpp): meshoptimizer (MIT).
FetchContent_Declare(meshoptimizer URL https://github.com/zeux/meshoptimizer/archive/refs/tags/v0.24.tar.gz)
FetchContent_MakeAvailable(meshoptimizer)

# Jolt Physics (MIT): vehicles' collisions with the ground, roads and things
# by them. Double precision: the world spans a couple of hundred km.
set(DOUBLE_PRECISION ON CACHE BOOL "" FORCE)
set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(ENABLE_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
set(FLOATING_POINT_EXCEPTIONS_ENABLED OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
FetchContent_Declare(JoltPhysics URL https://github.com/jrouwe/JoltPhysics/archive/refs/tags/v5.5.0.tar.gz SOURCE_SUBDIR Build)
FetchContent_MakeAvailable(JoltPhysics)
add_library(miniz_lib STATIC ${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c)
target_include_directories(miniz_lib PUBLIC ${tinyexr_SOURCE_DIR}/deps/miniz)

add_executable(roadgen
  src/main.cpp
  src/images.cpp
  src/gpu.cpp
  src/gfx.cpp
  src/view3d.cpp
  src/poles.cpp
  src/signs.cpp
  src/scatter.cpp
  src/crush.cpp
  src/carmodel.cpp
  src/interior.cpp
  src/props.cpp
  src/trees.cpp
  src/sky.cpp
  src/shadows.cpp
  src/water.cpp
  src/post.cpp
  src/rays.cpp
  src/ssao.cpp
  src/headlights.cpp
  src/signals.cpp
  src/lanegraph.cpp
  src/ground.cpp
  src/physics.cpp
  src/traffic.cpp
  src/windlines.cpp
  src/taa.cpp
  src/bridges.cpp
  src/earthworks.cpp
  src/gores.cpp
  src/lanes.cpp
    src/surface.cpp
  src/audit.cpp
  src/noise.cpp
  src/network.cpp
  src/router.cpp
  src/alignment.cpp
  src/profile.cpp
  src/crossings.cpp
  src/intersections.cpp
  src/interchanges.cpp
  src/terrain_image.cpp)
target_link_libraries(roadgen PRIVATE Jolt meshoptimizer imgui_lib miniz_lib SDL3::SDL3 glslang glslang-default-resource-limits spirv-cross-msl spirv-cross-glsl spirv-cross-core)
target_include_directories(roadgen PRIVATE ${glslang_SOURCE_DIR} ${stb_SOURCE_DIR} ${tinyexr_SOURCE_DIR} ${cgltf_SOURCE_DIR})
target_compile_definitions(roadgen PRIVATE RG_SHADER_DIR="${CMAKE_SOURCE_DIR}/shaders" RG_ASSET_DIR="${CMAKE_SOURCE_DIR}/assets")
target_compile_options(roadgen PRIVATE -Wall -Wextra)

add_executable(alignment_test tests/alignment_test.cpp src/alignment.cpp)
enable_testing()
add_test(NAME alignment COMMAND alignment_test)
add_executable(profile_test tests/profile_test.cpp src/profile.cpp)
add_test(NAME profile COMMAND profile_test)

# The road signs' texture (assets/signs/atlas.png, .txt) from the MUTCD
# images there: run it after changing which signs are used.
add_executable(sign_atlas tools/sign_atlas.cpp)
target_include_directories(sign_atlas PRIVATE ${stb_SOURCE_DIR})
target_compile_definitions(sign_atlas PRIVATE RG_ASSET_DIR="${CMAKE_SOURCE_DIR}/assets")
