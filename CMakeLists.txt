cmake_minimum_required(VERSION 3.20)
project(vktrain LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Vulkan REQUIRED)
find_package(Threads REQUIRED)
find_program(GLSLC_EXE NAMES glslc REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(SHADER_BIN   ${CMAKE_BINARY_DIR}/shaders)
set(SHADER_GEN   ${CMAKE_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${SHADER_BIN} ${SHADER_GEN})

file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/shaders/*.comp)

# Shaders that are compiled twice: once fp32, once with fp16 storage buffers
# (STORAGE_F16) and fp32 accumulation. The f16 module is named <name>_f16.
set(F16_SHADERS
  fill copy add relu relu_bwd gelu gelu_bwd bias_add bias_grad matmul adamw
  attention_fwd attention_rowdot attention_bwd_dq attention_bwd_dkv
  transpose_bthd layernorm layernorm_bwd layernorm_bwd_params
  kv_write attn_decode_scores attn_decode_av)

# Kernels with a subgroup-arithmetic fast path (compiled with USE_SUBGROUP).
set(SG_SHADERS layernorm layernorm_bwd softmax_ce reduce_sum attention_rowdot attn_decode_av)

set(SPV_FILES "")
foreach(SRC ${SHADER_SOURCES})
  get_filename_component(NAME ${SRC} NAME_WE)
  set(SPV ${SHADER_BIN}/${NAME}.spv)
  add_custom_command(
    OUTPUT ${SPV}
    COMMAND ${GLSLC_EXE} -O --target-env=vulkan1.1 ${SRC} -o ${SPV}
    DEPENDS ${SRC}
    COMMENT "glslc ${NAME}.comp"
    VERBATIM)
  list(APPEND SPV_FILES ${SPV})

  if(NAME IN_LIST F16_SHADERS)
    set(SPV16 ${SHADER_BIN}/${NAME}_f16.spv)
    add_custom_command(
      OUTPUT ${SPV16}
      COMMAND ${GLSLC_EXE} -O --target-env=vulkan1.1 -DSTORAGE_F16=1 ${SRC} -o ${SPV16}
      DEPENDS ${SRC}
      COMMENT "glslc ${NAME}.comp (f16 storage)"
      VERBATIM)
    list(APPEND SPV_FILES ${SPV16})
  endif()

  if(NAME IN_LIST SG_SHADERS)
    set(SPVSG ${SHADER_BIN}/${NAME}_sg.spv)
    add_custom_command(
      OUTPUT ${SPVSG}
      COMMAND ${GLSLC_EXE} -O --target-env=vulkan1.1 -DUSE_SUBGROUP=1 ${SRC} -o ${SPVSG}
      DEPENDS ${SRC}
      COMMENT "glslc ${NAME}.comp (subgroup)"
      VERBATIM)
    list(APPEND SPV_FILES ${SPVSG})
    if(NAME IN_LIST F16_SHADERS)
      set(SPVSG16 ${SHADER_BIN}/${NAME}_sg_f16.spv)
      add_custom_command(
        OUTPUT ${SPVSG16}
        COMMAND ${GLSLC_EXE} -O --target-env=vulkan1.1 -DUSE_SUBGROUP=1 -DSTORAGE_F16=1 ${SRC} -o ${SPVSG16}
        DEPENDS ${SRC}
        COMMENT "glslc ${NAME}.comp (subgroup + f16)"
        VERBATIM)
      list(APPEND SPV_FILES ${SPVSG16})
    endif()
  endif()
endforeach()

set(SHADER_HEADER ${SHADER_GEN}/vktrain_shaders.h)
add_custom_command(
  OUTPUT ${SHADER_HEADER}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/embed_spv.py ${SHADER_HEADER} ${SPV_FILES}
  DEPENDS ${SPV_FILES} ${CMAKE_SOURCE_DIR}/tools/embed_spv.py
  COMMENT "embedding SPIR-V"
  VERBATIM)

file(GLOB CORE_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/*.cpp)
add_library(vktrain STATIC ${CORE_SOURCES} ${SHADER_HEADER})
target_include_directories(vktrain
  PUBLIC  ${CMAKE_SOURCE_DIR}/include
  PRIVATE ${CMAKE_SOURCE_DIR}/src ${SHADER_GEN})
target_link_libraries(vktrain PUBLIC Vulkan::Vulkan)
target_compile_options(vktrain PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)

add_executable(quickstart examples/quickstart.cpp)
target_link_libraries(quickstart PRIVATE vktrain)

add_executable(train_mlp examples/train_mlp.cpp)
target_link_libraries(train_mlp PRIVATE vktrain)

add_executable(train_attn examples/train_attn.cpp)
target_link_libraries(train_attn PRIVATE vktrain)

add_executable(location_app examples/location_app.cpp)
target_include_directories(location_app PRIVATE ${CMAKE_SOURCE_DIR}/third_party)
target_link_libraries(location_app PRIVATE vktrain Threads::Threads)

add_executable(decode examples/decode.cpp)
target_link_libraries(decode PRIVATE vktrain)

add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE vktrain)

enable_testing()
add_test(NAME vktrain_ops COMMAND test_ops)

# Optional demo data; generation needs ImageMagick and exiftool.
add_custom_target(sample_data
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_photo_dataset.py
          ${CMAKE_SOURCE_DIR}/sample_data
  COMMENT "Generating synthetic photo dataset (ImageMagick + exiftool)"
  VERBATIM)
