# Ceres Solver - A fast non-linear least squares minimizer
# Copyright 2023 Google Inc. All rights reserved.
# http://ceres-solver.org/
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of Google Inc. nor the names of its contributors may be
#   used to endorse or promote products derived from this software without
#   specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# Author: alexs.mac@gmail.com (Alex Stewart)

# Checks and applies the sanitizers listed in SANITIZERS to the C and C++
# targets of the project. The sanitizers.cmake toolchain file in this
# directory adds this file to CMAKE_PROJECT_INCLUDE, which every project() call
# includes after enabling its languages. Options added again by a nested
# project() call are removed as duplicates.
block()
  # Set the recommended additional common compile flags for any sanitizer to
  # get the best possible output, e.g [1] but make them visible in the cache
  # so that the user can edit them if required.
  # [1]: https://clang.llvm.org/docs/AddressSanitizer.html#usage
  set(COMMON_SANITIZER_COMPILE_OPTIONS
    "-g -fno-omit-frame-pointer -fno-optimize-sibling-calls"
    CACHE STRING "Common compile flags enabled for any sanitizer")

  include(CheckCXXCompilerFlag)
  include(CMakePushCheckState)

  set(REQUESTED_SANITIZERS ${SANITIZERS})
  list(REMOVE_DUPLICATES REQUESTED_SANITIZERS)

  foreach(REQUESTED_SANITIZER IN LISTS REQUESTED_SANITIZERS)
    set(SANITIZER_FLAG -fsanitize=${REQUESTED_SANITIZER})
    string(MAKE_C_IDENTIFIER "HAVE_SANITIZER_${REQUESTED_SANITIZER}"
      SANITIZER_CHECK_VAR)
    cmake_push_check_state()
    list(APPEND CMAKE_REQUIRED_LINK_OPTIONS ${SANITIZER_FLAG})
    check_cxx_compiler_flag(${SANITIZER_FLAG} ${SANITIZER_CHECK_VAR})
    cmake_pop_check_state()
    if (NOT ${SANITIZER_CHECK_VAR})
      message(FATAL_ERROR "Specified sanitizer: ${REQUESTED_SANITIZER} is not "
        "supported by the compiler.")
    endif()
    message(DEBUG "Enabling sanitizer: ${REQUESTED_SANITIZER}")
    # As per the Clang documentation, the sanitizer flags must be added to both
    # the compiler and linker flags.
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${SANITIZER_FLAG}>)
    add_link_options($<$<LINK_LANGUAGE:C,CXX>:${SANITIZER_FLAG}>)
  endforeach()

  separate_arguments(COMMON_OPTIONS NATIVE_COMMAND
    "${COMMON_SANITIZER_COMPILE_OPTIONS}")
  foreach(OPTION IN LISTS COMMON_OPTIONS)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${OPTION}>)
  endforeach()
endblock()
