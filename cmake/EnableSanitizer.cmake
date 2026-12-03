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

# Usage: enable_sanitizer(REQUIRED_SANITIZERS) where REQUIRED_SANITIZERS should
# contain the list of sanitizers to enable via add_compile_options and
# add_link_options for C and C++ targets.
#
# The specified sanitizers will be checked both for compatibility with the
# current compiler and with each other as some sanitizers are mutually
# exclusive.
function(enable_sanitizer)
  if (NOT ARGN)
    return()
  endif()

  # According to the Clang documentation [1] the following sanitizers are
  # mutually exclusive.
  # [1]: https://clang.llvm.org/docs/UsersManual.html#controlling-code-generation
  set(INCOMPATIBLE_SANITIZERS address thread memory)
  # Set the recommended additional common compile flags for any sanitizer to
  # get the best possible output, e.g [2] but make them visible in the cache
  # so that the user can edit them if required.
  # [2]: https://clang.llvm.org/docs/AddressSanitizer.html#usage
  set(COMMON_SANITIZER_COMPILE_OPTIONS
    "-g -fno-omit-frame-pointer -fno-optimize-sibling-calls"
    CACHE STRING "Common compile flags enabled for any sanitizer")

  set(REQUESTED_SANITIZERS ${ARGN})
  list(REMOVE_DUPLICATES REQUESTED_SANITIZERS)

  # Check that the specified list of sanitizers to enable does not include
  # multiple entries from the incompatible list.
  set(MERGED_SANITIZERS ${REQUESTED_SANITIZERS} ${INCOMPATIBLE_SANITIZERS})
  list(LENGTH MERGED_SANITIZERS COMBINED_LENGTH)
  list(REMOVE_DUPLICATES MERGED_SANITIZERS)
  list(LENGTH MERGED_SANITIZERS COMBINED_LENGTH_NO_DUPLICATES)
  math(EXPR VALID_LENGTH "${COMBINED_LENGTH} - 1")
  if (COMBINED_LENGTH_NO_DUPLICATES LESS VALID_LENGTH)
    string(JOIN ", " PRETTY_REQUESTED_SANITIZERS ${REQUESTED_SANITIZERS})
    string(JOIN ", " PRETTY_INCOMPATIBLE_SANITIZERS ${INCOMPATIBLE_SANITIZERS})
    message(FATAL_ERROR "Found incompatible sanitizers in requested set: "
      "${PRETTY_REQUESTED_SANITIZERS}. The following sanitizers are mutually "
      "exclusive: ${PRETTY_INCOMPATIBLE_SANITIZERS}")
  endif()

  include(CheckCXXCompilerFlag)
  include(CMakePushCheckState)

  unset(ADDED_SANITIZER)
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
    set(ADDED_SANITIZER TRUE)
    # As per the Clang documentation, the sanitizer flags must be added to both
    # the compiler and linker flags.
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${SANITIZER_FLAG}>)
    add_link_options($<$<LINK_LANGUAGE:C,CXX>:${SANITIZER_FLAG}>)
  endforeach()
  if (ADDED_SANITIZER)
    separate_arguments(_COMMON_SANITIZER_COMPILE_OPTIONS NATIVE_COMMAND
      "${COMMON_SANITIZER_COMPILE_OPTIONS}")
    foreach(_OPTION IN LISTS _COMMON_SANITIZER_COMPILE_OPTIONS)
      add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:${_OPTION}>)
    endforeach()
  endif()
endfunction()
