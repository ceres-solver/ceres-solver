# Ceres Solver - A fast non-linear least squares minimizer
# Copyright 2026 Google Inc. All rights reserved.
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

# Toolchain file that builds C and C++ code with sanitizers:
#
#   cmake --toolchain <ceres>/cmake/toolchain/sanitizers.cmake \
#         -DSANITIZERS="address;undefined" ...
#
# SANITIZERS is a list of names accepted by -fsanitize=. The flags are applied
# with add_compile_options and add_link_options at the end of the first
# project() call, so CMAKE_<LANG>_FLAGS and CMAKE_<TYPE>_LINKER_FLAGS extend
# them but cannot remove them. A selection changed in an existing build directory takes
# effect on the next configure.
#
# SANITIZERS_CHAINLOAD_TOOLCHAIN_FILE names another toolchain file, such as one
# for cross-compiling, which is loaded first.

# CMake reads a toolchain file more than once per configure. The guard keeps
# the appends below from repeating.
include_guard(GLOBAL)

set(SANITIZERS "" CACHE STRING
  "Semicolon-separated list of sanitizers, such as address, memory or thread")
set(SANITIZERS_CHAINLOAD_TOOLCHAIN_FILE "" CACHE FILEPATH
  "Toolchain file to load before enabling the sanitizers")

if (SANITIZERS_CHAINLOAD_TOOLCHAIN_FILE)
  include("${SANITIZERS_CHAINLOAD_TOOLCHAIN_FILE}")
endif()

# try_compile projects read this toolchain file again, but see only the
# variables listed here.
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES
  SANITIZERS_CHAINLOAD_TOOLCHAIN_FILE)

if (NOT SANITIZERS)
  return()
endif()

block()
  # According to the Clang documentation [1] the following sanitizers are
  # mutually exclusive.
  # [1]: https://clang.llvm.org/docs/UsersManual.html#controlling-code-generation
  set(INCOMPATIBLE_SANITIZERS address thread memory)

  set(REQUESTED_SANITIZERS ${SANITIZERS})
  list(REMOVE_DUPLICATES REQUESTED_SANITIZERS)

  string(JOIN "|" INCOMPATIBLE_PATTERN ${INCOMPATIBLE_SANITIZERS})
  set(REQUESTED_INCOMPATIBLE_SANITIZERS ${REQUESTED_SANITIZERS})
  list(FILTER REQUESTED_INCOMPATIBLE_SANITIZERS
    INCLUDE REGEX "^(${INCOMPATIBLE_PATTERN})$")
  list(LENGTH REQUESTED_INCOMPATIBLE_SANITIZERS NUM_INCOMPATIBLE_SANITIZERS)

  if (NUM_INCOMPATIBLE_SANITIZERS GREATER 1)
    string(JOIN ", " PRETTY_REQUESTED_SANITIZERS ${REQUESTED_SANITIZERS})
    string(JOIN ", " PRETTY_INCOMPATIBLE_SANITIZERS ${INCOMPATIBLE_SANITIZERS})
    message(FATAL_ERROR "Found incompatible sanitizers in requested set: "
      "${PRETTY_REQUESTED_SANITIZERS}. The following sanitizers are mutually "
      "exclusive: ${PRETTY_INCOMPATIBLE_SANITIZERS}")
  endif()
endblock()

# Flags in CMAKE_<LANG>_FLAGS_INIT would only seed the CMAKE_<LANG>_FLAGS cache
# entries, which a user value replaces. The compiler is not known yet either,
# so the flags are checked and applied at the end of the first project() call.
if (CMAKE_PROJECT_INCLUDE AND CMAKE_VERSION VERSION_LESS 3.29)
  message(FATAL_ERROR "SANITIZERS cannot be combined with "
    "CMAKE_PROJECT_INCLUDE=${CMAKE_PROJECT_INCLUDE} in CMake ${CMAKE_VERSION}, "
    "since CMAKE_PROJECT_INCLUDE accepts a list only in CMake 3.29 or later.")
endif()
list(APPEND CMAKE_PROJECT_INCLUDE
  "${CMAKE_CURRENT_LIST_DIR}/sanitizers-project-include.cmake")
