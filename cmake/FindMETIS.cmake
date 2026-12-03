#
# Copyright (c) 2025 Sergiu Deitsch
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
#[=======================================================================[.rst:
Module for locating METIS
=========================

Read-only variables:

``METIS_FOUND``
  Indicates whether the library has been found.

``METIS_VERSION``
  Indicates library version.

Targets
-------

``METIS::METIS``
  Specifies targets that should be passed to target_link_libraries.
]=======================================================================]

include (FindPackageHandleStandardArgs)

find_path (METIS_INCLUDE_DIR NAMES metis.h
  PATH_SUFFIXES include
  DOC "METIS include directory")
find_library (METIS_LIBRARY_DEBUG NAMES metis
  PATH_SUFFIXES Debug
  DOC "METIS debug library")
find_library (METIS_LIBRARY_RELEASE NAMES metis
  PATH_SUFFIXES Release
  DOC "METIS release library")

if (METIS_LIBRARY_RELEASE)
  if (METIS_LIBRARY_DEBUG)
    set (METIS_LIBRARY debug ${METIS_LIBRARY_DEBUG} optimized
      ${METIS_LIBRARY_RELEASE} CACHE STRING "METIS library")
  else (METIS_LIBRARY_DEBUG)
    set (METIS_LIBRARY ${METIS_LIBRARY_RELEASE} CACHE FILEPATH "METIS library")
  endif (METIS_LIBRARY_DEBUG)
elseif (METIS_LIBRARY_DEBUG)
  set (METIS_LIBRARY ${METIS_LIBRARY_DEBUG} CACHE FILEPATH "METIS library")
endif (METIS_LIBRARY_RELEASE)

set (_METIS_VERSION_HEADER "${METIS_INCLUDE_DIR}/metis.h")

if (EXISTS "${_METIS_VERSION_HEADER}")
  file (READ "${_METIS_VERSION_HEADER}" _METIS_VERSION_CONTENTS)

  if (_METIS_VERSION_CONTENTS MATCHES "#define METIS_VER_MAJOR[ \t]+([0-9]+)")
    set (METIS_VERSION_MAJOR "${CMAKE_MATCH_1}")
  endif ()
  if (_METIS_VERSION_CONTENTS MATCHES "#define METIS_VER_MINOR[ \t]+([0-9]+)")
    set (METIS_VERSION_MINOR "${CMAKE_MATCH_1}")
  endif ()
  if (_METIS_VERSION_CONTENTS MATCHES "#define METIS_VER_SUBMINOR[ \t]+([0-9]+)")
    set (METIS_VERSION_PATCH "${CMAKE_MATCH_1}")
  endif ()

  if (DEFINED METIS_VERSION_MAJOR
      AND DEFINED METIS_VERSION_MINOR
      AND DEFINED METIS_VERSION_PATCH)
    set (METIS_VERSION
      "${METIS_VERSION_MAJOR}.${METIS_VERSION_MINOR}.${METIS_VERSION_PATCH}")
    set (METIS_VERSION_COMPONENTS 3)
  endif ()
endif (EXISTS "${_METIS_VERSION_HEADER}")

mark_as_advanced (METIS_INCLUDE_DIR METIS_LIBRARY_DEBUG METIS_LIBRARY_RELEASE
  METIS_LIBRARY)

find_package_handle_standard_args (METIS REQUIRED_VARS
  METIS_INCLUDE_DIR METIS_LIBRARY VERSION_VAR METIS_VERSION)

if (METIS_FOUND AND NOT TARGET METIS::METIS)
  add_library (METIS::METIS IMPORTED UNKNOWN)
  set_property (TARGET METIS::METIS PROPERTY INTERFACE_INCLUDE_DIRECTORIES
    "${METIS_INCLUDE_DIR}")

  # METIS_LIBRARY takes precedence since it can also be provided by the user.
  # Configuration specific locations are used only if it refers to both the
  # debug and the release library.
  if (METIS_LIBRARY MATCHES "^(debug|optimized);")
    set_property (TARGET METIS::METIS PROPERTY IMPORTED_LOCATION_RELEASE
      "${METIS_LIBRARY_RELEASE}")
    set_property (TARGET METIS::METIS PROPERTY IMPORTED_LOCATION_DEBUG
      "${METIS_LIBRARY_DEBUG}")
    set_property (TARGET METIS::METIS APPEND PROPERTY IMPORTED_CONFIGURATIONS
      RELEASE DEBUG)
  else ()
    set_property (TARGET METIS::METIS PROPERTY IMPORTED_LOCATION
      "${METIS_LIBRARY}")
  endif (METIS_LIBRARY MATCHES "^(debug|optimized);")
endif (METIS_FOUND AND NOT TARGET METIS::METIS)
