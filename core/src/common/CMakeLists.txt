# SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
# SPDX-FileCopyrightText: Copyright KytyPS5 contributors; based on Kyty, Copyright (c) 2021 InoriRus (MIT)
# SPDX-License-Identifier: GPL-2.0-only

file(GLOB common_src CONFIGURE_DEPENDS
	"*.cpp"
	"logging/*.cpp"
	"platform/*.cpp"
)

file(GLOB_RECURSE common_headers CONFIGURE_DEPENDS "*.h")

if(KYTY_CLANG_CL)
	set_source_files_properties(${common_src} PROPERTIES COMPILE_FLAGS "-Wno-pragma-pack")
endif()

# PS5 package reader (KytyPS5 pull request #2645). It reports failures with PkgException,
# so it is built with exceptions although the project is not.
file(GLOB common_pkg_src CONFIGURE_DEPENDS "pkg/*.cpp" "pkg/kraken/*.cpp")
if(KYTY_CLANG_CL OR MSVC)
	set_source_files_properties(${common_pkg_src} PROPERTIES COMPILE_OPTIONS "/EHsc")
elseif(CLANG OR GCC)
	set_source_files_properties(${common_pkg_src} PROPERTIES COMPILE_OPTIONS "-fexceptions")
endif()

add_library(common STATIC ${common_src} ${common_pkg_src} ${common_headers})

target_include_directories(common
	PUBLIC ${KYTY_SOURCE_DIR}
	PRIVATE
		${KYTY_THIRD_PARTY_DIR}/cpuinfo/include
)

target_link_libraries(common
	PUBLIC
		fmt::fmt
		Tracy::TracyClient
	PRIVATE
		cpuinfo
		kyty_git_version
		spdlog::spdlog
		ZArchive::zarchive
		nlohmann_json::nlohmann_json
)

get_property(inc_headers TARGET common PROPERTY INCLUDE_DIRECTORIES)
set(check_headers ${CMAKE_CURRENT_SOURCE_DIR})

clang_tidy_check(common "" "${check_headers}" "${inc_headers}")
include_what_you_use(common "${inc_headers}")
