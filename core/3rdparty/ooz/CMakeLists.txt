# ooz is GPL-3.0-or-later. It is built only as the separate ooz_helper program that
# the emulator starts as a child process (src/common/pkg/krakenHelper.*); never link
# it into the GPL-2.0-only emulator. See README-capy.md.
add_executable(ooz_helper EXCLUDE_FROM_ALL ps5_helper.cpp kraken.cpp lzna.cpp bitknit.cpp)
target_compile_definitions(ooz_helper PRIVATE OOZ_NO_CLI)
target_compile_options(ooz_helper PRIVATE -O2 -fno-strict-aliasing -w)
set_target_properties(ooz_helper PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(ANDROID)
	# Started from nativeLibraryDir with an empty environment: no shared libc++ to find.
	target_link_options(ooz_helper PRIVATE -static-libstdc++)
endif()
