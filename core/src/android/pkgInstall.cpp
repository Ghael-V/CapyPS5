// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

// PS5 package install for the Android app: reads a fake/debug PS5 package with the
// common/pkg reader (KytyPS5 pull request #2645) and writes its files to a folder.
// Built with exceptions, like the reader; nothing here throws past the JNI boundary.

#include "common/pkg/krakenHelper.h"
#include "common/pkg/packageError.h"
#include "common/pkg/packageSource.h"
#include "common/pkg/ps5Cnt.h"
#include "common/pkg/ps5InnerImage.h"
#include "common/pkg/ps5Package.h"

#include <jni.h>

#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

namespace {

using Common::Pkg::PkgError;
using Common::Pkg::PkgException;

struct Cancelled {};

const char* ErrorName(PkgError code) {
	switch (code) {
		case PkgError::Retail:
		case PkgError::Encrypted: return "Retail";
		case PkgError::UnsupportedCompression: return "Unsupported";
		case PkgError::NoSpace: return "NoSpace";
		case PkgError::BadMagic:
		case PkgError::Ps4Rejected: return "NotPkg";
		case PkgError::Io:
		case PkgError::NotFound: return "Io";
		default: return "Corrupt";
	}
}

std::string ToString(JNIEnv* env, jstring value) {
	const char* chars = env->GetStringUTFChars(value, nullptr);
	std::string result(chars != nullptr ? chars : "");
	if (chars != nullptr) {
		env->ReleaseStringUTFChars(value, chars);
	}
	return result;
}

std::unique_ptr<Common::Pkg::Ps5Package> OpenPackage(const std::string& path) {
	std::string error;
	std::shared_ptr<Common::Pkg::PackageSource> source = Common::Pkg::PackageSource::Open(path, &error);
	if (source == nullptr) {
		throw PkgException(PkgError::Io, error.empty() ? "cannot open the package" : error);
	}
	return Common::Pkg::Ps5Package::Open(source);
}

// Runs `body`; returns its result, or "!<reason>\t<message>" when it fails.
template <typename Body>
std::string Guard(Body&& body) {
	try {
		return body();
	} catch (const Cancelled&) {
		return "!Cancelled\tcancelled";
	} catch (const PkgException& e) {
		return std::string("!") + ErrorName(e.Code()) + "\t" + e.what();
	} catch (const std::exception& e) {
		return std::string("!Io\t") + e.what();
	} catch (...) {
		return "!Io\tunknown error";
	}
}

} // namespace

extern "C" {

// The Kraken helper program (a separate GPL-3.0 executable, see common/pkg/krakenHelper.h).
JNIEXPORT void JNICALL Java_org_capyps5_emulator_NativeBridge_nativeSetKrakenHelper(JNIEnv* env, jclass /*clazz*/,
                                                                                    jstring jpath) {
	Common::Pkg::KrakenHelper::SetPath(ToString(env, jpath));
}

// "<titleId>\t<contentId>\t<total bytes>", or "!<reason>\t<message>".
JNIEXPORT jstring JNICALL Java_org_capyps5_emulator_NativeBridge_nativePs5PkgInfo(JNIEnv* env, jclass /*clazz*/,
                                                                                   jstring jpath) {
	const std::string path   = ToString(env, jpath);
	const std::string result = Guard([&]() {
		auto package = OpenPackage(path);
		auto tree    = package->LoadTree();
		const auto total = static_cast<long long>(tree.filesSize + package->Cnt().filesSize);
		return package->GetTitleId() + "\t" + package->ContentId() + "\t" + std::to_string(total);
	});
	// The helper is only needed while a package is read.
	Common::Pkg::KrakenHelper::Stop();
	return env->NewStringUTF(result.c_str());
}

// Writes the game's files (app0 at the top, CNT metadata under sce_sys) into `out`.
// `listener.onProgress(done, total)` returns false to cancel. "" on success, else
// "!<reason>\t<message>".
JNIEXPORT jstring JNICALL Java_org_capyps5_emulator_NativeBridge_nativePs5PkgExtract(JNIEnv* env, jclass /*clazz*/,
                                                                                      jstring jpath, jstring jout,
                                                                                      jobject listener) {
	const std::string path = ToString(env, jpath);
	const std::filesystem::path out(ToString(env, jout));
	jclass    listenerClass = env->GetObjectClass(listener);
	jmethodID onProgress    = env->GetMethodID(listenerClass, "onProgress", "(JJ)Z");

	const std::string result = Guard([&]() -> std::string {
		auto package = OpenPackage(path);
		auto tree    = package->LoadTree();
		const auto& cnt   = package->Cnt();
		const int64_t total = tree.filesSize + cnt.filesSize;
		int64_t done = 0;
		int64_t reported = -1;
		auto report = [&](bool force) {
			if (!force && done - reported < (8 << 20)) {
				return;
			}
			reported = done;
			const bool go = env->CallBooleanMethod(listener, onProgress, static_cast<jlong>(done),
			                                       static_cast<jlong>(total));
			if (env->ExceptionCheck()) {
				env->ExceptionClear();
				throw Cancelled {};
			}
			if (!go) {
				throw Cancelled {};
			}
		};
		auto writeFile = [&](const std::filesystem::path& target, auto&& fill) {
			std::filesystem::create_directories(target.parent_path());
			FILE* file = std::fopen(target.c_str(), "wb");
			if (file == nullptr) {
				throw PkgException(PkgError::Io, "cannot write " + target.string());
			}
			std::unique_ptr<FILE, int (*)(FILE*)> closer(file, &std::fclose);
			fill(file);
			if (std::fflush(file) != 0) {
				throw PkgException(PkgError::NoSpace, "write failed for " + target.string());
			}
		};

		report(true);
		for (const auto& entry: tree.files) {
			writeFile(out / entry.Path(), [&](FILE* file) {
				tree.image->CopyTo(entry.logical, entry.size, [&](const uint8_t* data, size_t size) {
					if (size != 0 && std::fwrite(data, 1, size, file) != size) {
						throw PkgException(PkgError::NoSpace, "write failed");
					}
					done += static_cast<int64_t>(size);
					report(false);
				});
			});
		}
		for (const auto& entry: cnt.files) {
			// CNT names come from the package's name table: keep them inside sce_sys.
			const std::filesystem::path name = std::filesystem::path(entry.name).lexically_normal();
			if (name.empty() || name.is_absolute() || *name.begin() == "..") {
				continue;
			}
			writeFile(out / "sce_sys" / name, [&](FILE* file) {
				if (!entry.bytes.empty() && std::fwrite(entry.bytes.data(), 1, entry.bytes.size(), file) != entry.bytes.size()) {
					throw PkgException(PkgError::NoSpace, "write failed");
				}
			});
			done += static_cast<int64_t>(entry.bytes.size());
		}
		report(true);
		return "";
	});
	// The helper is only needed while a package is read.
	Common::Pkg::KrakenHelper::Stop();
	return env->NewStringUTF(result.c_str());
}

} // extern "C"
