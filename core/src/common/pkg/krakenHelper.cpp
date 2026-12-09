// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

#include "common/pkg/krakenHelper.h"

#include <mutex>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <csignal>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#define KYTY_KRAKEN_HELPER 1
#endif

namespace Common::Pkg::KrakenHelper {

namespace {

constexpr uint32_t kMagic = 0x314B524B; // "KRK1"
// The helper decodes a 256 KiB block in milliseconds; this only catches a hung process.
constexpr int kTimeoutMs = 30000;

std::mutex  g_mutex;
std::string g_path;

#if KYTY_KRAKEN_HELPER

pid_t g_pid    = -1;
int   g_socket = -1;
// After a failed start, the path is not retried until it changes.
bool  g_broken = false;

void StopLocked() {
	if (g_socket >= 0) {
		close(g_socket); // the helper exits on end of input
		g_socket = -1;
	}
	if (g_pid > 0) {
		int status = 0;
		if (waitpid(g_pid, &status, WNOHANG) == 0) {
			kill(g_pid, SIGKILL);
			waitpid(g_pid, &status, 0);
		}
		g_pid = -1;
	}
}

bool StartLocked(std::string* error) {
	int sv[2];
	if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) {
		*error = "cannot create the helper socket";
		return false;
	}
	posix_spawn_file_actions_t actions;
	posix_spawn_file_actions_init(&actions);
	posix_spawn_file_actions_adddup2(&actions, sv[1], 0);
	posix_spawn_file_actions_adddup2(&actions, sv[1], 1);
	char* argv[] = {const_cast<char*>(g_path.c_str()), const_cast<char*>("--serve"), nullptr};
	char* envp[] = {nullptr};
	pid_t pid    = -1;
	const int rc = posix_spawn(&pid, g_path.c_str(), &actions, nullptr, argv, envp);
	posix_spawn_file_actions_destroy(&actions);
	close(sv[1]);
	if (rc != 0) {
		close(sv[0]);
		*error = "cannot start the Kraken helper (" + std::to_string(rc) + ")";
		return false;
	}
	g_pid    = pid;
	g_socket = sv[0];
	return true;
}

bool SendAll(const void* data, size_t size) {
	const auto* p = static_cast<const uint8_t*>(data);
	while (size != 0) {
		const ssize_t n = send(g_socket, p, size, MSG_NOSIGNAL);
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n <= 0) {
			return false;
		}
		p += n;
		size -= static_cast<size_t>(n);
	}
	return true;
}

bool ReceiveAll(void* data, size_t size) {
	auto* p = static_cast<uint8_t*>(data);
	while (size != 0) {
		pollfd fd {g_socket, POLLIN, 0};
		const int ready = poll(&fd, 1, kTimeoutMs);
		if (ready < 0 && errno == EINTR) {
			continue;
		}
		if (ready <= 0) {
			return false;
		}
		const ssize_t n = recv(g_socket, p, size, 0);
		if (n < 0 && errno == EINTR) {
			continue;
		}
		if (n <= 0) {
			return false;
		}
		p += n;
		size -= static_cast<size_t>(n);
	}
	return true;
}

#endif

} // namespace

void SetPath(std::string path) {
	std::lock_guard lock(g_mutex);
	if (path == g_path) {
		return;
	}
#if KYTY_KRAKEN_HELPER
	StopLocked();
	g_broken = false;
#endif
	g_path = std::move(path);
}

bool Decode(std::span<const uint8_t> payload, uint32_t evenComp, uint32_t flags, std::span<uint8_t> dst,
            std::string* error) {
#if KYTY_KRAKEN_HELPER
	std::lock_guard lock(g_mutex);
	if (g_path.empty() || g_broken) {
		*error = g_path.empty() ? "no Kraken helper" : "the Kraken helper could not start";
		return false;
	}
	// A helper that died (for instance on a corrupt block) is started again once.
	for (int attempt = 0; attempt < 2; ++attempt) {
		if (g_socket < 0 && !StartLocked(error)) {
			g_broken = true;
			return false;
		}
		const uint32_t request[5] = {kMagic, static_cast<uint32_t>(payload.size()), static_cast<uint32_t>(dst.size()),
		                             evenComp, flags};
		uint32_t reply[2] = {};
		if (SendAll(request, sizeof(request)) && SendAll(payload.data(), payload.size()) &&
		    ReceiveAll(reply, sizeof(reply))) {
			if (reply[0] == 0) {
				if (reply[1] == dst.size() && ReceiveAll(dst.data(), dst.size())) {
					return true;
				}
			} else if (reply[1] < 4096) {
				std::string message(reply[1], '\0');
				if (ReceiveAll(message.data(), message.size())) {
					*error = "Kraken helper: " + message;
					return false; // the helper is fine, the block is not
				}
			}
		}
		*error = "the Kraken helper stopped";
		StopLocked();
	}
	return false;
#else
	(void)payload;
	(void)evenComp;
	(void)flags;
	(void)dst;
	*error = "no Kraken helper on this platform";
	return false;
#endif
}

void Stop() {
#if KYTY_KRAKEN_HELPER
	std::lock_guard lock(g_mutex);
	StopLocked();
#endif
}

} // namespace Common::Pkg::KrakenHelper
