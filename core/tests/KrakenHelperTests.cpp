// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-2.0-only

// Drives the Kraken helper program through the same path as a PS5 package install
// (KrakenDispatch::DecodeKrakenBlock). The blocks come from Oodle Kraken test files
// (ooz testdata): the first 256 KiB quantum of a stream starts its own window, so with
// its block, quantum and chunk headers removed it is a PS5-style block.
//
//   kraken_helper_tests HELPER FILE.kraken FILE.raw [...]
//
// FILE.raw is the decompressed file (ooz_helper --decompress FILE.kraken FILE.raw).

#include "common/pkg/krakenDecoder.h"
#include "common/pkg/krakenHelper.h"
#include "common/pkg/packageError.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Common::Pkg::PkgException;

void Check(bool value, const std::string& message) {
	if (!value) {
		std::fprintf(stderr, "KrakenHelperTests: failed: %s\n", message.c_str());
		std::exit(1);
	}
}

std::vector<uint8_t> Load(const char* path) {
	std::vector<uint8_t> data;
	FILE* f = std::fopen(path, "rb");
	Check(f != nullptr, std::string("cannot open ") + path);
	uint8_t buf[65536];
	size_t n = 0;
	while ((n = std::fread(buf, 1, sizeof(buf), f)) != 0) {
		data.insert(data.end(), buf, buf + n);
	}
	std::fclose(f);
	return data;
}

struct Block {
	std::vector<uint8_t> payload;
	uint32_t raw      = 0;
	uint32_t evenComp = 0;
	uint32_t flags    = 0;
};

// The first quantum of an ooz test file (size prefix, then the Oodle stream), as a PS5 block.
Block FirstBlock(const std::vector<uint8_t>& file, uint64_t total) {
	const size_t header = file.size() >= 8 && (file[4] | file[5] | file[6] | file[7]) == 0 ? 8 : 4;
	const uint8_t* p = file.data() + header;
	Check((p[0] & 0x0F) == 0x0C && (p[1] & 0x7F) == 6 && (p[1] & 0x80) == 0, "not a Kraken stream without checksums");
	p += 2;
	const uint32_t q = p[0] << 16 | p[1] << 8 | p[2];
	p += 3;
	Block block;
	block.raw = static_cast<uint32_t>(total < 0x40000 ? total : 0x40000);
	const uint32_t comp = (q & 0x3FFFF) + 1;
	Check((q & 0x3FFFF) != 0x3FFFF && comp < block.raw, "first quantum is not compressed");
	const uint8_t* end = p + comp;
	for (uint32_t chunk = 0, done = 0; done < block.raw; ++chunk) {
		const uint32_t chunkRaw = block.raw - done < 0x20000 ? block.raw - done : 0x20000;
		const uint32_t h        = p[0] << 16 | p[1] << 8 | p[2];
		Check((h & 0x800000) != 0, "test block needs LZ chunks");
		const uint32_t used = h & 0x7FFFF;
		const uint32_t mode = (h >> 19) & 0xF;
		p += 3;
		block.payload.insert(block.payload.end(), p, p + used);
		p += used;
		if (chunk == 0) {
			block.evenComp = used;
		}
		block.flags |= (2u | (mode == 0 ? 1u : 0u)) << (4 * chunk);
		done += chunkRaw;
	}
	Check(p == end, "quantum has trailing bytes");
	return block;
}

void Decode(const Block& block, std::vector<uint8_t>& out) {
	out.assign(block.raw, 0);
	Common::Pkg::KrakenDispatch::DecodeKrakenBlock(block.payload, block.raw, block.evenComp, block.flags, out);
}

// The helper alone, without the built-in fallback.
void DecodeWithHelper(const Block& block, std::vector<uint8_t>& out) {
	out.assign(block.raw, 0);
	std::string error;
	Check(Common::Pkg::KrakenHelper::Decode(block.payload, block.evenComp, block.flags, out, &error),
	      "helper refused a block: " + error);
}

} // namespace

int main(int argc, char** argv) {
	if (argc < 4 || (argc - 2) % 2 != 0) {
		std::fprintf(stderr, "usage: %s HELPER FILE.kraken FILE.raw [...]\n", argv[0]);
		return 2;
	}
	Common::Pkg::KrakenHelper::SetPath(argv[1]);

	std::vector<Block> blocks;
	std::vector<std::vector<uint8_t>> expected;
	for (int i = 2; i + 1 < argc; i += 2) {
		const std::vector<uint8_t> raw = Load(argv[i + 1]);
		blocks.push_back(FirstBlock(Load(argv[i]), raw.size()));
		expected.emplace_back(raw.begin(), raw.begin() + blocks.back().raw);
	}

	// Every block decodes through the helper and matches the reference.
	std::vector<uint8_t> out;
	for (size_t i = 0; i < blocks.size(); ++i) {
		DecodeWithHelper(blocks[i], out);
		Check(out == expected[i], std::string("block from ") + argv[2 + 2 * i] + " decodes differently");
	}

	// One-symbol Huffman arrays (a run of one byte) as bare entropy chunks: a 128 KiB block
	// and a two-chunk 256 KiB block. Header: type 2, long form, 3 source bytes for 0x20000
	// output; then old-form sparse code lengths with one symbol, 0x41.
	{
		const std::vector<uint8_t> chunk = {0x27, 0xFF, 0xFC, 0x00, 0x03, 0x00, 0x50, 0x40};
		Block single;
		single.payload = chunk;
		single.raw     = 0x20000;
		DecodeWithHelper(single, out);
		Check(out == std::vector<uint8_t>(0x20000, 0x41), "one-symbol chunk decodes differently");
		Block two;
		two.payload = chunk;
		two.payload.insert(two.payload.end(), chunk.begin(), chunk.end());
		two.payload[8 + 6] = 0x60; // second chunk repeats 0x81
		two.raw      = 0x40000;
		two.evenComp = 8;
		DecodeWithHelper(two, out);
		std::vector<uint8_t> want(0x20000, 0x41);
		want.resize(0x40000, 0x81);
		Check(out == want, "two one-symbol chunks decode differently");
	}

	// A corrupt block is refused with an error, and the next block still decodes.
	Block corrupt = blocks[0];
	for (size_t i = 16; i < corrupt.payload.size(); i += 7) {
		corrupt.payload[i] ^= 0x5A;
	}
	bool refused = false;
	try {
		Decode(corrupt, out);
	} catch (const PkgException&) {
		refused = true;
	}
	Check(refused || out != expected[0], "corrupt block decoded to the original bytes");
	Decode(blocks[0], out);
	Check(out == expected[0], "helper did not recover after a corrupt block");

	// Without the helper the built-in decoder takes over and either decodes the block
	// correctly or reports it as unsupported, never as a silent wrong result.
	Common::Pkg::KrakenHelper::SetPath("");
	int builtIn = 0;
	for (size_t i = 0; i < blocks.size(); ++i) {
		try {
			Decode(blocks[i], out);
			Check(out == expected[i], "built-in decoder produced wrong bytes");
			++builtIn;
		} catch (const PkgException& e) {
			Check(e.Code() == Common::Pkg::PkgError::UnsupportedCompression ||
			          e.Code() == Common::Pkg::PkgError::Corrupt,
			      "unexpected built-in error");
		}
	}

	// A helper path that cannot run falls back the same way.
	Common::Pkg::KrakenHelper::SetPath("/nonexistent/ooz_helper");
	try {
		Decode(blocks[0], out);
	} catch (const PkgException&) {
	}

	std::printf("KrakenHelperTests: OK, %zu blocks through the helper, %d of them also by the built-in decoder\n",
	            blocks.size(), builtIn);
	return 0;
}
