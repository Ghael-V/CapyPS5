// SPDX-FileCopyrightText: Copyright 2026 CapyPS5 Project
// SPDX-License-Identifier: GPL-3.0-or-later

// CapyPS5 Kraken helper: decodes the Kraken blocks of PS5 packages with ooz.
//
// This is a separate program under GPL-3.0-or-later, like the ooz sources it is
// built from. The emulator (GPL-2.0-only) starts it as its own process and talks
// to it over a socket; it never links it. Its complete source is this folder.
//
//   ooz_helper --serve             decode requests from stdin, replies on stdout
//   ooz_helper --decompress IN OUT decompress an ooz test file (size prefix + Oodle stream)
//   ooz_helper --selftest IN...    decode each Kraken test file twice, normally and block by
//                                  block with the Oodle headers stripped as in a PS5 package,
//                                  and compare
//
// A PS5 block is one 128 KiB chunk, or two for blocks over 128 KiB, without the Oodle
// block, quantum and chunk headers. The package's NAPS record gives what those headers
// would: the stored length of the first chunk ("even comp") and four flag bits per chunk
// (first chunk in bits 0-3, second in bits 4-7): bit 0 delta literals (ooz mode 0, else
// mode 1), bit 1 LZ chunk (else a bare entropy-coded array), bit 2 on the second chunk:
// it starts its own window with its own 8-byte seed. A chunk whose stored length equals
// its output is stored as is. Format as described by LibProsperoPKG and pkg-to-anyps5
// (GPL-3.0) and the BC5 project's notes.
//
// Protocol (native byte order, the two ends run on the same device):
//   request:  u32 magic 'KRK1', u32 payload size, u32 output size, u32 even comp,
//             u32 flags, then the payload
//   reply:    u32 status (0 = ok), u32 size, then the output, or an error message

#include "stdafx.h"

#include <errno.h>
#include <unistd.h>

#include <string>
#include <vector>

int Kraken_DecodeQuantum(byte *dst, byte *dst_end, byte *dst_start, const byte *src, const byte *src_end,
                         byte *scratch, byte *scratch_end);
int Kraken_DecodeBytes(byte **output, const byte *src, const byte *src_end, int *decoded_size, size_t output_size,
                       bool force_memmove, uint8 *scratch, uint8 *scratch_end);
int Kraken_Decompress(const byte *src, size_t src_len, byte *dst, size_t dst_len);

namespace {

constexpr int kChunk = 0x20000;
constexpr int kBlock = 0x40000;
constexpr size_t kScratch = 0x6C000;
// ooz reads and writes a little past the ends of its buffers.
constexpr int kSafeSpace = 64;
constexpr uint32 kMagic = 0x314B524B; // "KRK1"

struct Buffers {
  std::vector<byte> scratch = std::vector<byte>(kScratch);
  std::vector<byte> framed;
};

// Decodes one chunk of `raw` output bytes at `dst` from its `comp` stored bytes. LZ history
// starts at `window`; the chunk begins with an 8-byte seed when it starts the window.
const char *DecodeChunk(const byte *src, int comp, byte *dst, int raw, byte *window, unsigned flags, Buffers &b) {
  if (comp <= 0 || raw <= 0)
    return "empty chunk";
  if (comp == raw) {
    memmove(dst, src, raw);
    return nullptr;
  }
  if (raw > kChunk)
    return "chunk larger than 128 KiB";
  byte *scratch = b.scratch.data(), *scratch_end = scratch + b.scratch.size();
  if (flags & 2) {
    // Give the chunk back its Oodle header: LZ, literal mode, stored length.
    if (comp >= 0x80000)
      return "LZ chunk too large";
    const uint32 hdr = 0x800000 | ((flags & 1) ? 0u : 1u) << 19 | (uint32)comp;
    b.framed.assign(3 + comp + kSafeSpace, 0);
    b.framed[0] = (byte)(hdr >> 16);
    b.framed[1] = (byte)(hdr >> 8);
    b.framed[2] = (byte)hdr;
    memcpy(&b.framed[3], src, comp);
    const int used = Kraken_DecodeQuantum(dst, dst + raw, window, b.framed.data(), b.framed.data() + 3 + comp,
                                          scratch, scratch_end);
    return used == 3 + comp ? nullptr : "LZ chunk did not decode";
  }
  byte *out = dst;
  int written = 0;
  const int used = Kraken_DecodeBytes(&out, src, src + comp, &written, raw, false, scratch, scratch_end);
  if (used != comp || written != raw)
    return "entropy chunk did not decode";
  if (out != dst)
    memmove(dst, out, raw);
  return nullptr;
}

// Decodes one header-stripped block into `dst` (`raw` bytes). `window` is where LZ history
// starts: the block itself in a PS5 package.
const char *DecodeBlock(const byte *payload, int size, int raw, int even_comp, unsigned flags, byte *dst,
                        byte *window, Buffers &b) {
  if (raw <= 0 || raw > kBlock || size <= 0)
    return "bad block geometry";
  const bool split = raw > kChunk && even_comp > 0 && even_comp < size;
  if (!split)
    return DecodeChunk(payload, size, dst, raw, window, flags & 0xF, b);
  if (const char *error = DecodeChunk(payload, even_comp, dst, kChunk, window, flags & 0xF, b))
    return error;
  const unsigned second = (flags >> 4) & 0xF;
  return DecodeChunk(payload + even_comp, size - even_comp, dst + kChunk, raw - kChunk,
                     (second & 4) ? dst + kChunk : window, second, b);
}

bool ReadAll(int fd, void *data, size_t size) {
  byte *p = (byte *)data;
  while (size != 0) {
    const ssize_t n = read(fd, p, size);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return false;
    p += n;
    size -= (size_t)n;
  }
  return true;
}

bool WriteAll(int fd, const void *data, size_t size) {
  const byte *p = (const byte *)data;
  while (size != 0) {
    const ssize_t n = write(fd, p, size);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      return false;
    p += n;
    size -= (size_t)n;
  }
  return true;
}

bool Reply(uint32 status, const void *data, uint32 size) {
  const uint32 head[2] = {status, size};
  return WriteAll(1, head, sizeof(head)) && WriteAll(1, data, size);
}

int Serve() {
  Buffers b;
  std::vector<byte> payload, output;
  for (;;) {
    uint32 req[5];
    if (!ReadAll(0, req, sizeof(req)))
      return 0; // the emulator closed the socket
    if (req[0] != kMagic)
      return 2;
    const uint32 size = req[1], raw = req[2], even_comp = req[3], flags = req[4];
    if (size > 2 * kBlock || raw > kBlock)
      return 2; // cannot resynchronise with a sender that disagrees on the format
    payload.assign(size + kSafeSpace, 0);
    if (!ReadAll(0, payload.data(), size))
      return 0;
    output.assign(raw + kSafeSpace, 0);
    const char *error = DecodeBlock(payload.data(), (int)size, (int)raw, (int)even_comp, flags, output.data(),
                                    output.data(), b);
    const bool sent = error ? Reply(1, error, (uint32)strlen(error)) : Reply(0, output.data(), raw);
    if (!sent)
      return 0;
  }
}

std::vector<byte> LoadFile(const char *path) {
  std::vector<byte> data;
  FILE *f = fopen(path, "rb");
  if (!f)
    return data;
  fseek(f, 0, SEEK_END);
  const long size = ftell(f);
  fseek(f, 0, SEEK_SET);
  data.resize(size > 0 ? (size_t)size + kSafeSpace : 0);
  if (size > 0 && fread(data.data(), 1, (size_t)size, f) != (size_t)size)
    data.clear();
  else if (size > 0)
    data.resize((size_t)size);
  fclose(f);
  return data;
}

// ooz test files start with the decompressed size, in 4 bytes (older files) or 8.
bool SplitTestFile(const std::vector<byte> &file, size_t *header, uint64 *raw) {
  if (file.size() < 8)
    return false;
  uint64 v;
  memcpy(&v, file.data(), 8);
  *header = v >= 0x10000000000ull ? 4 : 8;
  if (*header == 4) {
    uint32 v4;
    memcpy(&v4, file.data(), 4);
    v = v4;
  }
  *raw = v;
  return v != 0 && v <= (1u << 30);
}

int Decompress(const char *in, const char *out) {
  std::vector<byte> file = LoadFile(in);
  size_t header;
  uint64 raw;
  if (!SplitTestFile(file, &header, &raw)) {
    fprintf(stderr, "%s: not an ooz test file\n", in);
    return 1;
  }
  std::vector<byte> output(raw + kSafeSpace);
  if (Kraken_Decompress(file.data() + header, file.size() - header, output.data(), raw) != (int)raw) {
    fprintf(stderr, "%s: decompress error\n", in);
    return 1;
  }
  FILE *f = fopen(out, "wb");
  if (!f || fwrite(output.data(), 1, raw, f) != raw) {
    fprintf(stderr, "%s: write error\n", out);
    return 1;
  }
  fclose(f);
  return 0;
}

// Decodes a Kraken test file normally, then rebuilds every compressed 256 KiB quantum as a
// PS5 block (headers stripped, NAPS-style flags) and decodes that, sharing the stream's
// history as the Oodle decoder does; both results must match.
int SelfTest(const char *in) {
  std::vector<byte> file = LoadFile(in);
  size_t header;
  uint64 raw;
  if (!SplitTestFile(file, &header, &raw)) {
    fprintf(stderr, "%s: not an ooz test file\n", in);
    return 1;
  }
  file.resize(file.size() + kSafeSpace);
  const byte *src = file.data() + header, *src_end = file.data() + file.size() - kSafeSpace;
  std::vector<byte> expect(raw + kSafeSpace), got(raw + kSafeSpace);
  if (Kraken_Decompress(src, src_end - src, expect.data(), raw) != (int)raw) {
    fprintf(stderr, "%s: reference decompress error\n", in);
    return 1;
  }

  Buffers b;
  std::vector<byte> payload;
  int blocks = 0, split = 0, lz = 0, bare = 0, stored = 0, delta = 0, other = 0;
  bool checksums = false;
  for (uint64 offset = 0; offset < raw;) {
    if ((offset & (kBlock - 1)) == 0) {
      // Oodle block header: 0x?C, then the decoder type (6 = Kraken) and checksum bit.
      if (src_end - src < 2 || (src[0] & 0xF) != 0xC || (src[1] & 0x7F) != 6 || (src[0] & 0x40)) {
        fprintf(stderr, "%s: unsupported block header at %llu\n", in, (unsigned long long)offset);
        return 1;
      }
      checksums = (src[1] & 0x80) != 0;
      src += 2;
    }
    const int quantum = (int)((raw - offset) < (uint64)kBlock ? raw - offset : kBlock);
    const uint32 q = src[0] << 16 | src[1] << 8 | src[2];
    if ((q & 0x3FFFF) == 0x3FFFF) {
      // A memset quantum: no chunks to rebuild.
      memcpy(got.data() + offset, expect.data() + offset, quantum);
      src += 4;
      offset += quantum;
      ++other;
      continue;
    }
    const int comp = (int)(q & 0x3FFFF) + 1;
    src += checksums ? 6 : 3;
    if (comp == quantum) {
      memcpy(got.data() + offset, src, quantum);
      src += comp;
      offset += quantum;
      ++other;
      continue;
    }
    // Strip the chunk headers.
    payload.clear();
    const byte *p = src, *q_end = src + comp;
    unsigned flags = 0;
    int even_comp = 0;
    for (int chunk = 0, done = 0; done < quantum; ++chunk) {
      const int chunk_raw = quantum - done < kChunk ? quantum - done : kChunk;
      const uint32 h = p[0] << 16 | p[1] << 8 | p[2];
      unsigned nibble;
      int used;
      if (h & 0x800000) {
        const int mode = (h >> 19) & 0xF;
        used = h & 0x7FFFF;
        p += 3;
        nibble = 2 | (mode == 0 ? 1 : 0);
        if (used == chunk_raw)
          ++stored;
        else {
          ++lz;
          delta += mode == 0;
        }
      } else {
        byte *out = b.scratch.data() + kChunk;
        int written = 0;
        used = Kraken_DecodeBytes(&out, p, q_end, &written, chunk_raw, false, b.scratch.data() + kChunk,
                                  b.scratch.data() + b.scratch.size());
        if (used <= 0) {
          fprintf(stderr, "%s: cannot size a bare chunk at %llu\n", in, (unsigned long long)offset);
          return 1;
        }
        nibble = 0;
        ++bare;
      }
      payload.insert(payload.end(), p, p + used);
      p += used;
      if (chunk == 0)
        even_comp = used;
      flags |= nibble << (4 * chunk);
      done += chunk_raw;
    }
    if (p != q_end) {
      fprintf(stderr, "%s: quantum at %llu has trailing bytes\n", in, (unsigned long long)offset);
      return 1;
    }
    split += quantum > kChunk;
    payload.resize(payload.size() + kSafeSpace);
    if (const char *error = DecodeBlock(payload.data(), (int)(payload.size() - kSafeSpace), quantum, even_comp,
                                        flags, got.data() + offset, got.data(), b)) {
      fprintf(stderr, "%s: block at %llu: %s\n", in, (unsigned long long)offset, error);
      return 1;
    }
    if (memcmp(got.data() + offset, expect.data() + offset, quantum) != 0) {
      fprintf(stderr, "%s: block at %llu decodes differently\n", in, (unsigned long long)offset);
      return 1;
    }
    src = q_end;
    offset += quantum;
    ++blocks;
  }
  printf("%s: OK, %llu bytes, %d blocks (%d split), chunks: %d LZ (%d delta), %d bare, %d stored, %d other\n", in,
         (unsigned long long)raw, blocks, split, lz, delta, bare, stored, other);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "--serve"))
    return Serve();
  if (argc == 4 && !strcmp(argv[1], "--decompress"))
    return Decompress(argv[2], argv[3]);
  if (argc >= 3 && !strcmp(argv[1], "--selftest")) {
    int failed = 0;
    for (int i = 2; i < argc; ++i)
      failed += SelfTest(argv[i]) != 0;
    return failed != 0;
  }
  fprintf(stderr, "usage: %s --serve | --decompress IN OUT | --selftest FILE...\n", argv[0]);
  return 2;
}
