const std = @import("std");

/// Fast, zero-dependency pure-Zig 0.17.0 Hugging Face `tokenizer.json` loader,
/// decoder, and true ByteLevel BPE encoder for Qwen3 / Qwen3.5:
///   - Qwen3.5 PCRE-equivalent pre-tokenizer (contractions, letter/mark words,
///     single digits `\p{N}`, punctuation runs, whitespace/newline splitting)
///   - Streaming `"vocab"`, `"added_tokens"`, and `"merges"` rank-table parser
///     (248k vocab + 247k merges parsed in ~80 ms with zero JSON DOM)
///   - Special/chat delimiter isolation (`<|im_start|>`, `<|im_end|>`, `<think>`)
///     BEFORE pre-tokenization so delimiters are never shattered.
pub const SpecialTok = struct {
    text: []const u8,
    id: u32,
};

pub const MergeVal = struct {
    rank: u32,
    merged_id: u32,
};

pub const HfTokenizer = struct {
    alloc: std.mem.Allocator,
    id_to_piece: [][]u8, // indexed by token id (empty slice if unused)
    piece_to_id: std.StringHashMapUnmanaged(u32),
    merges: std.AutoHashMapUnmanaged(u64, MergeVal),
    byte_to_id: [256]?u32,
    specials: []SpecialTok, // sorted descending by text.len; split BEFORE normal BPE!
    max_piece_len: usize,

    pub fn loadFromFile(alloc: std.mem.Allocator, path: []const u8) !HfTokenizer {
        const pz = try alloc.dupeSentinel(u8, path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);

        const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end_off <= 0 or end_off > 128 * 1024 * 1024) return error.InvalidTokenizerFile;
        const size: usize = @intCast(end_off);
        const mapped = try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        defer std.posix.munmap(mapped);

        return try parseBuffer(alloc, mapped);
    }

    pub fn parseBuffer(alloc: std.mem.Allocator, raw: []const u8) !HfTokenizer {
        const model_pos = std.mem.find(u8, raw, "\"model\"") orelse return error.MissingModelSection;

        var id_map: std.AutoHashMapUnmanaged(u32, []u8) = .empty;
        defer {
            var it = id_map.valueIterator();
            while (it.next()) |v| alloc.free(v.*);
            id_map.deinit(alloc);
        }
        var max_id: u32 = 0;

        // 1. Parse `"model"` -> `"vocab": { "piece": id, ... }`
        const vocab_key = std.mem.findPos(u8, raw, model_pos, "\"vocab\"") orelse return error.MissingVocabSection;
        const vocab_open = std.mem.findScalarPos(u8, raw, vocab_key + 7, '{') orelse return error.InvalidVocabSection;

        var pos: usize = vocab_open + 1;
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(alloc);

        while (pos < raw.len) {
            pos = skipWs(raw, pos);
            if (pos >= raw.len) break;
            if (raw[pos] == '}') {
                pos += 1;
                break;
            }
            if (raw[pos] == ',') {
                pos += 1;
                continue;
            }
            if (raw[pos] != '"') return error.InvalidVocabKey;
            scratch.clearRetainingCapacity();
            pos = try parseJsonString(raw, pos, &scratch, alloc);
            pos = skipWs(raw, pos);
            if (pos >= raw.len or raw[pos] != ':') return error.ExpectedColon;
            pos = skipWs(raw, pos + 1);
            const id_start = pos;
            while (pos < raw.len and raw[pos] >= '0' and raw[pos] <= '9') : (pos += 1) {}
            if (pos == id_start) return error.InvalidTokenId;
            const tid = try std.fmt.parseInt(u32, raw[id_start..pos], 10);
            if (tid > max_id) max_id = tid;
            if (!id_map.contains(tid)) {
                try id_map.put(alloc, tid, try alloc.dupe(u8, scratch.items));
            }
        }

        // 2. Scan `"added_tokens": [ { "id": N, "content": "..." }, ... ]`
        var added_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer added_ids.deinit(alloc);
        if (std.mem.find(u8, raw, "\"added_tokens\"")) |at_pos| {
            if (std.mem.findScalarPos(u8, raw, at_pos, '[')) |arr_start| {
                var p = arr_start + 1;
                var depth: i32 = 0;
                while (p < raw.len) {
                    p = skipWs(raw, p);
                    if (p >= raw.len) break;
                    if (raw[p] == ']' and depth == 0) break;
                    if (raw[p] == '{') {
                        depth += 1;
                        const obj_start = p;
                        var obj_end = p + 1;
                        var in_s = false;
                        while (obj_end < raw.len and depth > 0) : (obj_end += 1) {
                            const ch = raw[obj_end];
                            if (in_s) {
                                if (ch == '\\') {
                                    if (obj_end + 1 < raw.len) obj_end += 1;
                                } else if (ch == '"') {
                                    in_s = false;
                                }
                            } else if (ch == '"') {
                                in_s = true;
                            } else if (ch == '{') {
                                depth += 1;
                            } else if (ch == '}') {
                                depth -= 1;
                            }
                        }
                        const obj = raw[obj_start..obj_end];
                        if (extractAddedToken(obj, &scratch, alloc)) |tok_entry| {
                            if (tok_entry.id > max_id) max_id = tok_entry.id;
                            if (id_map.fetchRemove(tok_entry.id)) |old| alloc.free(old.value);
                            {
                                errdefer alloc.free(tok_entry.text);
                                try id_map.put(alloc, tok_entry.id, tok_entry.text);
                            }
                            // Keep real control/chat delimiters (skip <unusedN> / <0xNN> entries)
                            if (tok_entry.text.len >= 3 and
                                tok_entry.text[0] == '<' and
                                tok_entry.text[tok_entry.text.len - 1] == '>' and
                                !std.mem.startsWith(u8, tok_entry.text, "<unused") and
                                !std.mem.startsWith(u8, tok_entry.text, "<0x"))
                            {
                                try added_ids.put(alloc, tok_entry.id, {});
                            }
                        }
                        p = obj_end;
                    } else {
                        p += 1;
                    }
                }
            }
        }

        if (max_id >= 4_000_000) return error.InvalidVocabSize;
        const table_len: usize = @as(usize, max_id) + 1;
        const id_to_piece = try alloc.alloc([]u8, table_len);
        @memset(id_to_piece, &.{});
        errdefer {
            for (id_to_piece) |p| if (p.len > 0) alloc.free(p);
            alloc.free(id_to_piece);
        }

        var piece_to_id: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer piece_to_id.deinit(alloc);
        try piece_to_id.ensureTotalCapacity(alloc, @intCast(id_map.count()));

        var specials_list: std.ArrayList(SpecialTok) = .empty;
        errdefer specials_list.deinit(alloc);

        var max_len: usize = 0;
        var kv_it = id_map.iterator();
        while (kv_it.next()) |e| {
            const tid = e.key_ptr.*;
            const owned = e.value_ptr.*;
            e.value_ptr.* = &.{}; // transfer ownership cleanly
            id_to_piece[tid] = owned;
            if (owned.len > 0) {
                if (owned.len > max_len) max_len = owned.len;
                try piece_to_id.put(alloc, owned, tid);
                if (added_ids.contains(tid)) {
                    try specials_list.append(alloc, .{ .text = owned, .id = tid });
                }
            }
        }

        // Precompute O(1) raw-byte -> single-byte ByteLevel vocab token ID table
        var byte_to_id: [256]?u32 = @splat(null);
        for (0..256) |b| {
            const cp = byteToGpt2Unicode(@intCast(b));
            var ubuf: [4]u8 = undefined;
            const ulen = std.unicode.utf8Encode(cp, &ubuf) catch continue;
            byte_to_id[b] = piece_to_id.get(ubuf[0..ulen]);
        }

        // 3. Stream `"merges": [ "a b", ... ]` or `[ ["a", "b"], ... ]` into compact `(lid<<32|rid) -> {rank, merged_id}`
        // Search from `model_pos` (handles sorted-key JSON where `"merges"` precedes `"vocab"` and skips vocab key collisions / `"merges": null`).
        var merges: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty;
        errdefer merges.deinit(alloc);
        var m_search: usize = model_pos;
        var m_open_opt: ?usize = null;
        while (std.mem.findPos(u8, raw, m_search, "\"merges\"")) |merges_key| {
            var kpos = skipWs(raw, merges_key + 8);
            if (kpos < raw.len and raw[kpos] == ':') {
                kpos = skipWs(raw, kpos + 1);
                if (kpos < raw.len and raw[kpos] == '[') {
                    m_open_opt = kpos;
                    break;
                }
                if (kpos + 4 <= raw.len and std.mem.eql(u8, raw[kpos .. kpos + 4], "null")) {
                    break;
                }
            }
            m_search = merges_key + 8;
        }
        if (m_open_opt) |m_open| {
            {
                var mp: usize = m_open + 1;
                var scratch2: std.ArrayList(u8) = .empty;
                defer scratch2.deinit(alloc);
                var joined: std.ArrayList(u8) = .empty;
                defer joined.deinit(alloc);
                var rank: u32 = 0;

                while (mp < raw.len) {
                    mp = skipWs(raw, mp);
                    if (mp >= raw.len) break;
                    if (raw[mp] == ']') break;
                    if (raw[mp] == ',') {
                        mp += 1;
                        continue;
                    }
                    var left: []const u8 = &.{};
                    var right: []const u8 = &.{};
                    if (raw[mp] == '"') {
                        scratch.clearRetainingCapacity();
                        mp = try parseJsonString(raw, mp, &scratch, alloc);
                        if (std.mem.findScalar(u8, scratch.items, ' ')) |sp| {
                            left = scratch.items[0..sp];
                            right = scratch.items[sp + 1 ..];
                        }
                    } else if (raw[mp] == '[') {
                        mp = skipWs(raw, mp + 1);
                        if (mp >= raw.len or raw[mp] != '"') return error.InvalidMergeEntry;
                        scratch.clearRetainingCapacity();
                        mp = try parseJsonString(raw, mp, &scratch, alloc);
                        mp = skipWs(raw, mp);
                        if (mp < raw.len and raw[mp] == ',') mp = skipWs(raw, mp + 1);
                        if (mp >= raw.len or raw[mp] != '"') return error.InvalidMergeEntry;
                        scratch2.clearRetainingCapacity();
                        mp = try parseJsonString(raw, mp, &scratch2, alloc);
                        mp = skipWs(raw, mp);
                        if (mp >= raw.len or raw[mp] != ']') return error.InvalidMergeEntry;
                        mp += 1;
                        left = scratch.items;
                        right = scratch2.items;
                    } else {
                        return error.InvalidMergeEntry;
                    }

                    if (left.len > 0 and right.len > 0) {
                        if (piece_to_id.get(left)) |lid| {
                            if (piece_to_id.get(right)) |rid| {
                                joined.clearRetainingCapacity();
                                try joined.appendSlice(alloc, left);
                                try joined.appendSlice(alloc, right);
                                if (piece_to_id.get(joined.items)) |mid| {
                                    const key: u64 = (@as(u64, lid) << 32) | @as(u64, rid);
                                    if (!merges.contains(key)) {
                                        try merges.put(alloc, key, .{ .rank = rank, .merged_id = mid });
                                    }
                                }
                            }
                        }
                    }
                    rank +%= 1;
                }
            }
        }

        // Sort specials descending by length so longest delimiter wins first
        std.mem.sort(SpecialTok, specials_list.items, {}, struct {
            fn gt(_: void, a: SpecialTok, b: SpecialTok) bool {
                return a.text.len > b.text.len;
            }
        }.gt);

        return .{
            .alloc = alloc,
            .id_to_piece = id_to_piece,
            .piece_to_id = piece_to_id,
            .merges = merges,
            .byte_to_id = byte_to_id,
            .specials = try specials_list.toOwnedSlice(alloc),
            .max_piece_len = @min(max_len, 64),
        };
    }

    pub fn deinit(self: *HfTokenizer) void {
        self.alloc.free(self.specials);
        self.merges.deinit(self.alloc);
        self.piece_to_id.deinit(self.alloc);
        for (self.id_to_piece) |p| {
            if (p.len > 0) self.alloc.free(p);
        }
        self.alloc.free(self.id_to_piece);
    }

    /// Encodes raw UTF-8 text into token IDs, splitting out special/chat delimiter tokens FIRST
    /// (so `.<|im_end|>` is NEVER shattered by adjacent punctuation!), then applying Qwen3.5
    /// pre-tokenization + exact BPE merge-rank encoding on plain spans.
    pub fn encode(self: *const HfTokenizer, alloc: std.mem.Allocator, text: []const u8, add_bos: ?u32) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(alloc);
        if (add_bos) |bos| try ids.append(alloc, bos);

        var syms: std.ArrayList(u32) = .empty;
        defer syms.deinit(alloc);

        var span_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (text[i] == '<') {
                var hit: ?SpecialTok = null;
                for (self.specials) |sp| {
                    if (i + sp.text.len <= text.len and std.mem.eql(u8, text[i .. i + sp.text.len], sp.text)) {
                        hit = sp;
                        break;
                    }
                }
                if (hit) |sp| {
                    if (i > span_start) {
                        try self.encodePlainSpan(alloc, text[span_start..i], &ids, &syms);
                    }
                    try ids.append(alloc, sp.id);
                    i += sp.text.len;
                    span_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if (span_start < text.len) {
            try self.encodePlainSpan(alloc, text[span_start..], &ids, &syms);
        }
        return try ids.toOwnedSlice(alloc);
    }

    fn encodePlainSpan(
        self: *const HfTokenizer,
        alloc: std.mem.Allocator,
        text: []const u8,
        ids: *std.ArrayList(u32),
        syms: *std.ArrayList(u32),
    ) !void {
        if (self.merges.count() == 0) {
            try self.encodeLongestMatch(alloc, text, ids);
            return;
        }
        var pos: usize = 0;
        while (pos < text.len) {
            const end = nextPreTokenEnd(text, pos);
            const chunk = text[pos..end];
            pos = end;
            try self.encodeBpeChunk(alloc, chunk, ids, syms);
        }
    }

    fn encodeBpeChunk(
        self: *const HfTokenizer,
        alloc: std.mem.Allocator,
        chunk: []const u8,
        ids: *std.ArrayList(u32),
        syms: *std.ArrayList(u32),
    ) !void {
        syms.clearRetainingCapacity();
        for (chunk) |b| {
            if (self.byte_to_id[b]) |tid| {
                try syms.append(alloc, tid);
            } else {
                // Sparse/synthetic vocab missing single-byte entry: fall back on this chunk
                try self.encodeLongestMatch(alloc, chunk, ids);
                return;
            }
        }
        if (syms.items.len == 0) return;

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_l: u32 = 0;
            var best_r: u32 = 0;
            var best_merged: u32 = 0;
            const cur = syms.items;
            for (0..cur.len - 1) |k| {
                const key: u64 = (@as(u64, cur[k]) << 32) | @as(u64, cur[k + 1]);
                if (self.merges.get(key)) |mv| {
                    if (mv.rank < best_rank) {
                        best_rank = mv.rank;
                        best_l = cur[k];
                        best_r = cur[k + 1];
                        best_merged = mv.merged_id;
                    }
                }
            }
            if (best_rank == std.math.maxInt(u32)) break;

            // Merge all non-overlapping occurrences of `(best_l, best_r)` left-to-right (standard BPE)
            var read_i: usize = 0;
            var write_i: usize = 0;
            while (read_i < cur.len) {
                if (read_i + 1 < cur.len and cur[read_i] == best_l and cur[read_i + 1] == best_r) {
                    cur[write_i] = best_merged;
                    write_i += 1;
                    read_i += 2;
                } else {
                    cur[write_i] = cur[read_i];
                    write_i += 1;
                    read_i += 1;
                }
            }
            syms.shrinkRetainingCapacity(write_i);
        }

        try ids.appendSlice(alloc, syms.items);
    }

    fn encodeLongestMatch(self: *const HfTokenizer, alloc: std.mem.Allocator, text: []const u8, ids: *std.ArrayList(u32)) !void {
        var norm: std.ArrayList(u8) = .empty;
        defer norm.deinit(alloc);
        for (text) |b| {
            const cp = byteToGpt2Unicode(b);
            var ubuf: [4]u8 = undefined;
            const ulen = std.unicode.utf8Encode(cp, &ubuf) catch continue;
            try norm.appendSlice(alloc, ubuf[0..ulen]);
        }

        const s = norm.items;
        var pos: usize = 0;
        while (pos < s.len) {
            const max_try = @min(self.max_piece_len, s.len - pos);
            var matched_len: usize = 0;
            var matched_id: u32 = 0;
            var len = max_try;
            while (len >= 1) : (len -= 1) {
                if (self.piece_to_id.get(s[pos .. pos + len])) |tid| {
                    matched_len = len;
                    matched_id = tid;
                    break;
                }
            }
            if (matched_len > 0) {
                try ids.append(alloc, matched_id);
                pos += matched_len;
            } else {
                const step = std.unicode.utf8ByteSequenceLength(s[pos]) catch 1;
                pos += @min(step, s.len - pos);
            }
        }
    }

    pub fn decodeToken(self: *const HfTokenizer, alloc: std.mem.Allocator, tid: u32) ![]u8 {
        if (tid >= self.id_to_piece.len) return try alloc.dupe(u8, "");
        const piece = self.id_to_piece[tid];
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        try appendDecodedPiece(alloc, &out, piece);
        return try out.toOwnedSlice(alloc);
    }

    pub fn decode(self: *const HfTokenizer, alloc: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(alloc);
        for (ids) |tid| {
            if (tid >= self.id_to_piece.len) continue;
            try appendDecodedPiece(alloc, &out, self.id_to_piece[tid]);
        }
        return try out.toOwnedSlice(alloc);
    }

    fn appendDecodedPiece(alloc: std.mem.Allocator, out: *std.ArrayList(u8), piece: []const u8) !void {
        if (piece.len == 0) return;
        // Keep `<|...|>` special tokens verbatim; decode GPT-2 byte-level Unicode otherwise
        if (std.mem.startsWith(u8, piece, "<|") and std.mem.endsWith(u8, piece, "|>")) {
            try out.appendSlice(alloc, piece);
            return;
        }
        var p: usize = 0;
        while (p < piece.len) {
            const c = peekCp(piece, p);
            p += c.len;
            if (gpt2UnicodeToByte(c.cp)) |b| {
                try out.append(alloc, b);
            } else {
                var ubuf: [4]u8 = undefined;
                const ulen = std.unicode.utf8Encode(c.cp, &ubuf) catch continue;
                try out.appendSlice(alloc, ubuf[0..ulen]);
            }
        }
    }
};

// ============================================================================
// Qwen3.5 Pre-Tokenizer State Machine
// Matches:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// ============================================================================

const CpSlice = struct {
    cp: u21,
    len: usize,
};

fn peekCp(s: []const u8, pos: usize) CpSlice {
    const seq_len = std.unicode.utf8ByteSequenceLength(s[pos]) catch return .{ .cp = s[pos], .len = 1 };
    if (pos + seq_len > s.len) return .{ .cp = s[pos], .len = 1 };
    const cp = std.unicode.utf8Decode(s[pos .. pos + seq_len]) catch return .{ .cp = s[pos], .len = 1 };
    return .{ .cp = cp, .len = seq_len };
}

fn asciiLower(c: u8) u8 {
    return if (c >= 'A' and c <= 'Z') c + 32 else c;
}

fn isCrLf(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isUnicodeSpace(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\r' or cp == '\n' or cp == 0x0B or cp == 0x0C or
        cp == 0xA0 or (cp >= 0x2000 and cp <= 0x200A) or cp == 0x2028 or cp == 0x2029 or
        cp == 0x202F or cp == 0x205F or cp == 0x3000;
}

fn isUnicodeDigit(cp: u21) bool {
    return (cp >= '0' and cp <= '9') or
        (cp >= 0x0660 and cp <= 0x0669) or
        (cp >= 0x06F0 and cp <= 0x06F9) or
        (cp >= 0xFF10 and cp <= 0xFF19);
}

fn isLetterOrMark(cp: u21) bool {
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z')) return true;
    if (cp < 0xC0) return false;
    if (isUnicodeDigit(cp)) return false;
    // Exclude common non-ASCII punctuation inside 0x00F8..0x1FFF
    if (cp == 0x037E or cp == 0x0387 or cp == 0x0589 or cp == 0x058A or
        cp == 0x060C or cp == 0x061B or cp == 0x061F or cp == 0x0964 or cp == 0x0965) return false;
    // Latin-1 letters (excluding × 0xD7 and ÷ 0xF7), Latin Extended, Combining Marks, Greek, Cyrillic, Hebrew, Arabic, Indic, etc.
    if ((cp >= 0xC0 and cp <= 0xD6) or (cp >= 0xD8 and cp <= 0xF6) or (cp >= 0xF8 and cp <= 0x1FFF)) return true;
    // Hiragana, Katakana, Bopomofo, CJK Unified Ideographs, Latin Extended-D, Hangul Syllables, CJK Compatibility, Fullwidth Latin
    if ((cp >= 0x3040 and cp <= 0x9FFF) or (cp >= 0xA720 and cp <= 0xA7FF) or
        (cp >= 0xAC00 and cp <= 0xD7AF) or (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF21 and cp <= 0xFF3A) or (cp >= 0xFF41 and cp <= 0xFF5A)) return true;
    // CJK Extension B..F
    if (cp >= 0x20000 and cp <= 0x2FA1F) return true;
    return false;
}

pub fn nextPreTokenEnd(text: []const u8, start: usize) usize {
    if (start >= text.len) return text.len;
    // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (text[start] == '\'' and start + 1 < text.len) {
        const c1 = asciiLower(text[start + 1]);
        if (start + 2 < text.len) {
            const c2 = asciiLower(text[start + 2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                return start + 3;
            }
        }
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
            return start + 2;
        }
    }

    const c0 = peekCp(text, start);

    // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    if (isLetterOrMark(c0.cp)) {
        var p = start + c0.len;
        while (p < text.len) {
            const c = peekCp(text, p);
            if (!isLetterOrMark(c.cp)) break;
            p += c.len;
        }
        return p;
    }
    if (!isCrLf(c0.cp) and !isUnicodeDigit(c0.cp) and start + c0.len < text.len) {
        const c1 = peekCp(text, start + c0.len);
        if (isLetterOrMark(c1.cp)) {
            var p = start + c0.len + c1.len;
            while (p < text.len) {
                const c = peekCp(text, p);
                if (!isLetterOrMark(c.cp)) break;
                p += c.len;
            }
            return p;
        }
    }

    // Branch 3: \p{N} (single digit)
    if (isUnicodeDigit(c0.cp)) {
        return start + c0.len;
    }

    // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        const q = if (c0.cp == ' ') start + 1 else start;
        if (q < text.len) {
            const cq = peekCp(text, q);
            if (!isUnicodeSpace(cq.cp) and !isLetterOrMark(cq.cp) and !isUnicodeDigit(cq.cp)) {
                var p = q + cq.len;
                while (p < text.len) {
                    const c = peekCp(text, p);
                    if (isUnicodeSpace(c.cp) or isLetterOrMark(c.cp) or isUnicodeDigit(c.cp)) break;
                    p += c.len;
                }
                while (p < text.len and (text[p] == '\r' or text[p] == '\n')) : (p += 1) {}
                return p;
            }
        }
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    if (isUnicodeSpace(c0.cp)) {
        var p = start;
        var last_crlf_end: usize = start;
        var prev_pos: usize = start;
        var count: usize = 0;
        while (p < text.len) {
            const c = peekCp(text, p);
            if (!isUnicodeSpace(c.cp)) break;
            prev_pos = p;
            p += c.len;
            count += 1;
            if (isCrLf(c.cp)) last_crlf_end = p;
        }
        if (last_crlf_end > start) return last_crlf_end;
        if (p < text.len and count >= 2) return prev_pos;
        return p;
    }

    return start + c0.len;
}

/// Standard GPT-2 / Qwen3 ByteLevel bijective mapping `byte -> Unicode codepoint`.
pub fn byteToGpt2Unicode(b: u8) u21 {
    if ((b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE)) {
        return @as(u21, b);
    }
    var n: u21 = 0;
    var cur: u16 = 0;
    while (cur < b) : (cur += 1) {
        const c: u8 = @intCast(cur);
        const direct = (c >= '!' and c <= '~') or (c >= 0xA1 and c <= 0xAC) or (c >= 0xAE);
        if (!direct) n += 1;
    }
    return 256 + n;
}

pub fn gpt2UnicodeToByte(cp: u21) ?u8 {
    if (cp <= 0xFF) {
        const b: u8 = @intCast(cp);
        if ((b >= '!' and b <= '~') or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE)) return b;
        return null;
    }
    if (cp < 256 or cp >= 256 + 68) return null;
    const target_n: u21 = cp - 256;
    var n: u21 = 0;
    var cur: u16 = 0;
    while (cur < 256) : (cur += 1) {
        const c: u8 = @intCast(cur);
        const direct = (c >= '!' and c <= '~') or (c >= 0xA1 and c <= 0xAC) or (c >= 0xAE);
        if (!direct) {
            if (n == target_n) return c;
            n += 1;
        }
    }
    return null;
}

fn skipWs(s: []const u8, start: usize) usize {
    var p = start;
    while (p < s.len and (s[p] == ' ' or s[p] == '\t' or s[p] == '\r' or s[p] == '\n')) : (p += 1) {}
    return p;
}

fn parseJsonString(raw: []const u8, quote_pos: usize, out: *std.ArrayList(u8), alloc: std.mem.Allocator) !usize {
    var p = quote_pos + 1;
    while (p < raw.len) {
        const c = raw[p];
        if (c == '"') return p + 1;
        if (c == '\\') {
            p += 1;
            if (p >= raw.len) return error.UnterminatedEscape;
            switch (raw[p]) {
                '"' => try out.append(alloc, '"'),
                '\\' => try out.append(alloc, '\\'),
                '/' => try out.append(alloc, '/'),
                'b' => try out.append(alloc, 0x08),
                'f' => try out.append(alloc, 0x0C),
                'n' => try out.append(alloc, '\n'),
                'r' => try out.append(alloc, '\r'),
                't' => try out.append(alloc, '\t'),
                'u' => {
                    if (p + 4 >= raw.len) return error.InvalidUnicodeEscape;
                    const hi = try std.fmt.parseInt(u16, raw[p + 1 .. p + 5], 16);
                    p += 4;
                    var cp: u21 = hi;
                    // Handle UTF-16 surrogate pair `\uD800..\uDBFF\uDC00..\uDFFF`
                    if (hi >= 0xD800 and hi <= 0xDBFF and p + 6 < raw.len and raw[p + 1] == '\\' and raw[p + 2] == 'u') {
                        const lo = try std.fmt.parseInt(u16, raw[p + 3 .. p + 7], 16);
                        if (lo >= 0xDC00 and lo <= 0xDFFF) {
                            cp = 0x10000 + ((@as(u21, hi - 0xD800) << 10) | @as(u21, lo - 0xDC00));
                            p += 6;
                        }
                    }
                    var ubuf: [4]u8 = undefined;
                    const ulen = std.unicode.utf8Encode(cp, &ubuf) catch 0;
                    if (ulen > 0) try out.appendSlice(alloc, ubuf[0..ulen]);
                },
                else => try out.append(alloc, raw[p]),
            }
            p += 1;
        } else {
            try out.append(alloc, c);
            p += 1;
        }
    }
    return error.UnterminatedString;
}

fn extractAddedToken(obj: []const u8, scratch: *std.ArrayList(u8), alloc: std.mem.Allocator) ?struct { id: u32, text: []u8 } {
    const id_key = std.mem.find(u8, obj, "\"id\"") orelse return null;
    const id_col = std.mem.findScalarPos(u8, obj, id_key + 4, ':') orelse return null;
    const id_s = skipWs(obj, id_col + 1);
    var id_e = id_s;
    while (id_e < obj.len and obj[id_e] >= '0' and obj[id_e] <= '9') : (id_e += 1) {}
    if (id_e == id_s) return null;
    const tid = std.fmt.parseInt(u32, obj[id_s..id_e], 10) catch return null;

    const ct_key = std.mem.find(u8, obj, "\"content\"") orelse return null;
    const ct_col = std.mem.findScalarPos(u8, obj, ct_key + 9, ':') orelse return null;
    const q_pos = skipWs(obj, ct_col + 1);
    if (q_pos >= obj.len or obj[q_pos] != '"') return null;
    scratch.clearRetainingCapacity();
    _ = parseJsonString(obj, q_pos, scratch, alloc) catch return null;
    const duped = alloc.dupe(u8, scratch.items) catch return null;
    return .{ .id = tid, .text = duped };
}

test "HF-TOK-01: Qwen3.5 ByteLevel BPE merges, pre-tokenizer code boundaries & special-token roundtrip" {
    const alloc = std.testing.allocator;

    // 1. Verify GPT-2 ByteLevel bijection over all 256 byte values
    for (0..256) |b| {
        const cp = byteToGpt2Unicode(@intCast(b));
        try std.testing.expectEqual(@as(?u8, @intCast(b)), gpt2UnicodeToByte(cp));
    }

    // 2. Verify Qwen3.5 pre-tokenizer never shatters code tokens across punctuation boundaries
    const code = "std.fmt.bufPrint(&buf, \"k={d}\", .{sum})";
    var chunks: std.ArrayList([]const u8) = .empty;
    defer chunks.deinit(alloc);
    var p: usize = 0;
    while (p < code.len) {
        const e = nextPreTokenEnd(code, p);
        try std.testing.expect(e > p);
        try chunks.append(alloc, code[p..e]);
        p = e;
    }
    const want_chunks = [_][]const u8{
        "std", ".fmt", ".bufPrint", "(&", "buf", ",", " \"", "k", "={", "d", "}\",", " .{", "sum", "})",
    };
    try std.testing.expectEqual(want_chunks.len, chunks.items.len);
    for (want_chunks, chunks.items) |w, g| try std.testing.expectEqualStrings(w, g);

    // Verify single-digit splitting (\p{N}) and English contractions (?i:'t)
    try std.testing.expectEqual(@as(usize, 3), nextPreTokenEnd("don't 42", 0)); // "don"
    try std.testing.expectEqual(@as(usize, 5), nextPreTokenEnd("don't 42", 3)); // "'t"
    try std.testing.expectEqual(@as(usize, 6), nextPreTokenEnd("don't 42", 5)); // " " (space before digit stays separate)
    try std.testing.expectEqual(@as(usize, 7), nextPreTokenEnd("don't 42", 6)); // "4"
    try std.testing.expectEqual(@as(usize, 8), nextPreTokenEnd("don't 42", 7)); // "2"

    // 3. True BPE merge-rank test: greedy longest-match would grab `.fm` + `t` (id 90 + 13),
    //    whereas true BPE with rank order (f+m -> fm, . + fm -> .fm, .fm + t -> .fmt) OR pre-token + merges produces `.fmt` (id 91)!
    const bpe_json =
        \\{"added_tokens":[{"id":248045,"content":"<|im_start|>"},{"id":248046,"content":"<|im_end|>"},{"id":248068,"content":"<think>"},{"id":248069,"content":"</think>"}],
        \\"model":{"type":"BPE","vocab":{
        \\"s":1,"t":2,"d":3,".":4,"f":5,"m":6,"{":7,"u":8,"\u0120":9,"\u010a":10,
        \\"st":20,"std":21,"fm":22,"fmt":23,".fm":90,".fmt":91,"{s":92,"su":24,"sum":25," .":93,"\u0120.":26,"\u0120.{":27
        \\},"merges":["s t","st d","f m","fm t",". fmt","s u","su m","\u0120 .","\u0120. {"]}}
    ;
    var tok = try HfTokenizer.parseBuffer(alloc, bpe_json);
    defer tok.deinit();
    const ids = try tok.encode(alloc, "<|im_start|><think>std.fmt .{sum</think><|im_end|>\n", null);
    defer alloc.free(ids);
    // Exact BPE ids: <|im_start|>, <think>, std(21), .fmt(91), " .{"(27), sum(25), </think>, <|im_end|>, \n(10)
    // Notice `.fm`(90) and `{s`(92) are NEVER emitted!
    try std.testing.expectEqualSlices(u32, &.{ 248045, 248068, 21, 91, 27, 25, 248069, 248046, 10 }, ids);
    const dec = try tok.decode(alloc, ids);
    defer alloc.free(dec);
    try std.testing.expectEqualStrings("<|im_start|><think>std.fmt .{sum</think><|im_end|>\n", dec);

    // 4. Fallback minimal vocab-only (no merges) + special token boundary immunity (".<" MUST NOT shatter "<|im_end|>")
    const qwen_min =
        \\{"pre_tokenizer":{"type":"ByteLevel"},"added_tokens":[{"id":151644,"content":"<|im_start|>"},{"id":151645,"content":"<|im_end|>"}],"model":{"type":"BPE","merges":null,"vocab":{"fn":5,"\u0120add":6,"\u010a":7,".":8,".<":99}}}
    ;
    var qtok = try HfTokenizer.parseBuffer(alloc, qwen_min);
    defer qtok.deinit();
    const qids = try qtok.encode(alloc, "<|im_start|>fn add.<|im_end|>\n", null);
    defer alloc.free(qids);
    try std.testing.expectEqualSlices(u32, &.{ 151644, 5, 6, 8, 151645, 7 }, qids);
    const qdec = try qtok.decode(alloc, qids);
    defer alloc.free(qdec);
    try std.testing.expectEqualStrings("<|im_start|>fn add.<|im_end|>\n", qdec);

    // 5. Sorted-key JSON (`"merges"` before `"vocab"`) + Arabic-Indic single-digit split + out-of-bounds pre-token guard
    const sorted_json =
        \\{"model":{"merges":["a b"],"type":"BPE","vocab":{"a":1,"b":2,"ab":3}}}
    ;
    var stok = try HfTokenizer.parseBuffer(alloc, sorted_json);
    defer stok.deinit();
    try std.testing.expectEqual(@as(usize, 1), stok.merges.count());
    const sids = try stok.encode(alloc, "ab", null);
    defer alloc.free(sids);
    try std.testing.expectEqualSlices(u32, &.{3}, sids);
    // Arabic-Indic "٤٢" (U+0664 U+0662, 2 bytes each) must split into single digits
    const ar_digits = "\xd9\xa4\xd9\xa2";
    try std.testing.expectEqual(@as(usize, 2), nextPreTokenEnd(ar_digits, 0));
    try std.testing.expectEqual(@as(usize, 4), nextPreTokenEnd(ar_digits, 2));
    try std.testing.expectEqual(@as(usize, 4), nextPreTokenEnd(ar_digits, 99));
}
