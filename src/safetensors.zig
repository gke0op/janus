const std = @import("std");

/// Supported Hugging Face Safetensors element dtypes.
pub const DType = enum {
    f32,
    bf16,
    f16,
    f8_e4m3,
    f64,
    u8,
    i8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,
    bool_,

    pub fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f8_e4m3, .u8, .i8, .bool_ => 1,
            .bf16, .f16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
            .f32 => "F32",
            .bf16 => "BF16",
            .f16 => "F16",
            .f8_e4m3 => "F8_E4M3",
            .f64 => "F64",
            .u8 => "U8",
            .i8 => "I8",
            .i16 => "I16",
            .u16 => "U16",
            .i32 => "I32",
            .u32 => "U32",
            .i64 => "I64",
            .u64 => "U64",
            .bool_ => "BOOL",
        };
    }
};

pub const MAX_DIMS: usize = 6;

pub const TensorInfo = struct {
    name: []u8, // owned
    dtype: DType,
    ndim: usize,
    shape: [MAX_DIMS]usize = @splat(0),
    data_start: usize, // offset inside shard's raw data section (after 8 + header_len)
    data_end: usize,
    shard_idx: u16 = 0,

    pub fn numel(self: TensorInfo) usize {
        if (self.ndim == 0) return 1;
        var n: usize = 1;
        for (0..self.ndim) |i| n *= self.shape[i];
        return n;
    }

    pub fn byteLen(self: TensorInfo) usize {
        return self.data_end - self.data_start;
    }

    pub fn rows(self: TensorInfo) usize {
        if (self.ndim <= 1) return 1;
        var r: usize = 1;
        for (0..self.ndim - 1) |i| r *= self.shape[i];
        return r;
    }

    pub fn cols(self: TensorInfo) usize {
        if (self.ndim == 0) return 1;
        return self.shape[self.ndim - 1];
    }
};

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub inline fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub const Shard = struct {
    mapped: ?[]align(std.heap.page_size_min) const u8 = null,
    raw: []const u8,
    data_base: usize,
};

/// Zero-copy `PROT_READ` `mmap`-backed Hugging Face `.safetensors` container
/// supporting BOTH single-file `model.safetensors` AND multi-shard
/// `model.safetensors.index.json` checkpoints (`4B`–`30B+` models on 8 GiB M3!).
pub const SafetensorsFile = struct {
    alloc: std.mem.Allocator,
    shards: []Shard,
    tensors: []TensorInfo,

    fn parseHeaderInto(
        alloc: std.mem.Allocator,
        buf: []const u8,
        shard_idx: u16,
        list: *std.ArrayList(TensorInfo),
    ) !usize {
        if (buf.len < 8) return error.InvalidSafetensorsHeader;
        const header_len_u64 = std.mem.readInt(u64, buf[0..8], .little);
        if (header_len_u64 == 0 or header_len_u64 > 64 * 1024 * 1024) return error.InvalidSafetensorsHeader;
        const header_len: usize = @intCast(header_len_u64);
        const data_base = std.math.add(usize, 8, header_len) catch return error.InvalidSafetensorsHeader;
        if (data_base > buf.len) return error.TruncatedSafetensorsHeader;
        const data_len = buf.len - data_base;

        const header_json = buf[8..data_base];
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, header_json, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidSafetensorsHeader;

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidTensorEntry;
            const obj = entry.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse return error.MissingDType;
            if (dtype_val != .string) return error.InvalidDType;
            const dtype = try DType.fromStr(dtype_val.string);

            const shape_val = obj.get("shape") orelse return error.MissingShape;
            if (shape_val != .array) return error.InvalidShape;
            if (shape_val.array.items.len > MAX_DIMS) return error.TooManyTensorDims;
            var shape: [MAX_DIMS]usize = @splat(0);
            var numel_acc: usize = 1;
            for (shape_val.array.items, 0..) |dv, di| {
                if (dv != .integer or dv.integer < 0) return error.InvalidShape;
                const d: usize = @intCast(dv.integer);
                shape[di] = d;
                numel_acc = std.math.mul(usize, numel_acc, d) catch return error.TensorSizeOverflow;
            }

            const off_val = obj.get("data_offsets") orelse return error.MissingOffsets;
            if (off_val != .array or off_val.array.items.len != 2) return error.InvalidOffsets;
            const o0 = off_val.array.items[0];
            const o1 = off_val.array.items[1];
            if (o0 != .integer or o1 != .integer or o0.integer < 0 or o1.integer < o0.integer) {
                return error.InvalidOffsets;
            }
            const d_start: usize = @intCast(o0.integer);
            const d_end: usize = @intCast(o1.integer);
            if (d_end > data_len) return error.TensorOutOfBounds;
            const expected_bytes = std.math.mul(usize, numel_acc, dtype.byteSize()) catch return error.TensorSizeOverflow;
            if (d_end - d_start != expected_bytes) return error.TensorByteLengthMismatch;

            try list.append(alloc, .{
                .name = try alloc.dupe(u8, key),
                .dtype = dtype,
                .ndim = shape_val.array.items.len,
                .shape = shape,
                .data_start = d_start,
                .data_end = d_end,
                .shard_idx = shard_idx,
            });
        }
        return data_base;
    }

    fn sortTensors(list: []TensorInfo) void {
        std.mem.sort(TensorInfo, list, {}, struct {
            fn lessThan(_: void, a: TensorInfo, b: TensorInfo) bool {
                return std.mem.order(u8, a.name, b.name) == .lt;
            }
        }.lessThan);
    }

    fn mmapFile(alloc: std.mem.Allocator, path: []const u8) ![]align(std.heap.page_size_min) const u8 {
        const path_z = try alloc.dupeSentinel(u8, path, 0);
        defer alloc.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);
        const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end_off < 8) return error.InvalidSafetensorsFile;
        const size: usize = @intCast(end_off);
        return try std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    }

    pub fn openMmap(alloc: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const mapped = try mmapFile(alloc, path);
        errdefer std.posix.munmap(mapped);

        var list: std.ArrayList(TensorInfo) = .empty;
        errdefer {
            for (list.items) |t| alloc.free(t.name);
            list.deinit(alloc);
        }
        const data_base = try parseHeaderInto(alloc, mapped, 0, &list);
        sortTensors(list.items);

        const shards = try alloc.alloc(Shard, 1);
        shards[0] = .{ .mapped = mapped, .raw = mapped, .data_base = data_base };
        return .{
            .alloc = alloc,
            .shards = shards,
            .tensors = try list.toOwnedSlice(alloc),
        };
    }

    /// Opens EITHER a sharded checkpoint (`<dir>/model.safetensors.index.json`) OR
    /// a single-file checkpoint (`<dir>/model.safetensors`) seamlessly!
    pub fn openDir(alloc: std.mem.Allocator, dir: []const u8) !SafetensorsFile {
        const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{dir});
        defer alloc.free(idx_path);
        const idx_z = try alloc.dupeSentinel(u8, idx_path, 0);
        defer alloc.free(idx_z);

        const fd = std.c.open(idx_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) {
            const single_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{dir});
            defer alloc.free(single_path);
            return openMmap(alloc, single_path);
        }
        defer _ = std.c.close(fd);

        const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end_off <= 0 or end_off > 64 * 1024 * 1024) return error.InvalidIndexFile;
        const sz: usize = @intCast(end_off);
        _ = std.c.lseek(fd, 0, std.c.SEEK.SET);
        const raw = try alloc.alloc(u8, sz);
        defer alloc.free(raw);
        var got: usize = 0;
        while (got < sz) {
            const rc = std.c.read(fd, raw[got..].ptr, sz - got);
            if (rc <= 0) return error.IndexReadFailed;
            got += @intCast(rc);
        }

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidIndexFile;
        const wm = (parsed.value.object.get("weight_map") orelse return error.MissingWeightMap);
        if (wm != .object) return error.InvalidWeightMap;

        var shard_names: std.ArrayList([]u8) = .empty;
        defer {
            for (shard_names.items) |sn| alloc.free(sn);
            shard_names.deinit(alloc);
        }
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(alloc);

        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) continue;
            const fname = e.value_ptr.string;
            if (!seen.contains(fname)) {
                const dup = try alloc.dupe(u8, fname);
                try seen.put(alloc, dup, {});
                try shard_names.append(alloc, dup);
            }
        }
        if (shard_names.items.len == 0) return error.EmptyWeightMap;
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        var shards = try alloc.alloc(Shard, shard_names.items.len);
        var mapped_cnt: usize = 0;
        var list: std.ArrayList(TensorInfo) = .empty;
        errdefer {
            for (list.items) |t| alloc.free(t.name);
            list.deinit(alloc);
            for (0..mapped_cnt) |si| if (shards[si].mapped) |m| std.posix.munmap(m);
            alloc.free(shards);
        }

        for (shard_names.items, 0..) |sn, si| {
            const spath = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ dir, sn });
            defer alloc.free(spath);
            const m = try mmapFile(alloc, spath);
            shards[si] = .{ .mapped = m, .raw = m, .data_base = 0 };
            mapped_cnt += 1;
            shards[si].data_base = try parseHeaderInto(alloc, m, @intCast(si), &list);
        }
        sortTensors(list.items);

        return .{
            .alloc = alloc,
            .shards = shards,
            .tensors = try list.toOwnedSlice(alloc),
        };
    }

    pub fn parseBuffer(alloc: std.mem.Allocator, buf: []const u8) !SafetensorsFile {
        var list: std.ArrayList(TensorInfo) = .empty;
        errdefer {
            for (list.items) |t| alloc.free(t.name);
            list.deinit(alloc);
        }
        const data_base = try parseHeaderInto(alloc, buf, 0, &list);
        sortTensors(list.items);

        const shards = try alloc.alloc(Shard, 1);
        shards[0] = .{ .mapped = null, .raw = buf, .data_base = data_base };
        return .{
            .alloc = alloc,
            .shards = shards,
            .tensors = try list.toOwnedSlice(alloc),
        };
    }

    /// Advises macOS VM to drop clean page-cache pages from mmap'd BF16 shards (essential on 8 GiB UMA!).
    pub fn evictPages(self: *const SafetensorsFile) void {
        for (self.shards) |sh| {
            if (sh.mapped) |m| {
                _ = std.c.madvise(@constCast(m.ptr), m.len, std.c.MADV.DONTNEED);
            }
        }
    }

    pub fn deinit(self: *SafetensorsFile) void {
        for (self.tensors) |t| self.alloc.free(t.name);
        self.alloc.free(self.tensors);
        for (self.shards) |sh| {
            if (sh.mapped) |m| std.posix.munmap(m);
        }
        self.alloc.free(self.shards);
    }

    /// O(log N) binary search over sorted tensor catalog (crucial for 3,000+ tensor MoE checkpoints!).
    pub fn get(self: *const SafetensorsFile, name: []const u8) ?TensorInfo {
        var lo: usize = 0;
        var hi: usize = self.tensors.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, self.tensors[mid].name, name)) {
                .eq => return self.tensors[mid],
                .lt => lo = mid + 1,
                .gt => hi = mid,
            }
        }
        return null;
    }

    pub fn tensorBytes(self: *const SafetensorsFile, t: TensorInfo) []const u8 {
        const sh = self.shards[t.shard_idx];
        return sh.raw[sh.data_base + t.data_start .. sh.data_base + t.data_end];
    }

    /// Decodes element slice `[elem_start .. elem_start + out.len]` of `t` into FP32 (`F32`/`BF16`/`F16`).
    pub fn decodeSliceF32(self: *const SafetensorsFile, t: TensorInfo, elem_start: usize, out: []f32) !void {
        const total = t.numel();
        if (elem_start + out.len > total) return error.OutOfBounds;
        const bytes = self.tensorBytes(t);
        switch (t.dtype) {
            .f32 => {
                const off = elem_start * 4;
                for (out, 0..) |*dst, i| {
                    const b = bytes[off + i * 4 ..][0..4];
                    dst.* = @bitCast(std.mem.readInt(u32, b, .little));
                }
            },
            .bf16 => {
                const off = elem_start * 2;
                for (out, 0..) |*dst, i| {
                    const bits = std.mem.readInt(u16, bytes[off + i * 2 ..][0..2], .little);
                    dst.* = bf16ToF32(bits);
                }
            },
            .f16 => {
                const off = elem_start * 2;
                for (out, 0..) |*dst, i| {
                    const bits = std.mem.readInt(u16, bytes[off + i * 2 ..][0..2], .little);
                    dst.* = f16ToF32(bits);
                }
            },
            else => return error.UnsupportedFloatDecode,
        }
    }

    pub fn totalParams(self: *const SafetensorsFile) u64 {
        var acc: u64 = 0;
        for (self.tensors) |t| acc += @intCast(t.numel());
        return acc;
    }

    pub fn totalDataBytes(self: *const SafetensorsFile) u64 {
        var acc: u64 = 0;
        for (self.tensors) |t| acc += @intCast(t.byteLen());
        return acc;
    }
};

test "SQ-01: zero-copy safetensors parser (BF16 + F32 + metadata + bounds rejection)" {
    const alloc = std.testing.allocator;

    // Build a real valid safetensors blob in memory:
    //   "a" (BF16, [2, 2]) = [1.0, -2.0, 0.5, 3.0]
    //   "b" (F32,  [2])    = [42.5, -7.25]
    const header =
        \\{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
    ;
    var blob: std.ArrayList(u8) = .empty;
    defer blob.deinit(alloc);
    var hlen_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_b, header.len, .little);
    try blob.appendSlice(alloc, &hlen_b);
    try blob.appendSlice(alloc, header);

    const a_vals = [_]f32{ 1.0, -2.0, 0.5, 3.0 };
    for (a_vals) |v| {
        var b2: [2]u8 = undefined;
        std.mem.writeInt(u16, &b2, f32ToBf16Rne(v), .little);
        try blob.appendSlice(alloc, &b2);
    }
    const b_vals = [_]f32{ 42.5, -7.25 };
    for (b_vals) |v| {
        var b4: [4]u8 = undefined;
        std.mem.writeInt(u32, &b4, @bitCast(v), .little);
        try blob.appendSlice(alloc, &b4);
    }

    var sf = try SafetensorsFile.parseBuffer(alloc, blob.items);
    defer sf.deinit();
    try std.testing.expectEqual(@as(usize, 2), sf.tensors.len);
    try std.testing.expectEqual(@as(u64, 6), sf.totalParams());
    try std.testing.expectEqual(@as(u64, 16), sf.totalDataBytes());

    const ta = sf.get("a").?;
    try std.testing.expectEqual(DType.bf16, ta.dtype);
    try std.testing.expectEqual(@as(usize, 2), ta.rows());
    try std.testing.expectEqual(@as(usize, 2), ta.cols());
    var a_out: [4]f32 = undefined;
    try sf.decodeSliceF32(ta, 0, &a_out);
    for (a_vals, a_out) |exp, got| try std.testing.expectApproxEqAbs(exp, got, 1e-6);

    const tb = sf.get("b").?;
    var b_out: [2]f32 = undefined;
    try sf.decodeSliceF32(tb, 0, &b_out);
    for (b_vals, b_out) |exp, got| try std.testing.expectApproxEqAbs(exp, got, 1e-6);

    // Truncated buffer MUST fail cleanly with TensorOutOfBounds
    try std.testing.expectError(error.TensorOutOfBounds, SafetensorsFile.parseBuffer(alloc, blob.items[0 .. blob.items.len - 2]));
}
