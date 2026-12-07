// ============================================================================
// JANUS // src/engine.zig
//
// Standalone Zig 0.17 + Apple Silicon Metal streaming `.jns` packer and
// Ping-Pong NVMe inference engine for Hybrid Gated DeltaNet + Full Gated
// Attention models (`Qwen3.8-27B` / `Qwen3.5-27B`, 64 layers = 48 GDN + 16 Attn):
//   - Shard-by-shard packer (`init` + `pack-shard` + `pack`) supporting
//     BF16 / F16 / F32 / MLX affine 4-bit (`U32` + `scales` + `biases`) in
//     <32 MiB peak RAM, auto-normalizing HF zero-centered (`1+w`) vs MLX
//     1-centered RMSNorm weights into canonical `.jns` (`JNSQ0001`) packs.
//   - O(1) NVMe embedding row lookup (0 MiB GPU RAM for 248k vocab).
//   - Pinned GPU resident prefix + 2-slot Ping-Pong `F_NOCACHE` 4-thread NVMe
//     streaming overlapped with Metal GPU execution (~2.67 GiB total GPU).
//   - Heavy-Light DFS arbitrary-topology tree speculation (<= 6 recurrent
//     state stack slots for B <= 128) + zero-I/O projected-(qkv, a, b) replay.
//   - Atomic `JNKV0001` system-prompt state snapshots (48L GDN + 48L conv1d +
//     16L active KV cache, SHA-256 + `model_identity_sha`).
// ============================================================================

const std = @import("std");
const mtl = @import("metal.zig");
const st = @import("safetensors.zig");
const sq = @import("codec.zig");
const roster = @import("codec.zig");
pub const tree_spec = @import("tree_spec.zig");

const QWEN35_MSL: []const u8 = @embedFile("janus_metal_msl");

pub const MAGIC: [8]u8 = "JNSQ0001".*;
pub const SNAP_MAGIC: [8]u8 = "JNKV0001".*;
pub const HEADER_SIZE: usize = 4096;
pub const SNAP_HEADER_SIZE: usize = 128;
pub const ALIGN_BYTES: usize = 4096;
pub const INTRA_ALIGN: usize = 64;
pub const MAX_LAYERS: usize = 64;
pub const MAX_PREFILL_BATCH: usize = tree_spec.MAX_PREFILL_BATCH;
pub const VERIFY_LOGITS_VCHUNK: usize = 62080; // mult of 64; 248320 = 4 * 62080 -> <=30.3 MiB at B=128!
pub const LOGITS_TOPK: usize = tree_spec.LOGITS_TOPK;
pub const MAX_NODE_CHILDREN: usize = tree_spec.MAX_NODE_CHILDREN;
pub const MAX_DRAFT_WAVE: usize = tree_spec.MAX_DRAFT_WAVE;
pub const GDN_TREE_STACK_SLOTS: usize = tree_spec.GDN_TREE_STACK_SLOTS;
pub const NodeLogitSummary = tree_spec.NodeLogitSummary;
pub const setAncBit = tree_spec.setAncBit;
pub const orAncMask = tree_spec.orAncMask;
pub const TreeSpec = tree_spec.TreeSpec;
pub const WaveGdnPlan = tree_spec.WaveGdnPlan;
const F_NOCACHE_DARWIN: c_int = 48;

pub const TOK_ENDOFTEXT: u32 = 248044;
pub const TOK_IM_START: u32 = 248045;
pub const TOK_IM_END: u32 = 248046;
pub const TOK_THINK_START: u32 = 248068;
pub const TOK_THINK_END: u32 = 248069;

pub fn alignUpU64(v: u64, a: u64) !u64 {
    const t = std.math.add(u64, v, a - 1) catch return error.HeaderSizeOverflow;
    return t & ~(a - 1);
}

fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    _ = std.c.write(1, s.ptr, s.len);
}

fn errPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    _ = std.c.write(2, s.ptr, s.len);
}

pub fn preadExact(fd: std.c.fd_t, dst: []u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const off_i64: i64 = std.math.cast(i64, file_off + done) orelse return error.OffsetOverflow;
        const rc = std.c.pread(fd, dst[done..].ptr, dst.len - done, off_i64);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.ReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}

pub fn pwriteExact(fd: std.c.fd_t, src: []const u8, file_off: u64) !void {
    var done: usize = 0;
    while (done < src.len) {
        const off_i64: i64 = std.math.cast(i64, file_off + done) orelse return error.OffsetOverflow;
        const rc = std.c.pwrite(fd, src[done..].ptr, src.len - done, off_i64);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.WriteFailed;
        }
        if (rc == 0) return error.WriteFailed;
        done += @intCast(rc);
    }
}

pub fn readRegularFile(alloc: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const pz = try alloc.dupeSentinel(u8, path, 0);
    defer alloc.free(pz);
    const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var st_file: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st_file) != 0 or (st_file.mode & std.c.S.IFMT) != std.c.S.IFREG) return error.NotRegularFile;
    if (st_file.size <= 0 or st_file.size > @as(i64, @intCast(max_bytes))) return error.InvalidFileSize;
    const sz: usize = @intCast(st_file.size);
    const buf = try alloc.alloc(u8, sz);
    errdefer alloc.free(buf);
    try preadExact(fd, buf, 0);
    return buf;
}

// ============================================================================
// Configuration, Codec Validation, and Checked Layout Sizing
// ============================================================================

pub fn validateCodec(c: roster.MatrixCodec) !void {
    switch (c) {
        .bf16, .q8, .q4_had, .q3_had, .q2_had => return,
    }
}

pub fn codecFromU8(raw: u8) !roster.MatrixCodec {
    const c = std.enums.fromInt(roster.MatrixCodec, raw) orelse return error.UnsupportedCodec;
    try validateCodec(c);
    return c;
}

pub fn matrixDataBytesU64(rows: u64, cols: u64, codec: roster.MatrixCodec) !u64 {
    try validateCodec(codec);
    if (cols == 0 or (cols % 32) != 0) return error.InvalidMatrixDim;
    if (codec.usesHadamard() and (cols % 64) != 0) return error.InvalidMatrixDim;
    const n_groups = cols / 32;
    const row_bytes: u64 = switch (codec) {
        .bf16 => std.math.mul(u64, cols, 2) catch return error.HeaderSizeOverflow,
        .q8 => cols,
        .q4_had => cols / 2,
        .q3_had => std.math.mul(u64, n_groups, 12) catch return error.HeaderSizeOverflow,
        .q2_had => std.math.mul(u64, n_groups, 8) catch return error.HeaderSizeOverflow,
    };
    return std.math.mul(u64, rows, row_bytes) catch return error.HeaderSizeOverflow;
}

pub fn matrixScaleBytesU64(rows: u64, cols: u64, codec: roster.MatrixCodec) !u64 {
    try validateCodec(codec);
    if (cols == 0 or (cols % 32) != 0) return error.InvalidMatrixDim;
    if (codec == .bf16) return 0;
    const n_groups = cols / 32;
    const row_bytes = std.math.mul(u64, n_groups, 2) catch return error.HeaderSizeOverflow;
    return std.math.mul(u64, rows, row_bytes) catch return error.HeaderSizeOverflow;
}

pub const Qwen35Config = struct {
    hidden_size: u32 = 5120,
    intermediate_size: u32 = 17408,
    num_layers: u32 = 64,
    vocab_size: u32 = 248320,
    num_q_heads: u32 = 24,
    num_kv_heads: u32 = 4,
    head_dim: u32 = 256,
    rotary_dim: u32 = 64,
    gdn_num_k_heads: u32 = 16,
    gdn_num_v_heads: u32 = 48,
    gdn_head_k_dim: u32 = 128,
    gdn_head_v_dim: u32 = 128,
    gdn_conv_kernel: u32 = 4,
    eos_token_id: u32 = TOK_IM_END,
    eos_token_id_2: u32 = TOK_ENDOFTEXT,
    rms_norm_eps: f32 = 1.0e-6,
    rope_theta: f32 = 10_000_000.0,
    full_attn_mask: u64 = 0x8888_8888_8888_8888, // layers 3,7,11,...,63
    tie_word_embeddings: bool = false,

    pub fn isFullAttn(self: Qwen35Config, l: usize) bool {
        if (l >= MAX_LAYERS) return false;
        return (self.full_attn_mask & (@as(u64, 1) << @intCast(l))) != 0;
    }

    pub fn numAttnLayers(self: Qwen35Config) usize {
        var n: usize = 0;
        for (0..self.num_layers) |l| if (self.isFullAttn(l)) {
            n += 1;
        };
        return n;
    }

    pub fn numGdnLayers(self: Qwen35Config) usize {
        return @as(usize, self.num_layers) - self.numAttnLayers();
    }

    pub fn attnLayerIdx(self: Qwen35Config, l: usize) usize {
        var idx: usize = 0;
        for (0..l) |i| if (self.isFullAttn(i)) {
            idx += 1;
        };
        return idx;
    }

    pub fn gdnLayerIdx(self: Qwen35Config, l: usize) usize {
        var idx: usize = 0;
        for (0..l) |i| if (!self.isFullAttn(i)) {
            idx += 1;
        };
        return idx;
    }

    pub fn qDim(self: Qwen35Config) u64 {
        return @as(u64, self.num_q_heads) * @as(u64, self.head_dim);
    }

    pub fn qGateDim(self: Qwen35Config) u64 {
        return self.qDim() * 2;
    }

    pub fn kvDim(self: Qwen35Config) u64 {
        return @as(u64, self.num_kv_heads) * @as(u64, self.head_dim);
    }

    pub fn gdnKeyDim(self: Qwen35Config) u64 {
        return @as(u64, self.gdn_num_k_heads) * @as(u64, self.gdn_head_k_dim);
    }

    pub fn gdnValDim(self: Qwen35Config) u64 {
        return @as(u64, self.gdn_num_v_heads) * @as(u64, self.gdn_head_v_dim);
    }

    pub fn gdnConvDim(self: Qwen35Config) u64 {
        return self.gdnKeyDim() * 2 + self.gdnValDim();
    }

    pub fn validate(self: Qwen35Config) !void {
        if (self.hidden_size == 0 or (self.hidden_size % 64) != 0) return error.InvalidConfig;
        if (self.intermediate_size == 0 or (self.intermediate_size % 64) != 0) return error.InvalidConfig;
        if (self.num_layers == 0 or self.num_layers > MAX_LAYERS) return error.InvalidConfig;
        if (self.vocab_size == 0) return error.InvalidConfig;

        if (self.num_q_heads == 0 or self.num_kv_heads == 0 or (self.num_q_heads % self.num_kv_heads) != 0) return error.InvalidConfig;
        if (self.head_dim < 32 or self.head_dim > 256 or (self.head_dim % 32) != 0) return error.InvalidConfig;
        if (self.rotary_dim == 0 or self.rotary_dim > self.head_dim or (self.rotary_dim % 2) != 0) return error.InvalidConfig;
        if (self.qDim() == 0 or (self.qDim() % 64) != 0) return error.InvalidConfig;

        if (self.gdn_num_k_heads == 0 or self.gdn_num_v_heads == 0 or (self.gdn_num_v_heads % self.gdn_num_k_heads) != 0) return error.InvalidConfig;
        if (self.gdn_head_k_dim < 32 or self.gdn_head_k_dim > 256 or (self.gdn_head_k_dim % 32) != 0) return error.InvalidConfig;
        if (self.gdn_head_v_dim < 32 or self.gdn_head_v_dim > 256 or (self.gdn_head_v_dim % 32) != 0) return error.InvalidConfig;
        if (self.gdn_conv_kernel != 4) return error.InvalidConfig;
        if (self.gdnValDim() == 0 or (self.gdnValDim() % 64) != 0) return error.InvalidConfig;

        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 1.0) return error.InvalidConfig;

        // Ensure all Metal uint32 dispatch dimensions fit safely
        if (self.qGateDim() > std.math.maxInt(u32)) return error.HeaderSizeOverflow;
        if (self.gdnConvDim() > std.math.maxInt(u32)) return error.HeaderSizeOverflow;
    }

    pub fn loadFromConfigFile(alloc: std.mem.Allocator, cfg_path: []const u8) !Qwen35Config {
        const raw = try readRegularFile(alloc, cfg_path, 4 * 1024 * 1024);
        defer alloc.free(raw);

        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;
        const root = parsed.value.object;
        const tc_val = root.get("text_config") orelse parsed.value;
        if (tc_val != .object) return error.InvalidConfig;
        const tc = tc_val.object;

        const getU32 = struct {
            fn f(o: std.json.ObjectMap, k: []const u8, def: u32) u32 {
                const v = o.get(k) orelse return def;
                return switch (v) {
                    .integer => |iv| if (iv > 0 and iv <= std.math.maxInt(u32)) @intCast(iv) else def,
                    else => def,
                };
            }
        }.f;
        const getF32 = struct {
            fn f(o: std.json.ObjectMap, k: []const u8, def: f32) f32 {
                const v = o.get(k) orelse return def;
                return switch (v) {
                    .float => |fv| @floatCast(fv),
                    .integer => |iv| @floatFromInt(iv),
                    else => def,
                };
            }
        }.f;

        var cfg = Qwen35Config{};
        cfg.hidden_size = getU32(tc, "hidden_size", cfg.hidden_size);
        cfg.intermediate_size = getU32(tc, "intermediate_size", cfg.intermediate_size);
        cfg.num_layers = getU32(tc, "num_hidden_layers", cfg.num_layers);
        cfg.vocab_size = getU32(tc, "vocab_size", cfg.vocab_size);
        cfg.num_q_heads = getU32(tc, "num_attention_heads", cfg.num_q_heads);
        cfg.num_kv_heads = getU32(tc, "num_key_value_heads", cfg.num_kv_heads);
        cfg.head_dim = getU32(tc, "head_dim", cfg.head_dim);
        cfg.gdn_num_k_heads = getU32(tc, "linear_num_key_heads", cfg.gdn_num_k_heads);
        cfg.gdn_num_v_heads = getU32(tc, "linear_num_value_heads", cfg.gdn_num_v_heads);
        cfg.gdn_head_k_dim = getU32(tc, "linear_key_head_dim", cfg.gdn_head_k_dim);
        cfg.gdn_head_v_dim = getU32(tc, "linear_value_head_dim", cfg.gdn_head_v_dim);
        cfg.gdn_conv_kernel = getU32(tc, "linear_conv_kernel_dim", cfg.gdn_conv_kernel);
        cfg.rms_norm_eps = getF32(tc, "rms_norm_eps", cfg.rms_norm_eps);

        var partial_rot: f32 = 0.25;
        if (tc.get("rope_parameters")) |rp| {
            if (rp == .object) {
                cfg.rope_theta = getF32(rp.object, "rope_theta", cfg.rope_theta);
                partial_rot = getF32(rp.object, "partial_rotary_factor", partial_rot);
            }
        } else {
            cfg.rope_theta = getF32(tc, "rope_theta", cfg.rope_theta);
            partial_rot = getF32(tc, "partial_rotary_factor", partial_rot);
        }
        const raw_rdim = @as(f32, @floatFromInt(cfg.head_dim)) * partial_rot;
        if (!std.math.isFinite(raw_rdim) or raw_rdim <= 0.0 or raw_rdim > @as(f32, @floatFromInt(cfg.head_dim))) return error.InvalidConfig;
        cfg.rotary_dim = @intFromFloat(@round(raw_rdim));

        if (root.get("eos_token_id")) |ev| {
            switch (ev) {
                .integer => |iv| if (iv > 0) {
                    cfg.eos_token_id = @intCast(iv);
                },
                .array => |arr| {
                    if (arr.items.len >= 1 and arr.items[0] == .integer and arr.items[0].integer > 0) {
                        cfg.eos_token_id = @intCast(arr.items[0].integer);
                    }
                    if (arr.items.len >= 2 and arr.items[1] == .integer and arr.items[1].integer > 0) {
                        cfg.eos_token_id_2 = @intCast(arr.items[1].integer);
                    }
                },
                else => {},
            }
        } else if (tc.get("eos_token_id")) |ev| {
            if (ev == .integer and ev.integer > 0) cfg.eos_token_id = @intCast(ev.integer);
        }

        cfg.full_attn_mask = 0;
        if (tc.get("layer_types")) |lt| {
            if (lt == .array) {
                for (lt.array.items, 0..) |item, i| {
                    if (i < MAX_LAYERS and item == .string and std.mem.eql(u8, item.string, "full_attention")) {
                        cfg.full_attn_mask |= (@as(u64, 1) << @intCast(i));
                    }
                }
            }
        } else {
            const interval = getU32(tc, "full_attention_interval", 4);
            if (interval == 0) return error.InvalidConfig;
            for (0..@min(@as(usize, cfg.num_layers), MAX_LAYERS)) |i| {
                if ((i + 1) % interval == 0) cfg.full_attn_mask |= (@as(u64, 1) << @intCast(i));
            }
        }

        if (tc.get("tie_word_embeddings")) |tv| {
            if (tv == .bool) cfg.tie_word_embeddings = tv.bool;
        } else if (root.get("tie_word_embeddings")) |tv| {
            if (tv == .bool) cfg.tie_word_embeddings = tv.bool;
        }

        try cfg.validate();
        return cfg;
    }
};

pub const CodecSpec = struct {
    embed: roster.MatrixCodec = .q4_had,
    lm_head: roster.MatrixCodec = .q3_had,
    attn: roster.MatrixCodec = .q3_had,
    gdn_ab: roster.MatrixCodec = .q8,
    mlp: roster.MatrixCodec = .q2_had,

    pub fn fromPreset(name: []const u8) !CodecSpec {
        if (std.mem.eql(u8, name, "q2_attn_q3")) return .{ .embed = .q4_had, .lm_head = .q3_had, .attn = .q3_had, .gdn_ab = .q8, .mlp = .q2_had };
        if (std.mem.eql(u8, name, "q2_had")) return .{ .embed = .q4_had, .lm_head = .q3_had, .attn = .q2_had, .gdn_ab = .q8, .mlp = .q2_had };
        if (std.mem.eql(u8, name, "q3_had")) return .{ .embed = .q4_had, .lm_head = .q3_had, .attn = .q3_had, .gdn_ab = .q8, .mlp = .q3_had };
        if (std.mem.eql(u8, name, "q4_had")) return .{ .embed = .q4_had, .lm_head = .q4_had, .attn = .q4_had, .gdn_ab = .q8, .mlp = .q4_had };
        if (std.mem.eql(u8, name, "q8")) return .{ .embed = .q8, .lm_head = .q8, .attn = .q8, .gdn_ab = .q8, .mlp = .q8 };
        if (std.mem.eql(u8, name, "bf16")) return .{ .embed = .bf16, .lm_head = .bf16, .attn = .bf16, .gdn_ab = .bf16, .mlp = .bf16 };
        return error.InvalidPreset;
    }

    pub fn validate(self: CodecSpec) !void {
        try validateCodec(self.embed);
        try validateCodec(self.lm_head);
        try validateCodec(self.attn);
        try validateCodec(self.gdn_ab);
        try validateCodec(self.mlp);
    }
};

pub const MatSlice = struct {
    data_off: u64 = 0,
    data_len: u64 = 0,
    sc_off: u64 = 0,
    sc_len: u64 = 0,
};

pub fn placeVec(cur: *u64, elems: u64) !u64 {
    const off = try alignUpU64(cur.*, INTRA_ALIGN);
    const bytes = std.math.mul(u64, elems, 4) catch return error.HeaderSizeOverflow;
    cur.* = std.math.add(u64, off, bytes) catch return error.HeaderSizeOverflow;
    return off;
}

pub fn placeMat(cur: *u64, rows: u64, cols: u64, codec: roster.MatrixCodec) !MatSlice {
    const d_off = try alignUpU64(cur.*, INTRA_ALIGN);
    const d_len = try matrixDataBytesU64(rows, cols, codec);
    var end = std.math.add(u64, d_off, d_len) catch return error.HeaderSizeOverflow;
    const s_len = try matrixScaleBytesU64(rows, cols, codec);
    var s_off: u64 = 0;
    if (s_len > 0) {
        s_off = try alignUpU64(end, INTRA_ALIGN);
        end = std.math.add(u64, s_off, s_len) catch return error.HeaderSizeOverflow;
    }
    cur.* = end;
    return .{ .data_off = d_off, .data_len = d_len, .sc_off = s_off, .sc_len = s_len };
}

pub const GdnLayerLayout = struct {
    in_norm_off: u64,
    post_norm_off: u64,
    conv_w_off: u64,
    a_log_off: u64,
    dt_bias_off: u64,
    gdn_norm_off: u64,
    in_proj_qkv: MatSlice,
    in_proj_z: MatSlice,
    in_proj_a: MatSlice,
    in_proj_b: MatSlice,
    out_proj: MatSlice,
    gate_proj: MatSlice,
    up_proj: MatSlice,
    down_proj: MatSlice,
    total_bytes: u64,

    pub fn compute(cfg: Qwen35Config, codecs: CodecSpec) !GdnLayerLayout {
        try cfg.validate();
        try codecs.validate();
        const D: u64 = cfg.hidden_size;
        const F: u64 = cfg.intermediate_size;
        const C: u64 = cfg.gdnConvDim();
        const V: u64 = cfg.gdnValDim();
        const VH: u64 = cfg.gdn_num_v_heads;
        const VD: u64 = cfg.gdn_head_v_dim;
        var cur: u64 = 0;

        const in_norm_off = try placeVec(&cur, D);
        const post_norm_off = try placeVec(&cur, D);
        const conv_w_off = try placeVec(&cur, std.math.mul(u64, C, 4) catch return error.HeaderSizeOverflow);
        const a_log_off = try placeVec(&cur, VH);
        const dt_bias_off = try placeVec(&cur, VH);
        const gdn_norm_off = try placeVec(&cur, VD);

        const in_proj_qkv = try placeMat(&cur, C, D, codecs.attn);
        const in_proj_z = try placeMat(&cur, V, D, codecs.attn);
        const in_proj_a = try placeMat(&cur, VH, D, codecs.gdn_ab);
        const in_proj_b = try placeMat(&cur, VH, D, codecs.gdn_ab);
        const out_proj = try placeMat(&cur, D, V, codecs.attn);
        const gate_proj = try placeMat(&cur, F, D, codecs.mlp);
        const up_proj = try placeMat(&cur, F, D, codecs.mlp);
        const down_proj = try placeMat(&cur, D, F, codecs.mlp);
        const total = try alignUpU64(cur, ALIGN_BYTES);
        if (total > std.math.maxInt(u32)) return error.HeaderSizeOverflow;

        return .{
            .in_norm_off = in_norm_off,
            .post_norm_off = post_norm_off,
            .conv_w_off = conv_w_off,
            .a_log_off = a_log_off,
            .dt_bias_off = dt_bias_off,
            .gdn_norm_off = gdn_norm_off,
            .in_proj_qkv = in_proj_qkv,
            .in_proj_z = in_proj_z,
            .in_proj_a = in_proj_a,
            .in_proj_b = in_proj_b,
            .out_proj = out_proj,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
            .total_bytes = total,
        };
    }
};

pub const AttnLayerLayout = struct {
    in_norm_off: u64,
    post_norm_off: u64,
    q_norm_off: u64,
    k_norm_off: u64,
    q_proj: MatSlice,
    k_proj: MatSlice,
    v_proj: MatSlice,
    o_proj: MatSlice,
    gate_proj: MatSlice,
    up_proj: MatSlice,
    down_proj: MatSlice,
    total_bytes: u64,

    pub fn compute(cfg: Qwen35Config, codecs: CodecSpec) !AttnLayerLayout {
        try cfg.validate();
        try codecs.validate();
        const D: u64 = cfg.hidden_size;
        const F: u64 = cfg.intermediate_size;
        const Q: u64 = cfg.qDim();
        const QG: u64 = cfg.qGateDim();
        const KV: u64 = cfg.kvDim();
        const HD: u64 = cfg.head_dim;
        var cur: u64 = 0;

        const in_norm_off = try placeVec(&cur, D);
        const post_norm_off = try placeVec(&cur, D);
        const q_norm_off = try placeVec(&cur, HD);
        const k_norm_off = try placeVec(&cur, HD);

        const q_proj = try placeMat(&cur, QG, D, codecs.attn);
        const k_proj = try placeMat(&cur, KV, D, codecs.attn);
        const v_proj = try placeMat(&cur, KV, D, codecs.attn);
        const o_proj = try placeMat(&cur, D, Q, codecs.attn);
        const gate_proj = try placeMat(&cur, F, D, codecs.mlp);
        const up_proj = try placeMat(&cur, F, D, codecs.mlp);
        const down_proj = try placeMat(&cur, D, F, codecs.mlp);
        const total = try alignUpU64(cur, ALIGN_BYTES);
        if (total > std.math.maxInt(u32)) return error.HeaderSizeOverflow;

        return .{
            .in_norm_off = in_norm_off,
            .post_norm_off = post_norm_off,
            .q_norm_off = q_norm_off,
            .k_norm_off = k_norm_off,
            .q_proj = q_proj,
            .k_proj = k_proj,
            .v_proj = v_proj,
            .o_proj = o_proj,
            .gate_proj = gate_proj,
            .up_proj = up_proj,
            .down_proj = down_proj,
            .total_bytes = total,
        };
    }
};

// Bit index map inside `Qwen35Header.packed_bits` (128 bytes = 1024 bits):
//   0 = embed_tokens, 1 = final_norm, 2 = lm_head
//   16 + l * 14 + slot_idx (0..13 for GDN, 0..10 for Full Attn)
const BIT_EMBED: usize = 0;
const BIT_FINAL_NORM: usize = 1;
const BIT_LM_HEAD: usize = 2;

fn layerBitIdx(l: usize, slot: usize) usize {
    return 16 + l * 14 + slot;
}

pub const Qwen35Header = struct {
    version: u32 = 1,
    cfg: Qwen35Config = .{},
    codecs: CodecSpec = .{},
    embed: MatSlice = .{},
    final_norm_off: u64 = 0,
    lm_head: MatSlice = .{},
    gdn_layer_bytes: u64 = 0,
    attn_layer_bytes: u64 = 0,
    layer_offsets: [MAX_LAYERS]u64 = @splat(0),
    total_file_bytes: u64 = 0,
    packed_bits: [128]u8 = @splat(0),

    pub fn buildLayout(cfg: Qwen35Config, codecs: CodecSpec) !Qwen35Header {
        try cfg.validate();
        try codecs.validate();
        const gdn_lay = try GdnLayerLayout.compute(cfg, codecs);
        const attn_lay = try AttnLayerLayout.compute(cfg, codecs);

        var cur: u64 = HEADER_SIZE;
        const embed = try placeMat(&cur, cfg.vocab_size, cfg.hidden_size, codecs.embed);
        cur = try alignUpU64(cur, ALIGN_BYTES);
        const final_norm_off = try placeVec(&cur, cfg.hidden_size);
        const lm_head = try placeMat(&cur, cfg.vocab_size, cfg.hidden_size, codecs.lm_head);
        cur = try alignUpU64(cur, ALIGN_BYTES);

        var layer_offsets: [MAX_LAYERS]u64 = @splat(0);
        for (0..cfg.num_layers) |l| {
            layer_offsets[l] = cur;
            const sz = if (cfg.isFullAttn(l)) attn_lay.total_bytes else gdn_lay.total_bytes;
            cur = std.math.add(u64, cur, sz) catch return error.HeaderSizeOverflow;
        }

        return .{
            .version = 1,
            .cfg = cfg,
            .codecs = codecs,
            .embed = embed,
            .final_norm_off = final_norm_off,
            .lm_head = lm_head,
            .gdn_layer_bytes = gdn_lay.total_bytes,
            .attn_layer_bytes = attn_lay.total_bytes,
            .layer_offsets = layer_offsets,
            .total_file_bytes = cur,
            .packed_bits = @splat(0),
        };
    }

    pub fn setPackedBit(self: *Qwen35Header, bit: usize) void {
        if (bit < 1024) self.packed_bits[bit >> 3] |= (@as(u8, 1) << @intCast(bit & 7));
    }

    pub fn hasPackedBit(self: *const Qwen35Header, bit: usize) bool {
        if (bit >= 1024) return false;
        return (self.packed_bits[bit >> 3] & (@as(u8, 1) << @intCast(bit & 7))) != 0;
    }

    pub fn expectedTensorCount(self: *const Qwen35Header) usize {
        var total: usize = 3;
        for (0..self.cfg.num_layers) |l| {
            total += if (self.cfg.isFullAttn(l)) 11 else 14;
        }
        return total;
    }

    pub fn packedTensorCount(self: *const Qwen35Header) usize {
        var n: usize = 0;
        if (self.hasPackedBit(BIT_EMBED)) n += 1;
        if (self.hasPackedBit(BIT_FINAL_NORM)) n += 1;
        if (self.hasPackedBit(BIT_LM_HEAD)) n += 1;
        for (0..self.cfg.num_layers) |l| {
            const slots: usize = if (self.cfg.isFullAttn(l)) 11 else 14;
            for (0..slots) |s| {
                if (self.hasPackedBit(layerBitIdx(l, s))) n += 1;
            }
        }
        return n;
    }

    pub fn isComplete(self: *const Qwen35Header) bool {
        return self.packedTensorCount() == self.expectedTensorCount();
    }

    pub fn layerBytes(self: *const Qwen35Header, l: usize) u64 {
        return if (self.cfg.isFullAttn(l)) self.attn_layer_bytes else self.gdn_layer_bytes;
    }

    pub fn maxLayerBytes(self: *const Qwen35Header) u64 {
        return @max(self.gdn_layer_bytes, self.attn_layer_bytes);
    }

    pub fn effectiveBpw(self: *const Qwen35Header) f64 {
        const D: f64 = @floatFromInt(self.cfg.hidden_size);
        const F: f64 = @floatFromInt(self.cfg.intermediate_size);
        const V: f64 = @floatFromInt(self.cfg.vocab_size);
        const n_attn: f64 = @floatFromInt(self.cfg.numAttnLayers());
        const n_gdn: f64 = @floatFromInt(self.cfg.numGdnLayers());
        const gdn_p: f64 = (@as(f64, @floatFromInt(self.cfg.gdnConvDim())) * D) +
            (@as(f64, @floatFromInt(self.cfg.gdnValDim())) * D * 2.0) +
            (@as(f64, @floatFromInt(self.cfg.gdn_num_v_heads)) * D * 2.0) +
            (3.0 * F * D);
        const attn_p: f64 = (@as(f64, @floatFromInt(self.cfg.qGateDim())) * D) +
            (@as(f64, @floatFromInt(self.cfg.kvDim())) * D * 2.0) +
            (@as(f64, @floatFromInt(self.cfg.qDim())) * D) +
            (3.0 * F * D);
        const total_params = (2.0 * V * D) + n_gdn * gdn_p + n_attn * attn_p;
        if (total_params <= 0.0) return 0.0;
        return (@as(f64, @floatFromInt(self.total_file_bytes)) * 8.0) / total_params;
    }

    pub fn encode(self: *const Qwen35Header, out: *[HEADER_SIZE]u8) void {
        @memset(out, 0);
        var p: usize = 0;
        const wBytes = struct {
            fn f(dst: []u8, pos: *usize, src: []const u8) void {
                @memcpy(dst[pos.* .. pos.* + src.len], src);
                pos.* += src.len;
            }
        }.f;
        const wU32 = struct {
            fn f(dst: []u8, pos: *usize, v: u32) void {
                std.mem.writeInt(u32, dst[pos.*..][0..4], v, .little);
                pos.* += 4;
            }
        }.f;
        const wU64 = struct {
            fn f(dst: []u8, pos: *usize, v: u64) void {
                std.mem.writeInt(u64, dst[pos.*..][0..8], v, .little);
                pos.* += 8;
            }
        }.f;

        wBytes(out, &p, &MAGIC);
        wU32(out, &p, self.version);
        wU32(out, &p, self.cfg.hidden_size);
        wU32(out, &p, self.cfg.intermediate_size);
        wU32(out, &p, self.cfg.num_layers);
        wU32(out, &p, self.cfg.vocab_size);
        wU32(out, &p, self.cfg.num_q_heads);
        wU32(out, &p, self.cfg.num_kv_heads);
        wU32(out, &p, self.cfg.head_dim);
        wU32(out, &p, self.cfg.rotary_dim);
        wU32(out, &p, self.cfg.gdn_num_k_heads);
        wU32(out, &p, self.cfg.gdn_num_v_heads);
        wU32(out, &p, self.cfg.gdn_head_k_dim);
        wU32(out, &p, self.cfg.gdn_head_v_dim);
        wU32(out, &p, self.cfg.gdn_conv_kernel);
        wU32(out, &p, self.cfg.eos_token_id);
        wU32(out, &p, self.cfg.eos_token_id_2);
        wU32(out, &p, @bitCast(self.cfg.rms_norm_eps));
        wU32(out, &p, @bitCast(self.cfg.rope_theta));
        wU64(out, &p, self.cfg.full_attn_mask);

        out[p + 0] = @intFromEnum(self.codecs.embed);
        out[p + 1] = @intFromEnum(self.codecs.lm_head);
        out[p + 2] = @intFromEnum(self.codecs.attn);
        out[p + 3] = @intFromEnum(self.codecs.gdn_ab);
        out[p + 4] = @intFromEnum(self.codecs.mlp);
        out[p + 5] = if (self.cfg.tie_word_embeddings) 1 else 0;
        p += 8;

        wU64(out, &p, self.embed.data_off);
        wU64(out, &p, self.embed.data_len);
        wU64(out, &p, self.embed.sc_off);
        wU64(out, &p, self.embed.sc_len);
        wU64(out, &p, self.final_norm_off);
        wU64(out, &p, self.lm_head.data_off);
        wU64(out, &p, self.lm_head.data_len);
        wU64(out, &p, self.lm_head.sc_off);
        wU64(out, &p, self.lm_head.sc_len);
        wU64(out, &p, self.gdn_layer_bytes);
        wU64(out, &p, self.attn_layer_bytes);
        wU64(out, &p, self.total_file_bytes);
        for (self.layer_offsets) |off| wU64(out, &p, off);
        wBytes(out, &p, &self.packed_bits);
    }

    pub fn decode(raw: *const [HEADER_SIZE]u8) !Qwen35Header {
        if (!std.mem.eql(u8, raw[0..8], &MAGIC)) return error.InvalidPackMagic;
        var p: usize = 8;
        const rU32 = struct {
            fn f(src: []const u8, pos: *usize) u32 {
                const v = std.mem.readInt(u32, src[pos.*..][0..4], .little);
                pos.* += 4;
                return v;
            }
        }.f;
        const rU64 = struct {
            fn f(src: []const u8, pos: *usize) u64 {
                const v = std.mem.readInt(u64, src[pos.*..][0..8], .little);
                pos.* += 8;
                return v;
            }
        }.f;

        const version = rU32(raw, &p);
        if (version != 1) return error.UnsupportedPackVersion;

        var cfg = Qwen35Config{};
        cfg.hidden_size = rU32(raw, &p);
        cfg.intermediate_size = rU32(raw, &p);
        cfg.num_layers = rU32(raw, &p);
        cfg.vocab_size = rU32(raw, &p);
        cfg.num_q_heads = rU32(raw, &p);
        cfg.num_kv_heads = rU32(raw, &p);
        cfg.head_dim = rU32(raw, &p);
        cfg.rotary_dim = rU32(raw, &p);
        cfg.gdn_num_k_heads = rU32(raw, &p);
        cfg.gdn_num_v_heads = rU32(raw, &p);
        cfg.gdn_head_k_dim = rU32(raw, &p);
        cfg.gdn_head_v_dim = rU32(raw, &p);
        cfg.gdn_conv_kernel = rU32(raw, &p);
        cfg.eos_token_id = rU32(raw, &p);
        cfg.eos_token_id_2 = rU32(raw, &p);
        cfg.rms_norm_eps = @bitCast(rU32(raw, &p));
        cfg.rope_theta = @bitCast(rU32(raw, &p));
        cfg.full_attn_mask = rU64(raw, &p);

        const codecs = CodecSpec{
            .embed = try codecFromU8(raw[p + 0]),
            .lm_head = try codecFromU8(raw[p + 1]),
            .attn = try codecFromU8(raw[p + 2]),
            .gdn_ab = try codecFromU8(raw[p + 3]),
            .mlp = try codecFromU8(raw[p + 4]),
        };
        cfg.tie_word_embeddings = (raw[p + 5] != 0);
        p += 8;

        const stored_embed = MatSlice{
            .data_off = rU64(raw, &p),
            .data_len = rU64(raw, &p),
            .sc_off = rU64(raw, &p),
            .sc_len = rU64(raw, &p),
        };
        const stored_fnorm = rU64(raw, &p);
        const stored_lm = MatSlice{
            .data_off = rU64(raw, &p),
            .data_len = rU64(raw, &p),
            .sc_off = rU64(raw, &p),
            .sc_len = rU64(raw, &p),
        };
        const stored_gdn_bytes = rU64(raw, &p);
        const stored_attn_bytes = rU64(raw, &p);
        const stored_total = rU64(raw, &p);
        var stored_layer_offs: [MAX_LAYERS]u64 = undefined;
        for (0..MAX_LAYERS) |i| stored_layer_offs[i] = rU64(raw, &p);
        var packed_bits: [128]u8 = undefined;
        @memcpy(&packed_bits, raw[p .. p + 128]);

        // Recompute canonical layout with checked u64 arithmetic and reject ANY tampering/drift!
        var exp = try buildLayout(cfg, codecs);
        if (stored_embed.data_off != exp.embed.data_off or stored_embed.data_len != exp.embed.data_len or
            stored_embed.sc_off != exp.embed.sc_off or stored_embed.sc_len != exp.embed.sc_len or
            stored_fnorm != exp.final_norm_off or
            stored_lm.data_off != exp.lm_head.data_off or stored_lm.data_len != exp.lm_head.data_len or
            stored_lm.sc_off != exp.lm_head.sc_off or stored_lm.sc_len != exp.lm_head.sc_len or
            stored_gdn_bytes != exp.gdn_layer_bytes or stored_attn_bytes != exp.attn_layer_bytes or
            stored_total != exp.total_file_bytes)
        {
            return error.InvalidPackLayout;
        }
        for (0..cfg.num_layers) |l| {
            if (stored_layer_offs[l] != exp.layer_offsets[l]) return error.InvalidPackLayout;
        }
        exp.packed_bits = packed_bits;
        return exp;
    }
};

// ============================================================================
// Quantized Row Dequantizer (Embed NVMe Lookup + Exact CPU Parity Oracle)
// ============================================================================

pub fn dequantRowF32(
    codec: roster.MatrixCodec,
    cols: usize,
    row_data: []const u8,
    row_scales: []const u8,
    out: []f32,
) !void {
    try validateCodec(codec);
    if (out.len != cols or (cols % 32) != 0) return error.InvalidMatrixDim;
    const n_groups = cols / 32;
    switch (codec) {
        .bf16 => {
            for (0..cols) |c| {
                out[c] = st.bf16ToF32(std.mem.readInt(u16, row_data[c * 2 ..][0..2], .little));
            }
        },
        .q8 => {
            for (0..n_groups) |g| {
                const sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row_scales[g * 2 ..][0..2], .little))));
                for (0..32) |j| {
                    const q: i8 = @bitCast(row_data[g * 32 + j]);
                    out[g * 32 + j] = @as(f32, @floatFromInt(q)) * sc;
                }
            }
        },
        .q4_had => {
            for (0..n_groups) |g| {
                const sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row_scales[g * 2 ..][0..2], .little))));
                for (0..16) |p| {
                    const byte = row_data[g * 16 + p];
                    const n0: i32 = @as(i32, byte & 0xF) - 8;
                    const n1: i32 = @as(i32, byte >> 4) - 8;
                    out[g * 32 + p * 2 + 0] = @as(f32, @floatFromInt(n0)) * sc;
                    out[g * 32 + p * 2 + 1] = @as(f32, @floatFromInt(n1)) * sc;
                }
            }
        },
        .q3_had => {
            for (0..n_groups) |g| {
                const sc: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row_scales[g * 2 ..][0..2], .little))));
                const w = [3]u32{
                    std.mem.readInt(u32, row_data[g * 12 + 0 ..][0..4], .little),
                    std.mem.readInt(u32, row_data[g * 12 + 4 ..][0..4], .little),
                    std.mem.readInt(u32, row_data[g * 12 + 8 ..][0..4], .little),
                };
                const q = roster.unpackQ3Group(w);
                for (0..32) |j| {
                    out[g * 32 + j] = @as(f32, @floatFromInt(@as(i32, q[j]) - 3)) * sc;
                }
            }
        },
        .q2_had => {
            for (0..n_groups) |g| {
                const hs: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row_scales[g * 2 ..][0..2], .little))));
                const w = [2]u32{
                    std.mem.readInt(u32, row_data[g * 8 + 0 ..][0..4], .little),
                    std.mem.readInt(u32, row_data[g * 8 + 4 ..][0..4], .little),
                };
                const q = roster.unpackQ2Group(w);
                for (0..32) |j| {
                    out[g * 32 + j] = @as(f32, @floatFromInt(@as(i32, q[j]) * 2 - 3)) * hs;
                }
            }
        },
    }
    if (codec.usesHadamard()) {
        var b: usize = 0;
        while (b < cols) : (b += 64) {
            sq.fwhtInPlace(64, out[b..][0..64]);
        }
    }
}

// ============================================================================
// Universal Shard-Streaming Packer (BF16 / F16 / F32 / MLX Affine 4-bit)
// ============================================================================

pub const ResolvedMatrix = struct {
    weight: st.TensorInfo,
    mlx_scales: ?st.TensorInfo = null,
    mlx_biases: ?st.TensorInfo = null,
    rows: usize,
    cols: usize,
    group_size: usize = 0,
};

fn readScalarFromBytes(bytes: []const u8, dtype: st.DType, idx: usize) !f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little)),
        .bf16 => st.bf16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
        .f16 => st.f16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
        else => error.UnsupportedDType,
    };
}

fn decodeMatrixRow(sf: *const st.SafetensorsFile, rm: ResolvedMatrix, row: usize, out: []f32) !void {
    if (out.len != rm.cols) return error.InvalidMatrixDim;
    if (rm.weight.dtype == .u32) {
        const sc_ti = rm.mlx_scales orelse return error.MissingMlxScales;
        const bi_ti = rm.mlx_biases orelse return error.MissingMlxBiases;
        const w_bytes = sf.tensorBytes(rm.weight);
        const sc_bytes = sf.tensorBytes(sc_ti);
        const bi_bytes = sf.tensorBytes(bi_ti);
        const words_per_row = rm.cols / 8;
        const groups_per_row = rm.cols / rm.group_size;
        const w_row_off = row * words_per_row * 4;
        const g_row_base = row * groups_per_row;
        for (0..groups_per_row) |g| {
            const sc = try readScalarFromBytes(sc_bytes, sc_ti.dtype, g_row_base + g);
            const bi = try readScalarFromBytes(bi_bytes, bi_ti.dtype, g_row_base + g);
            if (!std.math.isFinite(sc) or !std.math.isFinite(bi)) return error.NonFiniteWeight;
            const c0 = g * rm.group_size;
            const w0 = c0 / 8;
            const n_words = rm.group_size / 8;
            for (0..n_words) |wi| {
                const word = std.mem.readInt(u32, w_bytes[w_row_off + (w0 + wi) * 4 ..][0..4], .little);
                const base = c0 + wi * 8;
                inline for (0..8) |j| {
                    const nib: u32 = (word >> @intCast(j * 4)) & 0xF;
                    out[base + j] = @as(f32, @floatFromInt(nib)) * sc + bi;
                }
            }
        }
        return;
    }
    try sf.decodeSliceF32(rm.weight, row * rm.cols, out);
    for (out) |v| if (!std.math.isFinite(v)) return error.NonFiniteWeight;
}

pub fn findTensorAnyPrefix(sf: *const st.SafetensorsFile, suffix: []const u8) ?struct { ti: st.TensorInfo, key: []const u8 } {
    const prefixes = [_][]const u8{
        "language_model.model.",
        "model.language_model.",
        "model.",
        "language_model.",
        "",
    };
    var buf: [256]u8 = undefined;
    for (prefixes) |pfx| {
        const name = std.fmt.bufPrint(&buf, "{s}{s}", .{ pfx, suffix }) catch continue;
        if (sf.get(name)) |ti| return .{ .ti = ti, .key = ti.name };
    }
    return null;
}

pub fn resolveMatrixInShard(sf: *const st.SafetensorsFile, base_suffix: []const u8, exp_rows: usize, exp_cols: usize) !?ResolvedMatrix {
    var w_buf: [256]u8 = undefined;
    const w_sfx = try std.fmt.bufPrint(&w_buf, "{s}.weight", .{base_suffix});
    const found = findTensorAnyPrefix(sf, w_sfx) orelse return null;
    const ti = found.ti;

    if (ti.dtype == .u32) {
        // MLX Affine 4-bit: shape [rows, cols/8], sibling .scales & .biases [rows, cols/group_size]
        if (ti.ndim != 2 or ti.shape[0] != exp_rows or ti.shape[1] * 8 != exp_cols) return error.TensorShapeMismatch;
        const pfx_len = ti.name.len - ".weight".len;
        const base_full = ti.name[0..pfx_len];
        var sc_buf: [256]u8 = undefined;
        var bi_buf: [256]u8 = undefined;
        const sc_ti = sf.get(try std.fmt.bufPrint(&sc_buf, "{s}.scales", .{base_full})) orelse return error.MissingMlxScales;
        const bi_ti = sf.get(try std.fmt.bufPrint(&bi_buf, "{s}.biases", .{base_full})) orelse return error.MissingMlxBiases;
        if (sc_ti.ndim != 2 or sc_ti.shape[0] != exp_rows or sc_ti.shape[1] == 0) return error.TensorShapeMismatch;
        if (bi_ti.ndim != 2 or bi_ti.shape[0] != exp_rows or bi_ti.shape[1] != sc_ti.shape[1]) return error.TensorShapeMismatch;
        if ((exp_cols % sc_ti.shape[1]) != 0) return error.TensorShapeMismatch;
        const gs = exp_cols / sc_ti.shape[1];
        if ((gs % 8) != 0) return error.TensorShapeMismatch;
        return .{ .weight = ti, .mlx_scales = sc_ti, .mlx_biases = bi_ti, .rows = exp_rows, .cols = exp_cols, .group_size = gs };
    }

    if (ti.rows() != exp_rows or ti.cols() != exp_cols) return error.TensorShapeMismatch;
    return .{ .weight = ti, .rows = exp_rows, .cols = exp_cols };
}

pub fn shardNeedsNormOffset(sf: *const st.SafetensorsFile) bool {
    var has_mlx_marker = false;
    var has_hf_marker = false;
    for (sf.tensors) |t| {
        const is_conv = std.mem.find(u8, t.name, "conv1d.weight") != null and t.ndim == 3;
        if (t.dtype == .u32 or
            std.mem.endsWith(u8, t.name, ".biases") or
            std.mem.endsWith(u8, t.name, ".scales") or
            std.mem.startsWith(u8, t.name, "language_model.model.") or
            (is_conv and t.shape[2] == 1))
        {
            has_mlx_marker = true;
        }
        if ((is_conv and t.shape[2] != 1) or
            std.mem.startsWith(u8, t.name, "model.language_model.") or
            std.mem.startsWith(u8, t.name, "model.layers.") or
            std.mem.startsWith(u8, t.name, "model.norm.") or
            std.mem.startsWith(u8, t.name, "model.embed_tokens.") or
            std.mem.find(u8, t.name, "mtp.") != null)
        {
            has_hf_marker = true;
        }
    }
    if (has_mlx_marker) return false;
    return has_hf_marker;
}

pub fn packVectorToFd(
    alloc: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    ti: st.TensorInfo,
    exp_len: usize,
    add_one: bool,
    fd: std.c.fd_t,
    file_off: u64,
) !void {
    if (ti.numel() != exp_len) return error.TensorShapeMismatch;
    const vals = try alloc.alloc(f32, exp_len);
    defer alloc.free(vals);
    try sf.decodeSliceF32(ti, 0, vals);
    for (vals) |*v| {
        if (!std.math.isFinite(v.*)) return error.NonFiniteWeight;
        if (add_one) v.* += 1.0;
    }
    try pwriteExact(fd, std.mem.sliceAsBytes(vals), file_off);
}

pub fn packMatrixToFd(
    alloc: std.mem.Allocator,
    sf: *const st.SafetensorsFile,
    rm: ResolvedMatrix,
    codec: roster.MatrixCodec,
    fd: std.c.fd_t,
    base_off: u64,
    ms: MatSlice,
) !void {
    const rows = rm.rows;
    const cols = rm.cols;
    const row_data_b: usize = @intCast(try matrixDataBytesU64(1, cols, codec));
    const row_sc_b: usize = @intCast(try matrixScaleBytesU64(1, cols, codec));

    // Chunked rows keep peak RAM < 32 MiB even for 248320 x 5120 embed/lm_head on 8 GiB M3!
    const CHUNK_ROWS: usize = 4096;
    const chunk_cap = @min(rows, CHUNK_ROWS);
    const data_buf = try alloc.alignedAlloc(u8, .fromByteUnits(64), chunk_cap * row_data_b);
    defer alloc.free(data_buf);
    const sc_buf = try alloc.alignedAlloc(u8, .fromByteUnits(64), @max(chunk_cap * row_sc_b, 64));
    defer alloc.free(sc_buf);

    const N_W: usize = 4;
    const scratch = try alloc.alloc(f32, N_W * cols);
    defer alloc.free(scratch);

    const Worker = struct {
        fn run(
            sf_p: *const st.SafetensorsFile,
            rm_v: ResolvedMatrix,
            c_v: roster.MatrixCodec,
            base_r: usize,
            loc_r0: usize,
            loc_r1: usize,
            rbuf: []f32,
            db: []u8,
            sb: []u8,
            err_out: *?anyerror,
        ) void {
            for (loc_r0..loc_r1) |lr| {
                decodeMatrixRow(sf_p, rm_v, base_r + lr, rbuf) catch |e| {
                    err_out.* = e;
                    return;
                };
                roster.uploadQuantizedRow(c_v, lr, rm_v.cols, rbuf, db, sb);
            }
        }
    };

    var r_off: usize = 0;
    while (r_off < rows) {
        const cur_n = @min(chunk_cap, rows - r_off);
        const cur_data = data_buf[0 .. cur_n * row_data_b];
        const cur_sc: []u8 = if (row_sc_b > 0) sc_buf[0 .. cur_n * row_sc_b] else sc_buf[0..0];

        if (cur_n >= 64 and cur_n * cols >= 262_144) {
            var errs: [N_W]?anyerror = @splat(null);
            var threads: [N_W - 1]?std.Thread = @splat(null);
            errdefer for (&threads) |*th| if (th.*) |hdl| hdl.join();
            const per = (cur_n + N_W - 1) / N_W;
            for (1..N_W) |t| {
                const a0 = @min(t * per, cur_n);
                const a1 = @min((t + 1) * per, cur_n);
                if (a0 < a1) {
                    threads[t - 1] = try std.Thread.spawn(.{}, Worker.run, .{
                        sf, rm, codec, r_off, a0, a1, scratch[t * cols .. (t + 1) * cols], cur_data, cur_sc, &errs[t],
                    });
                }
            }
            Worker.run(sf, rm, codec, r_off, 0, @min(per, cur_n), scratch[0..cols], cur_data, cur_sc, &errs[0]);
            for (&threads) |*th| if (th.*) |hdl| hdl.join();
            for (errs) |eo| if (eo) |e| return e;
        } else {
            for (0..cur_n) |lr| {
                try decodeMatrixRow(sf, rm, r_off + lr, scratch[0..cols]);
                roster.uploadQuantizedRow(codec, lr, cols, scratch[0..cols], cur_data, cur_sc);
            }
        }

        try pwriteExact(fd, cur_data, base_off + ms.data_off + @as(u64, r_off) * @as(u64, row_data_b));
        if (row_sc_b > 0) {
            try pwriteExact(fd, cur_sc, base_off + ms.sc_off + @as(u64, r_off) * @as(u64, row_sc_b));
        }
        r_off += cur_n;
    }
}

pub fn initPackFile(alloc: std.mem.Allocator, cfg_path: []const u8, out_path: []const u8, preset_name: []const u8) !Qwen35Header {
    const cfg = try Qwen35Config.loadFromConfigFile(alloc, cfg_path);
    const codecs = try CodecSpec.fromPreset(preset_name);
    const hdr = try Qwen35Header.buildLayout(cfg, codecs);

    const pz = try alloc.dupeSentinel(u8, out_path, 0);
    defer alloc.free(pz);
    const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);

    const sz_i64: i64 = std.math.cast(i64, hdr.total_file_bytes) orelse return error.OffsetOverflow;
    if (std.c.ftruncate(fd, sz_i64) != 0) return error.TruncateFailed;
    var hdr_buf: [HEADER_SIZE]u8 = undefined;
    hdr.encode(&hdr_buf);
    try pwriteExact(fd, &hdr_buf, 0);
    _ = std.c.fsync(fd);
    return hdr;
}

pub const PackShardStats = struct {
    packed_in_shard: usize,
    total_packed: usize,
    expected_total: usize,
    elapsed_s: f64,
    complete: bool,
};

pub fn packShardIntoPack(
    alloc: std.mem.Allocator,
    pack_path: []const u8,
    shard_path: []const u8,
    verbose: bool,
) !PackShardStats {
    const t0 = roster.monotonicNs();
    const spz = try alloc.dupeSentinel(u8, pack_path, 0);
    defer alloc.free(spz);
    const fd = std.c.open(spz.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    var hdr_raw: [HEADER_SIZE]u8 = undefined;
    try preadExact(fd, &hdr_raw, 0);
    var hdr = try Qwen35Header.decode(&hdr_raw);
    const cfg = hdr.cfg;
    const codecs = hdr.codecs;
    const gdn_lay = try GdnLayerLayout.compute(cfg, codecs);
    const attn_lay = try AttnLayerLayout.compute(cfg, codecs);

    var sf = try st.SafetensorsFile.openMmap(alloc, shard_path);
    defer {
        sf.evictPages();
        sf.deinit();
    }
    const add_norm_one = shardNeedsNormOffset(&sf);
    var packed_now: usize = 0;

    // 1. Globals: embed_tokens, final norm, lm_head (with tied-embedding fallback!)
    var embed_rm: ?ResolvedMatrix = null;
    if (try resolveMatrixInShard(&sf, "embed_tokens", cfg.vocab_size, cfg.hidden_size)) |rm| {
        embed_rm = rm;
        if (verbose) outPrint("  [pack] embed_tokens [{d}x{d}] ({s})...\n", .{ rm.rows, rm.cols, codecs.embed.name() });
        try packMatrixToFd(alloc, &sf, rm, codecs.embed, fd, 0, hdr.embed);
        hdr.setPackedBit(BIT_EMBED);
        packed_now += 1;
        sf.evictPages();
    }
    if (findTensorAnyPrefix(&sf, "norm.weight")) |fnorm| {
        // Ensure we did NOT match `linear_attn.norm.weight` (suffix starts with `norm.weight` directly after prefix!)
        if (fnorm.ti.numel() == cfg.hidden_size) {
            try packVectorToFd(alloc, &sf, fnorm.ti, cfg.hidden_size, add_norm_one, fd, hdr.final_norm_off);
            hdr.setPackedBit(BIT_FINAL_NORM);
            packed_now += 1;
        }
    }
    if (try resolveMatrixInShard(&sf, "lm_head", cfg.vocab_size, cfg.hidden_size)) |rm| {
        if (verbose) outPrint("  [pack] lm_head [{d}x{d}] ({s})...\n", .{ rm.rows, rm.cols, codecs.lm_head.name() });
        try packMatrixToFd(alloc, &sf, rm, codecs.lm_head, fd, 0, hdr.lm_head);
        hdr.setPackedBit(BIT_LM_HEAD);
        packed_now += 1;
        sf.evictPages();
    } else if (cfg.tie_word_embeddings and !hdr.hasPackedBit(BIT_LM_HEAD)) {
        if (embed_rm) |rm| {
            if (verbose) outPrint("  [pack] lm_head (tied embed_tokens) [{d}x{d}] ({s})...\n", .{ rm.rows, rm.cols, codecs.lm_head.name() });
            try packMatrixToFd(alloc, &sf, rm, codecs.lm_head, fd, 0, hdr.lm_head);
            hdr.setPackedBit(BIT_LM_HEAD);
            packed_now += 1;
            sf.evictPages();
        }
    }

    // 2. Layers 0 .. num_layers - 1
    var kbuf: [160]u8 = undefined;
    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    for (0..cfg.num_layers) |l| {
        const l_off = hdr.layer_offsets[l];
        var layer_touched = false;

        if (cfg.isFullAttn(l)) {
            const Q: usize = @intCast(cfg.qDim());
            const QG: usize = @intCast(cfg.qGateDim());
            const KV: usize = @intCast(cfg.kvDim());
            const HD: usize = cfg.head_dim;

            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, D, add_norm_one, fd, l_off + attn_lay.in_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 0));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, D, add_norm_one, fd, l_off + attn_lay.post_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 1));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.q_norm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, HD, add_norm_one, fd, l_off + attn_lay.q_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 2));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.self_attn.k_norm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, HD, add_norm_one, fd, l_off + attn_lay.k_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 3));
                packed_now += 1;
                layer_touched = true;
            }
            const mats = [_]struct { sfx: []const u8, r: usize, c: usize, codec: roster.MatrixCodec, ms: MatSlice, bit: usize }{
                .{ .sfx = "self_attn.q_proj", .r = QG, .c = D, .codec = codecs.attn, .ms = attn_lay.q_proj, .bit = 4 },
                .{ .sfx = "self_attn.k_proj", .r = KV, .c = D, .codec = codecs.attn, .ms = attn_lay.k_proj, .bit = 5 },
                .{ .sfx = "self_attn.v_proj", .r = KV, .c = D, .codec = codecs.attn, .ms = attn_lay.v_proj, .bit = 6 },
                .{ .sfx = "self_attn.o_proj", .r = D, .c = Q, .codec = codecs.attn, .ms = attn_lay.o_proj, .bit = 7 },
                .{ .sfx = "mlp.gate_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = attn_lay.gate_proj, .bit = 8 },
                .{ .sfx = "mlp.up_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = attn_lay.up_proj, .bit = 9 },
                .{ .sfx = "mlp.down_proj", .r = D, .c = F, .codec = codecs.mlp, .ms = attn_lay.down_proj, .bit = 10 },
            };
            for (mats) |m| {
                const sub = try std.fmt.bufPrint(&kbuf, "layers.{d}.{s}", .{ l, m.sfx });
                if (try resolveMatrixInShard(&sf, sub, m.r, m.c)) |rm| {
                    try packMatrixToFd(alloc, &sf, rm, m.codec, fd, l_off, m.ms);
                    hdr.setPackedBit(layerBitIdx(l, m.bit));
                    packed_now += 1;
                    layer_touched = true;
                }
            }
        } else {
            const C: usize = @intCast(cfg.gdnConvDim());
            const V: usize = @intCast(cfg.gdnValDim());
            const VH: usize = cfg.gdn_num_v_heads;
            const VD: usize = cfg.gdn_head_v_dim;

            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.input_layernorm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, D, add_norm_one, fd, l_off + gdn_lay.in_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 0));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.post_attention_layernorm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, D, add_norm_one, fd, l_off + gdn_lay.post_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 1));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.linear_attn.conv1d.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, C * 4, false, fd, l_off + gdn_lay.conv_w_off);
                hdr.setPackedBit(layerBitIdx(l, 2));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.linear_attn.A_log", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, VH, false, fd, l_off + gdn_lay.a_log_off);
                hdr.setPackedBit(layerBitIdx(l, 3));
                packed_now += 1;
                layer_touched = true;
            }
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.linear_attn.dt_bias", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, VH, false, fd, l_off + gdn_lay.dt_bias_off);
                hdr.setPackedBit(layerBitIdx(l, 4));
                packed_now += 1;
                layer_touched = true;
            }
            // linear_attn.norm.weight is ALWAYS standard 1-centered (never offset!)
            if (findTensorAnyPrefix(&sf, try std.fmt.bufPrint(&kbuf, "layers.{d}.linear_attn.norm.weight", .{l}))) |t| {
                try packVectorToFd(alloc, &sf, t.ti, VD, false, fd, l_off + gdn_lay.gdn_norm_off);
                hdr.setPackedBit(layerBitIdx(l, 5));
                packed_now += 1;
                layer_touched = true;
            }
            const mats = [_]struct { sfx: []const u8, r: usize, c: usize, codec: roster.MatrixCodec, ms: MatSlice, bit: usize }{
                .{ .sfx = "linear_attn.in_proj_qkv", .r = C, .c = D, .codec = codecs.attn, .ms = gdn_lay.in_proj_qkv, .bit = 6 },
                .{ .sfx = "linear_attn.in_proj_z", .r = V, .c = D, .codec = codecs.attn, .ms = gdn_lay.in_proj_z, .bit = 7 },
                .{ .sfx = "linear_attn.in_proj_a", .r = VH, .c = D, .codec = codecs.gdn_ab, .ms = gdn_lay.in_proj_a, .bit = 8 },
                .{ .sfx = "linear_attn.in_proj_b", .r = VH, .c = D, .codec = codecs.gdn_ab, .ms = gdn_lay.in_proj_b, .bit = 9 },
                .{ .sfx = "linear_attn.out_proj", .r = D, .c = V, .codec = codecs.attn, .ms = gdn_lay.out_proj, .bit = 10 },
                .{ .sfx = "mlp.gate_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = gdn_lay.gate_proj, .bit = 11 },
                .{ .sfx = "mlp.up_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = gdn_lay.up_proj, .bit = 12 },
                .{ .sfx = "mlp.down_proj", .r = D, .c = F, .codec = codecs.mlp, .ms = gdn_lay.down_proj, .bit = 13 },
            };
            for (mats) |m| {
                const sub = try std.fmt.bufPrint(&kbuf, "layers.{d}.{s}", .{ l, m.sfx });
                if (try resolveMatrixInShard(&sf, sub, m.r, m.c)) |rm| {
                    try packMatrixToFd(alloc, &sf, rm, m.codec, fd, l_off, m.ms);
                    hdr.setPackedBit(layerBitIdx(l, m.bit));
                    packed_now += 1;
                    layer_touched = true;
                }
            }
        }
        if (layer_touched) {
            sf.evictPages();
            if (verbose) outPrint("  [pack] layer {d}/{d} ({s}) done\n", .{ l + 1, cfg.num_layers, if (cfg.isFullAttn(l)) "attn" else "gdn" });
        }
    }

    hdr.encode(&hdr_raw);
    try pwriteExact(fd, &hdr_raw, 0);
    _ = std.c.fsync(fd);

    const elapsed_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9;
    const total_p = hdr.packedTensorCount();
    const exp_t = hdr.expectedTensorCount();
    return .{
        .packed_in_shard = packed_now,
        .total_packed = total_p,
        .expected_total = exp_t,
        .elapsed_s = elapsed_s,
        .complete = (total_p == exp_t),
    };
}

pub fn packDirToPack(
    alloc: std.mem.Allocator,
    model_dir: []const u8,
    out_path: []const u8,
    preset_name: []const u8,
    verbose: bool,
) !PackShardStats {
    const cfg_path = try std.fmt.allocPrint(alloc, "{s}/config.json", .{model_dir});
    defer alloc.free(cfg_path);
    _ = try initPackFile(alloc, cfg_path, out_path, preset_name);

    const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{model_dir});
    defer alloc.free(idx_path);
    if (readRegularFile(alloc, idx_path, 32 * 1024 * 1024)) |raw| {
        defer alloc.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidIndexFile;
        const wm = parsed.value.object.get("weight_map") orelse return error.MissingWeightMap;
        if (wm != .object) return error.InvalidWeightMap;
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(alloc);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(alloc);
        var it = wm.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* == .string and !seen.contains(e.value_ptr.string)) {
                try seen.put(alloc, e.value_ptr.string, {});
                try names.append(alloc, e.value_ptr.string);
            }
        }
        std.mem.sort([]const u8, names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        var last = PackShardStats{ .packed_in_shard = 0, .total_packed = 0, .expected_total = 0, .elapsed_s = 0.0, .complete = false };
        var tot_s: f64 = 0.0;
        var tot_in: usize = 0;
        for (names.items) |sn| {
            const sp = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ model_dir, sn });
            defer alloc.free(sp);
            last = try packShardIntoPack(alloc, out_path, sp, verbose);
            tot_s += last.elapsed_s;
            tot_in += last.packed_in_shard;
        }
        last.elapsed_s = tot_s;
        last.packed_in_shard = tot_in;
        return last;
    } else |_| {
        const single = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{model_dir});
        defer alloc.free(single);
        return try packShardIntoPack(alloc, out_path, single, verbose);
    }
}

// ============================================================================
// Persistent 4-Thread Parallel `F_NOCACHE` NVMe Layer Prefetcher
// ============================================================================

const LayerPrefetcher = struct {
    const N_IO: usize = 4;
    alloc: std.mem.Allocator,
    fd: std.c.fd_t,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cv_work: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    cv_done: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    gen: u64 = 0,
    remaining: usize = 0,
    quit: bool = false,
    job_off: u64 = 0,
    job_dst: []u8 = &.{},
    job_off2: u64 = 0,
    job_dst2: []u8 = &.{},
    job_err: ?anyerror = null,
    threads: [N_IO]std.Thread = undefined,

    fn create(alloc: std.mem.Allocator, fd: std.c.fd_t) !*LayerPrefetcher {
        const p = try alloc.create(LayerPrefetcher);
        errdefer alloc.destroy(p);
        p.* = .{ .alloc = alloc, .fd = fd };
        var spawned: usize = 0;
        errdefer {
            _ = std.c.pthread_mutex_lock(&p.mu);
            p.quit = true;
            p.gen += 1;
            _ = std.c.pthread_cond_broadcast(&p.cv_work);
            _ = std.c.pthread_mutex_unlock(&p.mu);
            for (0..spawned) |i| p.threads[i].join();
        }
        for (0..N_IO) |i| {
            p.threads[i] = try std.Thread.spawn(.{}, workerMain, .{ p, i });
            spawned += 1;
        }
        return p;
    }

    fn destroy(self: *LayerPrefetcher) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.quit = true;
        self.gen += 1;
        _ = std.c.pthread_cond_broadcast(&self.cv_work);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        for (&self.threads) |*th| th.join();
        self.alloc.destroy(self);
    }

    fn workerMain(self: *LayerPrefetcher, tid: usize) void {
        var seen_gen: u64 = 0;
        while (true) {
            _ = std.c.pthread_mutex_lock(&self.mu);
            while (self.gen == seen_gen and !self.quit) {
                _ = std.c.pthread_cond_wait(&self.cv_work, &self.mu);
            }
            if (self.quit) {
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return;
            }
            seen_gen = self.gen;
            const file_off = self.job_off;
            const dst = self.job_dst;
            const file_off2 = self.job_off2;
            const dst2 = self.job_dst2;
            _ = std.c.pthread_mutex_unlock(&self.mu);

            var local_err: ?anyerror = null;
            if (dst.len > 0) {
                const n_pages = (dst.len + ALIGN_BYTES - 1) / ALIGN_BYTES;
                const p_chunk = (n_pages + N_IO - 1) / N_IO;
                const c0 = @min(tid * p_chunk * ALIGN_BYTES, dst.len);
                const c1 = @min((tid + 1) * p_chunk * ALIGN_BYTES, dst.len);
                if (c0 < c1) {
                    preadExact(self.fd, dst[c0..c1], file_off + c0) catch |e| {
                        local_err = e;
                    };
                }
            }
            if (local_err == null and dst2.len > 0) {
                const n_pages2 = (dst2.len + ALIGN_BYTES - 1) / ALIGN_BYTES;
                const p_chunk2 = (n_pages2 + N_IO - 1) / N_IO;
                const d0 = @min(tid * p_chunk2 * ALIGN_BYTES, dst2.len);
                const d1 = @min((tid + 1) * p_chunk2 * ALIGN_BYTES, dst2.len);
                if (d0 < d1) {
                    preadExact(self.fd, dst2[d0..d1], file_off2 + d0) catch |e| {
                        local_err = e;
                    };
                }
            }

            _ = std.c.pthread_mutex_lock(&self.mu);
            if (local_err != null and self.job_err == null) self.job_err = local_err;
            self.remaining -= 1;
            if (self.remaining == 0) _ = std.c.pthread_cond_signal(&self.cv_done);
            _ = std.c.pthread_mutex_unlock(&self.mu);
        }
    }

    fn start(self: *LayerPrefetcher, file_off: u64, dst: []u8) void {
        self.startDual(file_off, dst, 0, &.{});
    }

    fn startDual(self: *LayerPrefetcher, file_off: u64, dst: []u8, file_off2: u64, dst2: []u8) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        while (self.remaining > 0) {
            _ = std.c.pthread_cond_wait(&self.cv_done, &self.mu);
        }
        self.job_off = file_off;
        self.job_dst = dst;
        self.job_off2 = file_off2;
        self.job_dst2 = dst2;
        self.job_err = null;
        self.remaining = N_IO;
        self.gen += 1;
        _ = std.c.pthread_cond_broadcast(&self.cv_work);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    fn wait(self: *LayerPrefetcher) !void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        while (self.remaining > 0) {
            _ = std.c.pthread_cond_wait(&self.cv_done, &self.mu);
        }
        const err = self.job_err;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (err) |e| return e;
    }
};

// ============================================================================
// Metal 4.0 Ping-Pong NVMe Streaming + Resident Hybrid Qwen3.5 Engine
// ============================================================================

pub const PrefixSnapResult = struct {
    hit: bool = false,
    tokens: usize = 0,
    bytes: usize = 0,
    elapsed_s: f64 = 0.0,
};

pub const SpecVerifyBufs = struct {
    max_b: usize,
    with_logits: bool,
    logits_cap: usize = 0,
    gdn_states_bak: ?mtl.SharedBuffer = null,
    gdn_conv_bak: ?mtl.SharedBuffer = null,
    gdn_branch_root: ?mtl.SharedBuffer = null,
    pinned_conv_w: ?mtl.SharedBuffer = null,
    pinned_a_log: ?mtl.SharedBuffer = null,
    pinned_dt_bias: ?mtl.SharedBuffer = null,
    verify_qkv: ?mtl.SharedBuffer = null,
    wave_qkv_silu: ?mtl.SharedBuffer = null,
    verify_a: ?mtl.SharedBuffer = null,
    verify_b: ?mtl.SharedBuffer = null,
    verify_logits: ?mtl.SharedBuffer = null,
    verify_child_toks: ?mtl.SharedBuffer = null,
    verify_summary: ?mtl.SharedBuffer = null,
    spec_mib: f64 = 0.0,

    pub fn deinit(self: *SpecVerifyBufs) void {
        if (self.verify_summary) |*b| b.deinit();
        if (self.verify_child_toks) |*b| b.deinit();
        if (self.verify_logits) |*b| b.deinit();
        if (self.verify_b) |*b| b.deinit();
        if (self.verify_a) |*b| b.deinit();
        if (self.wave_qkv_silu) |*b| b.deinit();
        if (self.verify_qkv) |*b| b.deinit();
        if (self.pinned_dt_bias) |*b| b.deinit();
        if (self.pinned_a_log) |*b| b.deinit();
        if (self.pinned_conv_w) |*b| b.deinit();
        if (self.gdn_branch_root) |*b| b.deinit();
        if (self.gdn_conv_bak) |*b| b.deinit();
        if (self.gdn_states_bak) |*b| b.deinit();
    }
};

pub const EngineOpts = struct {
    max_resident: ?usize = null,
    max_batch: usize = MAX_PREFILL_BATCH,
    stream_lm_head: bool = false,
};

pub const Qwen35MetalEngine = struct {
    alloc: std.mem.Allocator,
    fd: std.c.fd_t,
    hdr: Qwen35Header,
    gdn_lay: GdnLayerLayout,
    attn_lay: AttnLayerLayout,
    model_identity_sha: [32]u8,
    max_seq: usize,
    max_batch: usize,
    stream_lm_head: bool,
    lm_chunk_rows: usize,
    cur_pos: usize = 0,

    ctx: mtl.MetalContext,
    lib: mtl.Id,
    p_rmsnorm: mtl.Pipeline,
    p_fwht64: mtl.Pipeline,
    p_swiglu_fwht64: mtl.Pipeline,
    p_resid_add: mtl.Pipeline,
    p_mv_bf16: mtl.Pipeline,
    p_mv_q8: mtl.Pipeline,
    p_mv_q4: mtl.Pipeline,
    p_mv_q3: mtl.Pipeline,
    p_mv_q2: mtl.Pipeline,
    p_mma_bf16: mtl.Pipeline,
    p_mma_q8: mtl.Pipeline,
    p_mma_q4: mtl.Pipeline,
    p_mma_q3: mtl.Pipeline,
    p_mma_q2: mtl.Pipeline,
    p_mma64_bf16: mtl.Pipeline,
    p_mma64_q8: mtl.Pipeline,
    p_mma64_q4: mtl.Pipeline,
    p_mma64_q3: mtl.Pipeline,
    p_mma64_q2: mtl.Pipeline,
    p_gdn_conv: mtl.Pipeline,
    p_gdn_recur: mtl.Pipeline,
    p_attn_qk: mtl.Pipeline,
    p_attn_gqa: mtl.Pipeline,
    p_copy_f32: mtl.Pipeline,
    p_gdn_conv_path: mtl.Pipeline,
    p_gdn_replay: mtl.Pipeline,
    p_gdn_conv_tree: mtl.Pipeline,
    p_gdn_recur_tree: mtl.Pipeline,
    p_gdn_conv_wave: mtl.Pipeline,
    p_gdn_recur_wave: mtl.Pipeline,
    p_attn_qk_tree: mtl.Pipeline,
    p_attn_gqa_tree: mtl.Pipeline,
    p_logits_topk: mtl.Pipeline,
    p_mtp_fuse: mtl.Pipeline,

    // Pinned shared weights (lm_head_data == null when stream_lm_head == true!)
    final_norm_buf: mtl.SharedBuffer,
    lm_head_data: ?mtl.SharedBuffer,
    lm_head_sc: ?mtl.SharedBuffer,

    // Pinned GPU resident layers (0 .. num_resident - 1) + 2 Ping-Pong streaming slots
    resident_layers: []mtl.SharedBuffer,
    num_resident: usize,
    ping_pong: [2]?mtl.SharedBuffer = .{ null, null },
    prefetcher: ?*LayerPrefetcher = null,
    first_layers_prefetched: u8 = 0,

    // Persistent recurrent & KV caches
    gdn_states: ?mtl.SharedBuffer = null, // [n_gdn, VH, KD, VD] f32
    gdn_conv_states: ?mtl.SharedBuffer = null, // [n_gdn, conv_dim, 3] f32
    k_cache: ?mtl.SharedBuffer = null, // [n_attn, max_seq, KVH, HD] f16
    v_cache: ?mtl.SharedBuffer = null, // [n_attn, max_seq, KVH, HD] f16

    // Optional Zero-NVMe speculative verification & GDN state replay buffers
    spec_bufs: ?SpecVerifyBufs = null,

    // Batched activation scratch (sized to `self.max_batch <= MAX_PREFILL_BATCH`)
    x_resid: mtl.SharedBuffer, // [B, D]
    x_norm: mtl.SharedBuffer, // [B, D]
    x_rot: mtl.SharedBuffer, // [B, D]
    delta_buf: mtl.SharedBuffer, // [B, D]
    // GDN scratch
    qkv_raw: mtl.SharedBuffer, // [B, conv_dim]
    qkv_silu: mtl.SharedBuffer, // [B, conv_dim]
    z_buf: mtl.SharedBuffer, // [B, val_dim]
    a_buf: mtl.SharedBuffer, // [B, VH]
    b_buf: mtl.SharedBuffer, // [B, VH]
    gdn_out: mtl.SharedBuffer, // [B, val_dim]
    gdn_out_rot: mtl.SharedBuffer, // [B, val_dim]
    // Full Attn scratch
    qg_raw: mtl.SharedBuffer, // [B, 2*Q]
    k_raw: mtl.SharedBuffer, // [B, KV]
    v_raw: mtl.SharedBuffer, // [B, KV]
    q_buf: mtl.SharedBuffer, // [B, Q]
    agate_buf: mtl.SharedBuffer, // [B, Q]
    attn_out: mtl.SharedBuffer, // [B, Q]
    attn_out_rot: mtl.SharedBuffer, // [B, Q]
    // MLP + Logits scratch
    mlp_gate: mtl.SharedBuffer, // [B, F]
    mlp_up: mtl.SharedBuffer, // [B, F]
    mlp_act: mtl.SharedBuffer, // [B, F]
    logits_buf: mtl.SharedBuffer, // [V]
    embed_row_tmp: []u8,
    embed_sc_tmp: []u8,
    embed_cache_toks: []u32,
    embed_cache_data: []u8,
    embed_cache_sc: []u8,

    // Telemetry
    load_s: f64 = 0.0,
    fixed_mib: f64 = 0.0,
    resident_mib: f64 = 0.0,
    state_mib: f64 = 0.0,
    bytes_read: u64 = 0,
    io_ns: u64 = 0,
    gpu_ns: u64 = 0,
    rollback_ns: u64 = 0,

    pub fn open(alloc: std.mem.Allocator, pack_path: []const u8, gpu_budget_mib: usize, max_seq: usize) !Qwen35MetalEngine {
        return openWithOpts(alloc, pack_path, gpu_budget_mib, max_seq, .{});
    }

    pub fn openWithResidentLimit(
        alloc: std.mem.Allocator,
        pack_path: []const u8,
        gpu_budget_mib: usize,
        max_seq: usize,
        max_resident_opt: ?usize,
    ) !Qwen35MetalEngine {
        return openWithOpts(alloc, pack_path, gpu_budget_mib, max_seq, .{ .max_resident = max_resident_opt });
    }

    pub fn openWithOpts(
        alloc: std.mem.Allocator,
        pack_path: []const u8,
        gpu_budget_mib: usize,
        max_seq: usize,
        opts: EngineOpts,
    ) !Qwen35MetalEngine {
        const t0 = roster.monotonicNs();
        if (max_seq == 0 or max_seq > 32768) return error.InvalidMaxSeq;
        const BMAX: usize = @max(@as(usize, 1), @min(opts.max_batch, MAX_PREFILL_BATCH));

        const pz = try alloc.dupeSentinel(u8, pack_path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        errdefer _ = std.c.close(fd);

        var st_file: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_file) != 0 or (st_file.mode & std.c.S.IFMT) != std.c.S.IFREG) return error.NotRegularFile;
        if (st_file.size < HEADER_SIZE) return error.TruncatedPackFile;
        const file_size: u64 = @intCast(st_file.size);
        _ = std.c.fcntl(fd, F_NOCACHE_DARWIN, @as(c_int, 1));

        var hdr_raw: [HEADER_SIZE]u8 = undefined;
        try preadExact(fd, &hdr_raw, 0);
        const hdr = try Qwen35Header.decode(&hdr_raw);
        if (file_size < hdr.total_file_bytes) return error.TruncatedPackFile;
        if (!hdr.isComplete()) return error.IncompletePackFile;

        var id_h = std.crypto.hash.sha2.Sha256.init(.{});
        id_h.update(&hdr_raw);
        var sz_b: [8]u8 = undefined;
        std.mem.writeInt(u64, &sz_b, file_size, .little);
        id_h.update(&sz_b);
        var model_id_sha: [32]u8 = undefined;
        id_h.final(&model_id_sha);

        const cfg = hdr.cfg;
        const gdn_lay = try GdnLayerLayout.compute(cfg, hdr.codecs);
        const attn_lay = try AttnLayerLayout.compute(cfg, hdr.codecs);

        var ctx = try mtl.MetalContext.initDefault();
        errdefer ctx.deinit();
        const msl_z = try alloc.dupeSentinel(u8, QWEN35_MSL, 0);
        defer alloc.free(msl_z);
        const lib = try ctx.compileLibrary(msl_z, mtl.MSL_3_1, null);
        errdefer mtl.release(lib);

        var p_rmsnorm = try ctx.createPipeline(lib, "k_q35_rmsnorm");
        errdefer p_rmsnorm.deinit();
        var p_fwht64 = try ctx.createPipeline(lib, "k_q35_fwht64");
        errdefer p_fwht64.deinit();
        var p_swiglu_fwht64 = try ctx.createPipeline(lib, "k_q35_swiglu_fwht64");
        errdefer p_swiglu_fwht64.deinit();
        var p_resid_add = try ctx.createPipeline(lib, "k_q35_resid_add");
        errdefer p_resid_add.deinit();
        var p_mv_bf16 = try ctx.createPipeline(lib, "k_q35_matvec_bf16");
        errdefer p_mv_bf16.deinit();
        var p_mv_q8 = try ctx.createPipeline(lib, "k_q35_matvec_q8");
        errdefer p_mv_q8.deinit();
        var p_mv_q4 = try ctx.createPipeline(lib, "k_q35_matvec_q4");
        errdefer p_mv_q4.deinit();
        var p_mv_q3 = try ctx.createPipeline(lib, "k_q35_matvec_q3");
        errdefer p_mv_q3.deinit();
        var p_mv_q2 = try ctx.createPipeline(lib, "k_q35_matvec_q2");
        errdefer p_mv_q2.deinit();
        var p_mma_bf16 = try ctx.createPipeline(lib, "k_q35_gemm_mma_bf16");
        errdefer p_mma_bf16.deinit();
        var p_mma_q8 = try ctx.createPipeline(lib, "k_q35_gemm_mma_q8");
        errdefer p_mma_q8.deinit();
        var p_mma_q4 = try ctx.createPipeline(lib, "k_q35_gemm_mma_q4");
        errdefer p_mma_q4.deinit();
        var p_mma_q3 = try ctx.createPipeline(lib, "k_q35_gemm_mma_q3");
        errdefer p_mma_q3.deinit();
        var p_mma_q2 = try ctx.createPipeline(lib, "k_q35_gemm_mma_q2");
        errdefer p_mma_q2.deinit();
        var p_mma64_bf16 = try ctx.createPipeline(lib, "k_q35_gemm_mma64_bf16");
        errdefer p_mma64_bf16.deinit();
        var p_mma64_q8 = try ctx.createPipeline(lib, "k_q35_gemm_mma64_q8");
        errdefer p_mma64_q8.deinit();
        var p_mma64_q4 = try ctx.createPipeline(lib, "k_q35_gemm_mma64_q4");
        errdefer p_mma64_q4.deinit();
        var p_mma64_q3 = try ctx.createPipeline(lib, "k_q35_gemm_mma64_q3");
        errdefer p_mma64_q3.deinit();
        var p_mma64_q2 = try ctx.createPipeline(lib, "k_q35_gemm_mma64_q2");
        errdefer p_mma64_q2.deinit();
        var p_gdn_conv = try ctx.createPipeline(lib, "k_q35_gdn_conv1d_silu");
        errdefer p_gdn_conv.deinit();
        var p_gdn_recur = try ctx.createPipeline(lib, "k_q35_gdn_recur_step");
        errdefer p_gdn_recur.deinit();
        var p_attn_qk = try ctx.createPipeline(lib, "k_q35_attn_qk_prep_kvstore");
        errdefer p_attn_qk.deinit();
        var p_attn_gqa = try ctx.createPipeline(lib, "k_q35_attn_gqa_gated");
        errdefer p_attn_gqa.deinit();
        var p_copy_f32 = try ctx.createPipeline(lib, "k_q35_copy_f32");
        errdefer p_copy_f32.deinit();
        var p_gdn_conv_path = try ctx.createPipeline(lib, "k_q35_gdn_conv1d_silu_path");
        errdefer p_gdn_conv_path.deinit();
        var p_gdn_replay = try ctx.createPipeline(lib, "k_q35_gdn_state_replay");
        errdefer p_gdn_replay.deinit();
        var p_gdn_conv_tree = try ctx.createPipeline(lib, "k_q35_gdn_conv1d_silu_tree");
        errdefer p_gdn_conv_tree.deinit();
        var p_gdn_recur_tree = try ctx.createPipeline(lib, "k_q35_gdn_recur_step_tree");
        errdefer p_gdn_recur_tree.deinit();
        var p_gdn_conv_wave = try ctx.createPipeline(lib, "k_q35_gdn_conv1d_silu_wave");
        errdefer p_gdn_conv_wave.deinit();
        var p_gdn_recur_wave = try ctx.createPipeline(lib, "k_q35_gdn_recur_wave");
        errdefer p_gdn_recur_wave.deinit();
        var p_attn_qk_tree = try ctx.createPipeline(lib, "k_q35_attn_qk_prep_kvstore_tree");
        errdefer p_attn_qk_tree.deinit();
        var p_attn_gqa_tree = try ctx.createPipeline(lib, "k_q35_attn_gqa_gated_tree");
        errdefer p_attn_gqa_tree.deinit();
        var p_logits_topk = try ctx.createPipeline(lib, "k_q35_logits_topk_chunk");
        errdefer p_logits_topk.deinit();
        var p_mtp_fuse = try ctx.createPipeline(lib, "k_q35_mtp_fuse_norm_cat");
        errdefer p_mtp_fuse.deinit();

        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const V: usize = cfg.vocab_size;
        const Q: usize = @intCast(cfg.qDim());
        const QG: usize = @intCast(cfg.qGateDim());
        const KV: usize = @intCast(cfg.kvDim());
        const C: usize = @intCast(cfg.gdnConvDim());
        const VAL: usize = @intCast(cfg.gdnValDim());
        const VH: usize = cfg.gdn_num_v_heads;
        const KD: usize = cfg.gdn_head_k_dim;
        const VD: usize = cfg.gdn_head_v_dim;

        // 1. Pinned final_norm + optional pinned lm_head (streamed via ping_pong when `stream_lm_head` is true!)
        var final_norm_buf = try ctx.allocSharedBuffer(D * 4);
        errdefer final_norm_buf.deinit();
        try preadExact(fd, final_norm_buf.bytes, hdr.final_norm_off);

        const lm_dlen: usize = @intCast(hdr.lm_head.data_len);
        const lm_slen: usize = @intCast(hdr.lm_head.sc_len);
        const lm_row_d: usize = @intCast(try matrixDataBytesU64(1, D, hdr.codecs.lm_head));
        const lm_row_s: usize = @intCast(try matrixScaleBytesU64(1, D, hdr.codecs.lm_head));
        const max_l_bytes = hdr.maxLayerBytes();

        var lm_chunk_rows: usize = @min(V, VERIFY_LOGITS_VCHUNK);
        if (opts.stream_lm_head) {
            const per_row = lm_row_d + lm_row_s;
            const fit_rows: usize = if (max_l_bytes > INTRA_ALIGN)
                @intCast((max_l_bytes - INTRA_ALIGN) / per_row)
            else
                64;
            const aligned_fit = if (fit_rows >= 64) (fit_rows & ~@as(usize, 63)) else @max(@as(usize, 1), fit_rows);
            lm_chunk_rows = @min(V, @min(VERIFY_LOGITS_VCHUNK, aligned_fit));
            if (lm_chunk_rows == 0) lm_chunk_rows = @min(V, 64);
        }

        var lm_head_data: ?mtl.SharedBuffer = null;
        errdefer if (lm_head_data) |*b| b.deinit();
        var lm_head_sc: ?mtl.SharedBuffer = null;
        errdefer if (lm_head_sc) |*b| b.deinit();
        if (!opts.stream_lm_head) {
            lm_head_data = try ctx.allocSharedBuffer(@max(lm_dlen, 64));
            try preadExact(fd, lm_head_data.?.bytes[0..lm_dlen], hdr.lm_head.data_off);
            if (lm_slen > 0) {
                lm_head_sc = try ctx.allocSharedBuffer(lm_slen);
                try preadExact(fd, lm_head_sc.?.bytes, hdr.lm_head.sc_off);
            }
        }

        // 2. Recurrent & KV state buffers
        const n_gdn = cfg.numGdnLayers();
        const n_attn = cfg.numAttnLayers();
        const gdn_state_bytes: usize = n_gdn * VH * KD * VD * 4;
        const gdn_conv_bytes: usize = n_gdn * C * 3 * 4;
        const kv_layer_bytes: usize = max_seq * KV * 2;
        const kv_total_bytes: usize = n_attn * kv_layer_bytes;

        var gdn_states: ?mtl.SharedBuffer = if (gdn_state_bytes > 0) try ctx.allocSharedBuffer(gdn_state_bytes) else null;
        errdefer if (gdn_states) |*b| b.deinit();
        if (gdn_states) |*b| @memset(b.bytes, 0);

        var gdn_conv_states: ?mtl.SharedBuffer = if (gdn_conv_bytes > 0) try ctx.allocSharedBuffer(gdn_conv_bytes) else null;
        errdefer if (gdn_conv_states) |*b| b.deinit();
        if (gdn_conv_states) |*b| @memset(b.bytes, 0);

        var k_cache: ?mtl.SharedBuffer = if (kv_total_bytes > 0) try ctx.allocSharedBuffer(kv_total_bytes) else null;
        errdefer if (k_cache) |*b| b.deinit();
        if (k_cache) |*b| @memset(b.bytes, 0);

        var v_cache: ?mtl.SharedBuffer = if (kv_total_bytes > 0) try ctx.allocSharedBuffer(kv_total_bytes) else null;
        errdefer if (v_cache) |*b| b.deinit();
        if (v_cache) |*b| @memset(b.bytes, 0);

        // 3. Batched activation scratch (sized dynamically to `BMAX`)
        var x_resid = try ctx.allocSharedBuffer(BMAX * D * 4);
        errdefer x_resid.deinit();
        var x_norm = try ctx.allocSharedBuffer(BMAX * D * 4);
        errdefer x_norm.deinit();
        var x_rot = try ctx.allocSharedBuffer(BMAX * D * 4);
        errdefer x_rot.deinit();
        var delta_buf = try ctx.allocSharedBuffer(BMAX * D * 4);
        errdefer delta_buf.deinit();

        var qkv_raw = try ctx.allocSharedBuffer(BMAX * C * 4);
        errdefer qkv_raw.deinit();
        var qkv_silu = try ctx.allocSharedBuffer(BMAX * C * 4);
        errdefer qkv_silu.deinit();
        var z_buf = try ctx.allocSharedBuffer(BMAX * VAL * 4);
        errdefer z_buf.deinit();
        var a_buf = try ctx.allocSharedBuffer(BMAX * VH * 4);
        errdefer a_buf.deinit();
        var b_buf = try ctx.allocSharedBuffer(BMAX * VH * 4);
        errdefer b_buf.deinit();
        var gdn_out = try ctx.allocSharedBuffer(BMAX * VAL * 4);
        errdefer gdn_out.deinit();
        var gdn_out_rot = try ctx.allocSharedBuffer(BMAX * VAL * 4);
        errdefer gdn_out_rot.deinit();

        var qg_raw = try ctx.allocSharedBuffer(BMAX * QG * 4);
        errdefer qg_raw.deinit();
        var k_raw = try ctx.allocSharedBuffer(BMAX * KV * 4);
        errdefer k_raw.deinit();
        var v_raw = try ctx.allocSharedBuffer(BMAX * KV * 4);
        errdefer v_raw.deinit();
        var q_buf = try ctx.allocSharedBuffer(BMAX * Q * 4);
        errdefer q_buf.deinit();
        var agate_buf = try ctx.allocSharedBuffer(BMAX * Q * 4);
        errdefer agate_buf.deinit();
        var attn_out = try ctx.allocSharedBuffer(BMAX * Q * 4);
        errdefer attn_out.deinit();
        var attn_out_rot = try ctx.allocSharedBuffer(BMAX * Q * 4);
        errdefer attn_out_rot.deinit();

        var mlp_gate = try ctx.allocSharedBuffer(BMAX * F * 4);
        errdefer mlp_gate.deinit();
        var mlp_up = try ctx.allocSharedBuffer(BMAX * F * 4);
        errdefer mlp_up.deinit();
        var mlp_act = try ctx.allocSharedBuffer(BMAX * F * 4);
        errdefer mlp_act.deinit();
        var logits_buf = try ctx.allocSharedBuffer(V * 4);
        errdefer logits_buf.deinit();

        const scratch_bytes: u64 = @intCast(
            x_resid.bytes.len + x_norm.bytes.len + x_rot.bytes.len + delta_buf.bytes.len +
                qkv_raw.bytes.len + qkv_silu.bytes.len + z_buf.bytes.len + a_buf.bytes.len + b_buf.bytes.len +
                gdn_out.bytes.len + gdn_out_rot.bytes.len + qg_raw.bytes.len + k_raw.bytes.len + v_raw.bytes.len +
                q_buf.bytes.len + agate_buf.bytes.len + attn_out.bytes.len + attn_out_rot.bytes.len +
                mlp_gate.bytes.len + mlp_up.bytes.len + mlp_act.bytes.len + logits_buf.bytes.len,
        );
        const state_bytes: u64 = @intCast(gdn_state_bytes + gdn_conv_bytes + kv_total_bytes * 2);
        const lm_pinned_bytes: u64 = if (opts.stream_lm_head) 0 else @intCast(lm_dlen + lm_slen);
        const fixed_w_bytes: u64 = @as(u64, final_norm_buf.bytes.len) + lm_pinned_bytes;

        const lm_slot_need: u64 = if (opts.stream_lm_head)
            @as(u64, lm_chunk_rows) * @as(u64, lm_row_d) + INTRA_ALIGN + @as(u64, lm_chunk_rows) * @as(u64, lm_row_s)
        else
            0;
        const slot_bytes_u64: u64 = @max(max_l_bytes, lm_slot_need);

        // 4. Decide how many prefix layers fit inside `gpu_budget_mib`
        const budget_bytes: u64 = @as(u64, gpu_budget_mib) * 1024 * 1024;
        const max_res_cap: usize = @min(opts.max_resident orelse cfg.num_layers, cfg.num_layers);

        var total_all_layers: u64 = 0;
        for (0..cfg.num_layers) |l| total_all_layers += hdr.layerBytes(l);

        var num_res: usize = 0;
        const force_pp = opts.stream_lm_head;
        if (!force_pp and max_res_cap == cfg.num_layers and fixed_w_bytes + state_bytes + scratch_bytes + total_all_layers <= budget_bytes) {
            num_res = cfg.num_layers;
        } else {
            const base_used = fixed_w_bytes + state_bytes + scratch_bytes + 2 * slot_bytes_u64;
            var acc: u64 = base_used;
            for (0..max_res_cap) |l| {
                const lb = hdr.layerBytes(l);
                if (acc + lb > budget_bytes) break;
                acc += lb;
                num_res += 1;
            }
        }

        const res_layers = try alloc.alloc(mtl.SharedBuffer, num_res);
        var loaded_res: usize = 0;
        errdefer {
            for (0..loaded_res) |i| res_layers[i].deinit();
            alloc.free(res_layers);
        }
        var res_bytes_acc: u64 = 0;
        for (0..num_res) |l| {
            const lb: usize = @intCast(hdr.layerBytes(l));
            res_layers[l] = try ctx.allocSharedBuffer(lb);
            loaded_res += 1;
            try preadExact(fd, res_layers[l].bytes, hdr.layer_offsets[l]);
            res_bytes_acc += lb;
        }

        var ping_pong: [2]?mtl.SharedBuffer = .{ null, null };
        errdefer {
            if (ping_pong[0]) |*b| b.deinit();
            if (ping_pong[1]) |*b| b.deinit();
        }
        var prefetcher: ?*LayerPrefetcher = null;
        errdefer if (prefetcher) |pf| pf.destroy();
        const need_pp = (num_res < cfg.num_layers) or opts.stream_lm_head;
        if (need_pp) {
            const slot_sz: usize = @intCast(slot_bytes_u64);
            ping_pong[0] = try ctx.allocSharedBuffer(slot_sz);
            ping_pong[1] = try ctx.allocSharedBuffer(slot_sz);
            prefetcher = try LayerPrefetcher.create(alloc, fd);
        }

        const emb_row_b: usize = @intCast(try matrixDataBytesU64(1, D, hdr.codecs.embed));
        const emb_sc_b: usize = @intCast(try matrixScaleBytesU64(1, D, hdr.codecs.embed));
        const embed_row_tmp = try alloc.alloc(u8, emb_row_b);
        errdefer alloc.free(embed_row_tmp);
        const embed_sc_tmp = try alloc.alloc(u8, @max(emb_sc_b, 1));
        errdefer alloc.free(embed_sc_tmp);

        const emb_slots: usize = 2048;
        const embed_cache_toks = try alloc.alloc(u32, emb_slots);
        errdefer alloc.free(embed_cache_toks);
        @memset(embed_cache_toks, 0xFFFF_FFFF);
        const embed_cache_data = try alloc.alloc(u8, emb_slots * emb_row_b);
        errdefer alloc.free(embed_cache_data);
        const embed_cache_sc = try alloc.alloc(u8, @max(emb_slots * emb_sc_b, 1));
        errdefer alloc.free(embed_cache_sc);

        const load_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9;
        const pp_bytes: u64 = if (need_pp) 2 * slot_bytes_u64 else 0;
        const mib: f64 = 1024.0 * 1024.0;

        return .{
            .alloc = alloc,
            .fd = fd,
            .hdr = hdr,
            .gdn_lay = gdn_lay,
            .attn_lay = attn_lay,
            .model_identity_sha = model_id_sha,
            .max_seq = max_seq,
            .max_batch = BMAX,
            .stream_lm_head = opts.stream_lm_head,
            .lm_chunk_rows = lm_chunk_rows,
            .ctx = ctx,
            .lib = lib,
            .p_rmsnorm = p_rmsnorm,
            .p_fwht64 = p_fwht64,
            .p_swiglu_fwht64 = p_swiglu_fwht64,
            .p_resid_add = p_resid_add,
            .p_mv_bf16 = p_mv_bf16,
            .p_mv_q8 = p_mv_q8,
            .p_mv_q4 = p_mv_q4,
            .p_mv_q3 = p_mv_q3,
            .p_mv_q2 = p_mv_q2,
            .p_mma_bf16 = p_mma_bf16,
            .p_mma_q8 = p_mma_q8,
            .p_mma_q4 = p_mma_q4,
            .p_mma_q3 = p_mma_q3,
            .p_mma_q2 = p_mma_q2,
            .p_mma64_bf16 = p_mma64_bf16,
            .p_mma64_q8 = p_mma64_q8,
            .p_mma64_q4 = p_mma64_q4,
            .p_mma64_q3 = p_mma64_q3,
            .p_mma64_q2 = p_mma64_q2,
            .p_gdn_conv = p_gdn_conv,
            .p_gdn_recur = p_gdn_recur,
            .p_attn_qk = p_attn_qk,
            .p_attn_gqa = p_attn_gqa,
            .p_copy_f32 = p_copy_f32,
            .p_gdn_conv_path = p_gdn_conv_path,
            .p_gdn_replay = p_gdn_replay,
            .p_gdn_conv_tree = p_gdn_conv_tree,
            .p_gdn_recur_tree = p_gdn_recur_tree,
            .p_gdn_conv_wave = p_gdn_conv_wave,
            .p_gdn_recur_wave = p_gdn_recur_wave,
            .p_attn_qk_tree = p_attn_qk_tree,
            .p_attn_gqa_tree = p_attn_gqa_tree,
            .p_logits_topk = p_logits_topk,
            .p_mtp_fuse = p_mtp_fuse,
            .final_norm_buf = final_norm_buf,
            .lm_head_data = lm_head_data,
            .lm_head_sc = lm_head_sc,
            .resident_layers = res_layers,
            .num_resident = num_res,
            .ping_pong = ping_pong,
            .prefetcher = prefetcher,
            .gdn_states = gdn_states,
            .gdn_conv_states = gdn_conv_states,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .x_resid = x_resid,
            .x_norm = x_norm,
            .x_rot = x_rot,
            .delta_buf = delta_buf,
            .qkv_raw = qkv_raw,
            .qkv_silu = qkv_silu,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .gdn_out_rot = gdn_out_rot,
            .qg_raw = qg_raw,
            .k_raw = k_raw,
            .v_raw = v_raw,
            .q_buf = q_buf,
            .agate_buf = agate_buf,
            .attn_out = attn_out,
            .attn_out_rot = attn_out_rot,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .mlp_act = mlp_act,
            .logits_buf = logits_buf,
            .embed_row_tmp = embed_row_tmp,
            .embed_sc_tmp = embed_sc_tmp,
            .embed_cache_toks = embed_cache_toks,
            .embed_cache_data = embed_cache_data,
            .embed_cache_sc = embed_cache_sc,
            .load_s = load_s,
            .fixed_mib = @as(f64, @floatFromInt(fixed_w_bytes + scratch_bytes + pp_bytes)) / mib,
            .resident_mib = @as(f64, @floatFromInt(res_bytes_acc)) / mib,
            .state_mib = @as(f64, @floatFromInt(state_bytes)) / mib,
        };
    }

    pub fn deinit(self: *Qwen35MetalEngine) void {
        self.drainFirstLayerPrefetch();
        if (self.spec_bufs) |*sb| sb.deinit();
        if (self.prefetcher) |pf| pf.destroy();
        if (self.ping_pong[0]) |*b| b.deinit();
        if (self.ping_pong[1]) |*b| b.deinit();
        for (self.resident_layers) |*b| b.deinit();
        self.alloc.free(self.resident_layers);
        self.alloc.free(self.embed_cache_sc);
        self.alloc.free(self.embed_cache_data);
        self.alloc.free(self.embed_cache_toks);
        self.alloc.free(self.embed_row_tmp);
        self.alloc.free(self.embed_sc_tmp);

        self.logits_buf.deinit();
        self.mlp_act.deinit();
        self.mlp_up.deinit();
        self.mlp_gate.deinit();
        self.attn_out_rot.deinit();
        self.attn_out.deinit();
        self.agate_buf.deinit();
        self.q_buf.deinit();
        self.v_raw.deinit();
        self.k_raw.deinit();
        self.qg_raw.deinit();
        self.gdn_out_rot.deinit();
        self.gdn_out.deinit();
        self.b_buf.deinit();
        self.a_buf.deinit();
        self.z_buf.deinit();
        self.qkv_silu.deinit();
        self.qkv_raw.deinit();
        self.delta_buf.deinit();
        self.x_rot.deinit();
        self.x_norm.deinit();
        self.x_resid.deinit();

        if (self.v_cache) |*b| b.deinit();
        if (self.k_cache) |*b| b.deinit();
        if (self.gdn_conv_states) |*b| b.deinit();
        if (self.gdn_states) |*b| b.deinit();
        if (self.lm_head_sc) |*b| b.deinit();
        if (self.lm_head_data) |*b| b.deinit();
        self.final_norm_buf.deinit();

        self.p_mtp_fuse.deinit();
        self.p_logits_topk.deinit();
        self.p_attn_gqa_tree.deinit();
        self.p_attn_qk_tree.deinit();
        self.p_gdn_recur_wave.deinit();
        self.p_gdn_conv_wave.deinit();
        self.p_gdn_recur_tree.deinit();
        self.p_gdn_conv_tree.deinit();
        self.p_gdn_replay.deinit();
        self.p_gdn_conv_path.deinit();
        self.p_copy_f32.deinit();
        self.p_attn_gqa.deinit();
        self.p_attn_qk.deinit();
        self.p_gdn_recur.deinit();
        self.p_gdn_conv.deinit();
        self.p_mma64_q2.deinit();
        self.p_mma64_q3.deinit();
        self.p_mma64_q4.deinit();
        self.p_mma64_q8.deinit();
        self.p_mma64_bf16.deinit();
        self.p_mma_q2.deinit();
        self.p_mma_q3.deinit();
        self.p_mma_q4.deinit();
        self.p_mma_q8.deinit();
        self.p_mma_bf16.deinit();
        self.p_mv_q2.deinit();
        self.p_mv_q3.deinit();
        self.p_mv_q4.deinit();
        self.p_mv_q8.deinit();
        self.p_mv_bf16.deinit();
        self.p_resid_add.deinit();
        self.p_swiglu_fwht64.deinit();
        self.p_fwht64.deinit();
        self.p_rmsnorm.deinit();
        mtl.release(self.lib);
        self.ctx.deinit();
        _ = std.c.close(self.fd);
    }

    pub fn totalGpuMib(self: *const Qwen35MetalEngine) f64 {
        const spec_m = if (self.spec_bufs) |sb| sb.spec_mib else 0.0;
        return self.fixed_mib + self.resident_mib + self.state_mib + spec_m;
    }

    pub fn resetState(self: *Qwen35MetalEngine) void {
        self.drainFirstLayerPrefetch();
        if (self.gdn_states) |*b| @memset(b.bytes, 0);
        if (self.gdn_conv_states) |*b| @memset(b.bytes, 0);
        self.cur_pos = 0;
    }

    pub fn resetStats(self: *Qwen35MetalEngine) void {
        self.bytes_read = 0;
        self.io_ns = 0;
        self.gpu_ns = 0;
        self.rollback_ns = 0;
    }

    /// Allocates Zero-NVMe GDN state replay buffers & pins tiny GDN recurrence vectors (`conv_w`, `a_log`, `dt_bias`).
    /// Target (`with_logits = true`) allocates vocab-chunked `verify_logits[max_b, min(V, lm_chunk_rows)]` (<=30.3 MiB at B=128!).
    /// Drafter (`with_logits = false`) allocates compact wave buffers (`W <= 8` top-K logits = <=1.9 MiB) + `gdn_branch_root`!
    pub fn enableSpecVerify(self: *Qwen35MetalEngine, max_b: usize, with_logits: bool) !void {
        if (max_b < 2 or max_b > MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        if (with_logits and max_b > self.max_batch) return error.InvalidBatchSize;
        if (self.spec_bufs) |*old| {
            old.deinit();
            self.spec_bufs = null;
        }
        const cfg = self.hdr.cfg;
        const n_gdn = cfg.numGdnLayers();
        const C: usize = @intCast(cfg.gdnConvDim());
        const VH: usize = cfg.gdn_num_v_heads;
        const V: usize = cfg.vocab_size;

        var sb = SpecVerifyBufs{ .max_b = max_b, .with_logits = with_logits };
        errdefer sb.deinit();

        var total_b: u64 = 0;
        if (n_gdn > 0) {
            const st_b = self.gdn_states.?.bytes.len;
            const cv_b = self.gdn_conv_states.?.bytes.len;
            sb.gdn_states_bak = try self.ctx.allocSharedBuffer(st_b);
            sb.gdn_conv_bak = try self.ctx.allocSharedBuffer(cv_b);
            @memset(sb.gdn_states_bak.?.bytes, 0);
            @memset(sb.gdn_conv_bak.?.bytes, 0);

            const cw_per = C * 4 * 4;
            const vh_per = VH * 4;
            sb.pinned_conv_w = try self.ctx.allocSharedBuffer(n_gdn * cw_per);
            sb.pinned_a_log = try self.ctx.allocSharedBuffer(n_gdn * vh_per);
            sb.pinned_dt_bias = try self.ctx.allocSharedBuffer(n_gdn * vh_per);

            const gl = self.gdn_lay;
            for (0..cfg.num_layers) |l| {
                if (cfg.isFullAttn(l)) continue;
                const gi = cfg.gdnLayerIdx(l);
                const lo = self.hdr.layer_offsets[l];
                if (l < self.num_resident) {
                    const rb = self.resident_layers[l].bytes;
                    @memcpy(sb.pinned_conv_w.?.bytes[gi * cw_per .. (gi + 1) * cw_per], rb[@intCast(gl.conv_w_off) .. @intCast(gl.conv_w_off + cw_per)]);
                    @memcpy(sb.pinned_a_log.?.bytes[gi * vh_per .. (gi + 1) * vh_per], rb[@intCast(gl.a_log_off) .. @intCast(gl.a_log_off + vh_per)]);
                    @memcpy(sb.pinned_dt_bias.?.bytes[gi * vh_per .. (gi + 1) * vh_per], rb[@intCast(gl.dt_bias_off) .. @intCast(gl.dt_bias_off + vh_per)]);
                } else {
                    try preadExact(self.fd, sb.pinned_conv_w.?.bytes[gi * cw_per .. (gi + 1) * cw_per], lo + gl.conv_w_off);
                    try preadExact(self.fd, sb.pinned_a_log.?.bytes[gi * vh_per .. (gi + 1) * vh_per], lo + gl.a_log_off);
                    try preadExact(self.fd, sb.pinned_dt_bias.?.bytes[gi * vh_per .. (gi + 1) * vh_per], lo + gl.dt_bias_off);
                }
            }

            const qkv_b = n_gdn * max_b * C * 4;
            const wave_silu_b = max_b * C * 4;
            const ab_b = n_gdn * max_b * VH * 4;
            sb.verify_qkv = try self.ctx.allocSharedBuffer(qkv_b);
            sb.wave_qkv_silu = try self.ctx.allocSharedBuffer(wave_silu_b);
            sb.verify_a = try self.ctx.allocSharedBuffer(ab_b);
            sb.verify_b = try self.ctx.allocSharedBuffer(ab_b);
            const br_b = GDN_TREE_STACK_SLOTS * VH * @as(usize, cfg.gdn_head_k_dim) * @as(usize, cfg.gdn_head_v_dim) * 4;
            sb.gdn_branch_root = try self.ctx.allocSharedBuffer(br_b);
            total_b += st_b + cv_b + n_gdn * (cw_per + 2 * vh_per) + qkv_b + wave_silu_b + 2 * ab_b + br_b;
        }
        const v_chunk = @min(V, self.lm_chunk_rows);
        const lg_rows: usize = if (with_logits) max_b else @min(max_b, MAX_DRAFT_WAVE);
        sb.logits_cap = lg_rows;
        const lg_b = lg_rows * v_chunk * 4;
        sb.verify_logits = try self.ctx.allocSharedBuffer(lg_b);
        const ct_b = lg_rows * MAX_NODE_CHILDREN * 4;
        sb.verify_child_toks = try self.ctx.allocSharedBuffer(@max(ct_b, 64));
        @memset(sb.verify_child_toks.?.bytes, 0xFF);
        const sum_b = lg_rows * @sizeOf(NodeLogitSummary);
        sb.verify_summary = try self.ctx.allocSharedBuffer(sum_b);
        total_b += lg_b + @max(ct_b, 64) + sum_b;

        sb.spec_mib = @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0);
        self.spec_bufs = sb;
    }

    /// Captures an exact UMA snapshot of all GDN recurrent & conv1d states before speculative advancement.
    pub fn captureBaseSnapshot(self: *Qwen35MetalEngine) !void {
        const sb = &(self.spec_bufs orelse return error.SpecVerifyNotEnabled);
        if (self.gdn_states) |src| @memcpy(sb.gdn_states_bak.?.bytes, src.bytes);
        if (self.gdn_conv_states) |src| @memcpy(sb.gdn_conv_bak.?.bytes, src.bytes);
    }

    /// Zero-NVMe GDN State Replay: restores base snapshot at `base_pos` and replays the first `n_keep`
    /// cached FP32 projections `(verify_qkv, verify_a, verify_b)` across all GDN layers in ONE Metal CB!
    /// Full-attention KV caches need zero work since causal attention truncates cleanly at `cur_pos`.
    pub fn rollbackSpecVerify(self: *Qwen35MetalEngine, base_pos: usize, n_keep: usize) !void {
        if (n_keep > MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        var slots: [MAX_PREFILL_BATCH]u8 = undefined;
        for (0..n_keep) |k| slots[k] = @intCast(k);
        return self.rollbackSpecVerifyPath(base_pos, slots[0..n_keep]);
    }

    /// Zero-NVMe Arbitrary-Path Tree Rollback & KV Cache Compaction:
    /// Restores base GDN snapshot at `base_pos`, compacts Full-Attention KV rows along strictly-increasing
    /// `win_nodes[0..L]`, and replays `win_nodes` through all GDN layers in ONE Metal CB!
    pub fn rollbackSpecVerifyPath(
        self: *Qwen35MetalEngine,
        base_pos: usize,
        win_nodes: []const u8,
    ) !void {
        const sb = &(self.spec_bufs orelse return error.SpecVerifyNotEnabled);
        const L = win_nodes.len;
        if (L > sb.max_b or L > MAX_PREFILL_BATCH or base_pos + L > self.max_seq) return error.InvalidBatchSize;
        var slot_packed: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0);
        var needs_kv_compact = false;
        for (win_nodes, 0..) |nd, k| {
            if (nd >= sb.max_b) return error.InvalidBatchSize;
            if (k > 0 and nd <= win_nodes[k - 1]) return error.InvalidBatchSize;
            if (@as(usize, nd) != k) needs_kv_compact = true;
            slot_packed[k] = nd;
        }
        const t0 = roster.monotonicNs();

        if (self.gdn_states) |*dst| @memcpy(dst.bytes, sb.gdn_states_bak.?.bytes);
        if (self.gdn_conv_states) |*dst| @memcpy(dst.bytes, sb.gdn_conv_bak.?.bytes);

        const cfg = self.hdr.cfg;
        const n_attn = cfg.numAttnLayers();
        if (needs_kv_compact and n_attn > 0) {
            const row_b: usize = @intCast(cfg.kvDim() * 2);
            const layer_stride = self.max_seq * row_b;
            const kb = self.k_cache.?.bytes;
            const vb = self.v_cache.?.bytes;
            for (0..n_attn) |a| {
                const lbase = a * layer_stride;
                for (win_nodes, 0..) |nd, k| {
                    if (@as(usize, nd) == k) continue;
                    // Since `win_nodes` is strictly increasing, `nd > k`, so src & dst rows are strictly disjoint
                    // and no unread source row `win_nodes[k']` (`> nd`) is ever overwritten!
                    const dst_off = lbase + (base_pos + k) * row_b;
                    const src_off = lbase + (base_pos + @as(usize, nd)) * row_b;
                    @memcpy(kb[dst_off .. dst_off + row_b], kb[src_off .. src_off + row_b]);
                    @memcpy(vb[dst_off .. dst_off + row_b], vb[src_off .. src_off + row_b]);
                }
            }
        }

        const n_gdn = cfg.numGdnLayers();
        if (L > 0 and n_gdn > 0) {
            const pool = mtl.poolPush();
            defer mtl.poolPop(pool);

            const C: u32 = @intCast(cfg.gdnConvDim());
            const VH: u32 = cfg.gdn_num_v_heads;
            const KD: u32 = cfg.gdn_head_k_dim;
            const VD: u32 = cfg.gdn_head_v_dim;

            const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            const r_dims0 = [4]u32{ cfg.gdn_num_k_heads, VH, KD, VD };
            const conv_dims = [4]u32{ C, @intCast(L), @intCast(sb.max_b), 0 };
            const r_dims1 = [4]u32{ @intCast(L), @intCast(sb.max_b), 0, 0 };

            for (0..n_gdn) |gi| {
                const cw_off = gi * @as(usize, C) * 4 * 4;
                const vh_off = gi * @as(usize, VH) * 4;
                const conv_st_off = gi * @as(usize, C) * 3 * 4;
                const s_off = gi * @as(usize, VH) * @as(usize, KD) * @as(usize, VD) * 4;
                const qkv_off = gi * sb.max_b * @as(usize, C) * 4;
                const ab_off = gi * sb.max_b * @as(usize, VH) * 4;

                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_conv_path.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_qkv.?.buf, qkv_off, @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_conv_w.?.buf, cw_off, @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_conv_states.?.buf, conv_st_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&conv_dims)), @as(usize, 16), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&slot_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, C) + 255) / 256, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_replay.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_a.?.buf, ab_off, @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_b.?.buf, ab_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_a_log.?.buf, vh_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_dt_bias.?.buf, vh_off, @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_states.?.buf, s_off, @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims0)), @as(usize, 16), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims1)), @as(usize, 16), @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&slot_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = VH, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = VD, .h = 1, .d = 1 },
                });
            }

            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
            try self.submitAndWait(cb);
        }

        self.cur_pos = base_pos + L;
        self.rollback_ns += roster.monotonicNs() -| t0;
    }

    /// Zero-NVMe GDN-Only Path Replay (preserves Full-Attention KV tree slots untouched!):
    /// Used by the GPU-resident drafter to switch between arbitrary tree branches in `<0.4 ms`
    /// with ZERO redundant token recomputation!
    pub fn rollbackGdnPathOnly(self: *Qwen35MetalEngine, win_nodes: []const u8) !void {
        const sb = &(self.spec_bufs orelse return error.SpecVerifyNotEnabled);
        const L = win_nodes.len;
        if (L > sb.max_b or L > MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        var slot_packed: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0);
        for (win_nodes, 0..) |nd, k| {
            if (nd >= sb.max_b) return error.InvalidBatchSize;
            slot_packed[k] = nd;
        }
        const t0 = roster.monotonicNs();
        if (self.gdn_states) |*dst| @memcpy(dst.bytes, sb.gdn_states_bak.?.bytes);
        if (self.gdn_conv_states) |*dst| @memcpy(dst.bytes, sb.gdn_conv_bak.?.bytes);

        const cfg = self.hdr.cfg;
        const n_gdn = cfg.numGdnLayers();
        if (L > 0 and n_gdn > 0) {
            const pool = mtl.poolPush();
            defer mtl.poolPop(pool);

            const C: u32 = @intCast(cfg.gdnConvDim());
            const VH: u32 = cfg.gdn_num_v_heads;
            const KD: u32 = cfg.gdn_head_k_dim;
            const VD: u32 = cfg.gdn_head_v_dim;

            const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            const r_dims0 = [4]u32{ cfg.gdn_num_k_heads, VH, KD, VD };
            const conv_dims = [4]u32{ C, @intCast(L), @intCast(sb.max_b), 0 };
            const r_dims1 = [4]u32{ @intCast(L), @intCast(sb.max_b), 0, 0 };

            for (0..n_gdn) |gi| {
                const cw_off = gi * @as(usize, C) * 4 * 4;
                const vh_off = gi * @as(usize, VH) * 4;
                const conv_st_off = gi * @as(usize, C) * 3 * 4;
                const s_off = gi * @as(usize, VH) * @as(usize, KD) * @as(usize, VD) * 4;
                const qkv_off = gi * sb.max_b * @as(usize, C) * 4;
                const ab_off = gi * sb.max_b * @as(usize, VH) * 4;

                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_conv_path.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_qkv.?.buf, qkv_off, @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_conv_w.?.buf, cw_off, @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_conv_states.?.buf, conv_st_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&conv_dims)), @as(usize, 16), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&slot_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, C) + 255) / 256, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_replay.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_a.?.buf, ab_off, @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_b.?.buf, ab_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_a_log.?.buf, vh_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.pinned_dt_bias.?.buf, vh_off, @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_states.?.buf, s_off, @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims0)), @as(usize, 16), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims1)), @as(usize, 16), @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&slot_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = VH, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = VD, .h = 1, .d = 1 },
                });
            }
            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
            try self.submitAndWait(cb);
        }
        self.rollback_ns += roster.monotonicNs() -| t0;
    }

    /// Zero-Recompute Single-Node Tree Expansion on a 100%-GPU-resident Drafter:
    /// Advances GDN state in-place from parent (capturing `(qkv, a, b)` at `slot`) while writing Full-Attention
    /// KV into `base_pos + slot` with RoPE position `base_pos + rope_depth` and attending to `[0..base_pos)`
    /// plus 128-bit `anc_mask` slots `[base_pos .. base_pos + slot]`, in ONE Metal CB!
    pub fn stepTreeDraftNode(
        self: *Qwen35MetalEngine,
        tok: u32,
        base_pos: usize,
        slot: usize,
        rope_depth: u8,
        anc_mask: [4]u32,
    ) ![]const f32 {
        const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
        if (self.num_resident != self.hdr.cfg.num_layers or self.stream_lm_head) return error.InvalidBatchSize;
        if (slot >= sb.max_b or slot >= MAX_PREFILL_BATCH or base_pos + slot >= self.max_seq) return error.InvalidBatchSize;

        const cfg = self.hdr.cfg;
        const codecs = self.hdr.codecs;
        const D: usize = cfg.hidden_size;
        const F: u32 = cfg.intermediate_size;
        const attn_had = codecs.attn.usesHadamard();
        const mlp_had = codecs.mlp.usesHadamard();

        const t_emb0 = roster.monotonicNs();
        const x_f32: [*]f32 = @ptrCast(@alignCast(self.x_resid.bytes.ptr));
        try self.loadEmbedToken(tok, x_f32[0..D]);
        self.io_ns += roster.monotonicNs() -| t_emb0;

        var depth_packed: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0);
        depth_packed[0] = rope_depth;
        var anc_arr: [MAX_PREFILL_BATCH][4]u32 align(16) = @splat(.{ 0, 0, 0, 0 });
        anc_arr[0] = anc_mask;

        const pool = mtl.poolPush();
        defer mtl.poolPop(pool);

        const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
        const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;

        for (0..cfg.num_layers) |l| {
            const layer_buf = self.resident_layers[l].buf;
            if (!cfg.isFullAttn(l)) {
                self.encodeLayer(enc, l, layer_buf, 1, base_pos, slot, null);
            } else {
                const al = self.attn_lay;
                const a_idx = cfg.attnLayerIdx(l);
                const Q: u32 = @intCast(cfg.qDim());
                const QG: u32 = @intCast(cfg.qGateDim());
                const KV: u32 = @intCast(cfg.kvDim());
                const HD: u32 = cfg.head_dim;
                const kv_off = a_idx * self.max_seq * @as(usize, KV) * 2;

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.in_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), attn_had, 0, 1);
                const x_attn = if (attn_had) self.x_rot.buf else self.x_norm.buf;
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.q_proj.data_off), layer_buf, @intCast(al.q_proj.sc_off), self.qg_raw.buf, @intCast(D), QG, 1);
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.k_proj.data_off), layer_buf, @intCast(al.k_proj.sc_off), self.k_raw.buf, @intCast(D), KV, 1);
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.v_proj.data_off), layer_buf, @intCast(al.v_proj.sc_off), self.v_raw.buf, @intCast(D), KV, 1);

                const qk_d0 = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, cfg.rotary_dim };
                const qk_d1 = [4]u32{ @intCast(base_pos), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), 1 | (@as(u32, @intCast(slot)) << 8) };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_qk_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_raw.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_raw.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.q_norm_off)), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.k_norm_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&depth_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 11) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
                });

                const gqa_d = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, @intCast(base_pos) };
                const tree_d = [4]u32{ 1, @intCast(slot), 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_gqa_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.attn_out.buf, @as(usize, 0), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&tree_d)), @as(usize, 16), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&anc_arr)), @as(usize, @sizeOf([MAX_PREFILL_BATCH][4]u32)), @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = cfg.num_q_heads, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                const o_in = if (attn_had) blk: {
                    self.dispatchFwht64(enc, self.attn_out.buf, self.attn_out_rot.buf, Q, 1);
                    break :blk self.attn_out_rot.buf;
                } else self.attn_out.buf;
                self.dispatchMatVec(enc, codecs.attn, o_in, layer_buf, @intCast(al.o_proj.data_off), layer_buf, @intCast(al.o_proj.sc_off), self.delta_buf.buf, Q, @intCast(D), 1);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), 1);

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.post_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), mlp_had, 0, 1);
                const x_mlp = if (mlp_had) self.x_rot.buf else self.x_norm.buf;
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.gate_proj.data_off), layer_buf, @intCast(al.gate_proj.sc_off), self.mlp_gate.buf, @intCast(D), F, 1);
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.up_proj.data_off), layer_buf, @intCast(al.up_proj.sc_off), self.mlp_up.buf, @intCast(D), F, 1);
                const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_swiglu_fwht64.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });
                self.dispatchMatVec(enc, codecs.mlp, self.mlp_act.buf, layer_buf, @intCast(al.down_proj.data_off), layer_buf, @intCast(al.down_proj.sc_off), self.delta_buf.buf, F, @intCast(D), 1);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), 1);
            }
        }
        self.encodeFinalLogits(enc, 1, false);
        mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
        try self.submitAndWait(cb);
        const lg: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.bytes.ptr));
        return lg[0..cfg.vocab_size];
    }

    /// Batched Multi-Node Wave Tree Expansion (`1 <= W <= 8`) on a 100%-GPU-resident Drafter:
    /// Runs ALL projections & MLPs at `B = W` (using AGX MMA GEMM!) in ONE Metal CB, updates GDN
    /// via minimal induced subtree replay (`k_q35_gdn_recur_wave` from read-only `gdn_states_bak`),
    /// updates Full-Attention KV slots `[base_pos + slot_base .. base_pos + slot_base + W - 1]`,
    /// and computes exact GPU Top-32 + `sum_exp` summaries for all `W` wave nodes!
    pub fn stepTreeDraftWave(
        self: *Qwen35MetalEngine,
        wave_toks: []const u32,
        base_pos: usize,
        slot_base: usize,
        wave_depths: []const u8,
        wave_anc_masks: []const [4]u32,
        plan: *const WaveGdnPlan,
        temp: f32,
    ) ![]const NodeLogitSummary {
        const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
        const W = wave_toks.len;
        if (self.num_resident != self.hdr.cfg.num_layers or self.stream_lm_head) return error.InvalidBatchSize;
        if (W == 0 or W > MAX_DRAFT_WAVE or W > self.max_batch) return error.InvalidBatchSize;
        if (wave_depths.len != W or wave_anc_masks.len != W) return error.InvalidBatchSize;
        if (slot_base + W > sb.max_b or slot_base + W > MAX_PREFILL_BATCH or base_pos + slot_base + W > self.max_seq) return error.InvalidBatchSize;
        if (plan.num_nodes == 0 or plan.num_nodes > sb.max_b or plan.max_stack > GDN_TREE_STACK_SLOTS) return error.InvalidBatchSize;

        const cfg = self.hdr.cfg;
        const codecs = self.hdr.codecs;
        const D: usize = cfg.hidden_size;
        const F: u32 = cfg.intermediate_size;
        const attn_had = codecs.attn.usesHadamard();
        const ab_had = codecs.gdn_ab.usesHadamard();
        const mlp_had = codecs.mlp.usesHadamard();

        const t_emb0 = roster.monotonicNs();
        const x_f32: [*]f32 = @ptrCast(@alignCast(self.x_resid.bytes.ptr));
        for (wave_toks, 0..) |tok, w| try self.loadEmbedToken(tok, x_f32[w * D .. (w + 1) * D]);
        self.io_ns += roster.monotonicNs() -| t_emb0;

        var depth_packed: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0);
        var anc_arr: [MAX_PREFILL_BATCH][4]u32 align(16) = @splat(.{ 0, 0, 0, 0 });
        for (0..W) |w| {
            depth_packed[w] = wave_depths[w];
            anc_arr[w] = wave_anc_masks[w];
        }

        const pool = mtl.poolPush();
        defer mtl.poolPop(pool);

        const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
        const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;

        for (0..cfg.num_layers) |l| {
            const layer_buf = self.resident_layers[l].buf;
            if (!cfg.isFullAttn(l)) {
                const gl = self.gdn_lay;
                const g_idx = cfg.gdnLayerIdx(l);
                const C: u32 = @intCast(cfg.gdnConvDim());
                const VAL: u32 = @intCast(cfg.gdnValDim());
                const VH: u32 = cfg.gdn_num_v_heads;
                const KD: u32 = cfg.gdn_head_k_dim;
                const VD: u32 = cfg.gdn_head_v_dim;

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(gl.in_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), attn_had or ab_had, 0, W);
                const x_attn = if (attn_had) self.x_rot.buf else self.x_norm.buf;
                const x_ab = if (ab_had) self.x_rot.buf else self.x_norm.buf;

                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(gl.in_proj_qkv.data_off), layer_buf, @intCast(gl.in_proj_qkv.sc_off), self.qkv_raw.buf, @intCast(D), C, W);
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(gl.in_proj_z.data_off), layer_buf, @intCast(gl.in_proj_z.sc_off), self.z_buf.buf, @intCast(D), VAL, W);
                self.dispatchMatVec(enc, codecs.gdn_ab, x_ab, layer_buf, @intCast(gl.in_proj_a.data_off), layer_buf, @intCast(gl.in_proj_a.sc_off), self.a_buf.buf, @intCast(D), VH, W);
                self.dispatchMatVec(enc, codecs.gdn_ab, x_ab, layer_buf, @intCast(gl.in_proj_b.data_off), layer_buf, @intCast(gl.in_proj_b.sc_off), self.b_buf.buf, @intCast(D), VH, W);

                const qkv_cap_off = (g_idx * sb.max_b + slot_base) * @as(usize, C) * 4;
                const ab_cap_off = (g_idx * sb.max_b + slot_base) * @as(usize, VH) * 4;
                self.dispatchCopyF32(enc, self.qkv_raw.buf, sb.verify_qkv.?.buf, qkv_cap_off, @intCast(W * @as(usize, C)));
                self.dispatchCopyF32(enc, self.a_buf.buf, sb.verify_a.?.buf, ab_cap_off, @intCast(W * @as(usize, VH)));
                self.dispatchCopyF32(enc, self.b_buf.buf, sb.verify_b.?.buf, ab_cap_off, @intCast(W * @as(usize, VH)));

                const qkv_layer_off = g_idx * sb.max_b * @as(usize, C) * 4;
                const ab_layer_off = g_idx * sb.max_b * @as(usize, VH) * 4;
                const conv_st_off = g_idx * @as(usize, C) * 3 * 4;
                const s_off = g_idx * @as(usize, VH) * @as(usize, KD) * @as(usize, VD) * 4;

                const conv_dims = [4]u32{ C, plan.num_nodes, @intCast(sb.max_b), 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_conv_wave.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_qkv.?.buf, qkv_layer_off, @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.conv_w_off)), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.gdn_conv_bak.?.buf, conv_st_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&conv_dims)), @as(usize, 16), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&plan.dfs_parent)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&plan.orig_slot)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, C) + 255) / 256, .h = plan.num_nodes, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                const r_dims0 = [4]u32{ cfg.gdn_num_k_heads, VH, KD, VD };
                const r_dims1 = [4]u32{ plan.num_nodes, @bitCast(cfg.rms_norm_eps), @intCast(GDN_TREE_STACK_SLOTS), @as(u32, @intCast(sb.max_b)) | (@as(u32, @intCast(W)) << 16) };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_recur_wave.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.wave_qkv_silu.?.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.z_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_a.?.buf, ab_layer_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_b.?.buf, ab_layer_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.a_log_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.dt_bias_off)), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.gdn_norm_off)), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.gdn_states_bak.?.buf, s_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_states.?.buf, s_off, @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.gdn_branch_root.?.buf, @as(usize, 0), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_out.buf, @as(usize, 0), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims0)), @as(usize, 16), @as(usize, 11) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims1)), @as(usize, 16), @as(usize, 12) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&plan.gdn_ops)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 13) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&plan.orig_slot)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 14) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&plan.wave_out_idx)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 15) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = VH, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = VD, .h = 1, .d = 1 },
                });

                const o_in = if (attn_had) blk: {
                    self.dispatchFwht64(enc, self.gdn_out.buf, self.gdn_out_rot.buf, VAL, W);
                    break :blk self.gdn_out_rot.buf;
                } else self.gdn_out.buf;
                self.dispatchMatVec(enc, codecs.attn, o_in, layer_buf, @intCast(gl.out_proj.data_off), layer_buf, @intCast(gl.out_proj.sc_off), self.delta_buf.buf, VAL, @intCast(D), W);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), W);

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(gl.post_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), mlp_had, 0, W);
                const x_mlp = if (mlp_had) self.x_rot.buf else self.x_norm.buf;
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(gl.gate_proj.data_off), layer_buf, @intCast(gl.gate_proj.sc_off), self.mlp_gate.buf, @intCast(D), F, W);
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(gl.up_proj.data_off), layer_buf, @intCast(gl.up_proj.sc_off), self.mlp_up.buf, @intCast(D), F, W);
                const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_swiglu_fwht64.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = W, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });
                self.dispatchMatVec(enc, codecs.mlp, self.mlp_act.buf, layer_buf, @intCast(gl.down_proj.data_off), layer_buf, @intCast(gl.down_proj.sc_off), self.delta_buf.buf, F, @intCast(D), W);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), W);
            } else {
                const al = self.attn_lay;
                const a_idx = cfg.attnLayerIdx(l);
                const Q: u32 = @intCast(cfg.qDim());
                const QG: u32 = @intCast(cfg.qGateDim());
                const KV: u32 = @intCast(cfg.kvDim());
                const HD: u32 = cfg.head_dim;
                const kv_off = a_idx * self.max_seq * @as(usize, KV) * 2;

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.in_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), attn_had, 0, W);
                const x_attn = if (attn_had) self.x_rot.buf else self.x_norm.buf;
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.q_proj.data_off), layer_buf, @intCast(al.q_proj.sc_off), self.qg_raw.buf, @intCast(D), QG, W);
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.k_proj.data_off), layer_buf, @intCast(al.k_proj.sc_off), self.k_raw.buf, @intCast(D), KV, W);
                self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.v_proj.data_off), layer_buf, @intCast(al.v_proj.sc_off), self.v_raw.buf, @intCast(D), KV, W);

                const qk_d0 = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, cfg.rotary_dim };
                const qk_d1 = [4]u32{ @intCast(base_pos), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), @as(u32, @intCast(W)) | (@as(u32, @intCast(slot_base)) << 8) };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_qk_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_raw.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_raw.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.q_norm_off)), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.k_norm_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&depth_packed)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 11) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = W, .d = 1 },
                    mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
                });

                const gqa_d = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, @intCast(base_pos) };
                const tree_d = [4]u32{ @intCast(W), @intCast(slot_base + W - 1), 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_gqa_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.attn_out.buf, @as(usize, 0), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&tree_d)), @as(usize, 16), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&anc_arr)), @as(usize, @sizeOf([MAX_PREFILL_BATCH][4]u32)), @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = cfg.num_q_heads, .h = W, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                const o_in = if (attn_had) blk: {
                    self.dispatchFwht64(enc, self.attn_out.buf, self.attn_out_rot.buf, Q, W);
                    break :blk self.attn_out_rot.buf;
                } else self.attn_out.buf;
                self.dispatchMatVec(enc, codecs.attn, o_in, layer_buf, @intCast(al.o_proj.data_off), layer_buf, @intCast(al.o_proj.sc_off), self.delta_buf.buf, Q, @intCast(D), W);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), W);

                self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.post_norm_off), self.x_norm.buf, self.x_rot.buf, @intCast(D), mlp_had, 0, W);
                const x_mlp = if (mlp_had) self.x_rot.buf else self.x_norm.buf;
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.gate_proj.data_off), layer_buf, @intCast(al.gate_proj.sc_off), self.mlp_gate.buf, @intCast(D), F, W);
                self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.up_proj.data_off), layer_buf, @intCast(al.up_proj.sc_off), self.mlp_up.buf, @intCast(D), F, W);
                const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_swiglu_fwht64.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = W, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });
                self.dispatchMatVec(enc, codecs.mlp, self.mlp_act.buf, layer_buf, @intCast(al.down_proj.data_off), layer_buf, @intCast(al.down_proj.sc_off), self.delta_buf.buf, F, @intCast(D), W);
                self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, @intCast(D), W);
            }
        }
        self.encodeFinalLogitsTopKPinned(enc, W, temp, false);
        mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
        try self.submitAndWait(cb);
        const sum_ptr: [*]const NodeLogitSummary = @ptrCast(@alignCast(sb.verify_summary.?.bytes.ptr));
        return sum_ptr[0..W];
    }

    pub fn loadEmbedToken(self: *Qwen35MetalEngine, tok: u32, dst_f32: []f32) !void {
        if (tok >= self.hdr.cfg.vocab_size) return error.TokenOutOfRange;
        const D: usize = self.hdr.cfg.hidden_size;
        const row_d = self.embed_row_tmp.len;
        const has_sc = self.hdr.embed.sc_len > 0;
        const row_s: usize = if (has_sc) self.embed_sc_tmp.len else 0;
        const n_slots = self.embed_cache_toks.len;
        const slot: usize = @intCast(((tok *% 2654435761) >> 21) & (n_slots - 1));
        const d_sl = self.embed_cache_data[slot * row_d .. (slot + 1) * row_d];
        const s_sl: []u8 = if (has_sc) self.embed_cache_sc[slot * row_s .. (slot + 1) * row_s] else self.embed_cache_sc[0..0];

        if (self.embed_cache_toks[slot] != tok) {
            const d_off = self.hdr.embed.data_off + @as(u64, tok) * @as(u64, row_d);
            try preadExact(self.fd, d_sl, d_off);
            self.bytes_read += row_d;
            if (has_sc) {
                const s_off = self.hdr.embed.sc_off + @as(u64, tok) * @as(u64, row_s);
                try preadExact(self.fd, s_sl, s_off);
                self.bytes_read += row_s;
            }
            self.embed_cache_toks[slot] = tok;
        }
        try dequantRowF32(self.hdr.codecs.embed, D, d_sl, s_sl, dst_f32);
    }

    pub fn startFirstLayerPrefetch(self: *Qwen35MetalEngine) void {
        if (self.first_layers_prefetched != 0 or self.num_resident >= self.hdr.cfg.num_layers) return;
        const pf = self.prefetcher orelse return;
        const lb0: usize = @intCast(self.hdr.layerBytes(self.num_resident));
        if (self.num_resident + 1 < self.hdr.cfg.num_layers) {
            const lb1: usize = @intCast(self.hdr.layerBytes(self.num_resident + 1));
            pf.startDual(
                self.hdr.layer_offsets[self.num_resident],
                self.ping_pong[0].?.bytes[0..lb0],
                self.hdr.layer_offsets[self.num_resident + 1],
                self.ping_pong[1].?.bytes[0..lb1],
            );
            self.first_layers_prefetched = 2;
        } else {
            pf.start(self.hdr.layer_offsets[self.num_resident], self.ping_pong[0].?.bytes[0..lb0]);
            self.first_layers_prefetched = 1;
        }
    }

    pub fn drainFirstLayerPrefetch(self: *Qwen35MetalEngine) void {
        if (self.first_layers_prefetched == 0) return;
        self.first_layers_prefetched = 0;
        if (self.prefetcher) |pf| {
            pf.wait() catch |err| errPrint("[janus] prefetch drain err: {s}\n", .{@errorName(err)});
        }
    }

    pub fn dispatchMatVec(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        codec: roster.MatrixCodec,
        x_buf: mtl.Id,
        w_buf: mtl.Id,
        w_data_off: usize,
        w_sc_buf: mtl.Id,
        w_sc_off: usize,
        out_buf: mtl.Id,
        in_dim: u32,
        out_dim: u32,
        B: usize,
    ) void {
        self.dispatchMatVecXOff(enc, codec, x_buf, 0, w_buf, w_data_off, w_sc_buf, w_sc_off, out_buf, 0, in_dim, out_dim, B);
    }

    pub fn dispatchMatVecOutOff(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        codec: roster.MatrixCodec,
        x_buf: mtl.Id,
        w_buf: mtl.Id,
        w_data_off: usize,
        w_sc_buf: mtl.Id,
        w_sc_off: usize,
        out_buf: mtl.Id,
        out_elem_off: u32,
        in_dim: u32,
        out_dim: u32,
        B: usize,
    ) void {
        self.dispatchMatVecXOff(enc, codec, x_buf, 0, w_buf, w_data_off, w_sc_buf, w_sc_off, out_buf, out_elem_off, in_dim, out_dim, B);
    }

    pub fn dispatchMatVecXOff(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        codec: roster.MatrixCodec,
        x_buf: mtl.Id,
        x_byte_off: usize,
        w_buf: mtl.Id,
        w_data_off: usize,
        w_sc_buf: mtl.Id,
        w_sc_off: usize,
        out_buf: mtl.Id,
        out_elem_off: u32,
        in_dim: u32,
        out_dim: u32,
        B: usize,
    ) void {
        if (out_elem_off == 0 and B >= 4 and out_dim >= 64 and (out_dim & 63) == 0 and (in_dim & 31) == 0) {
            const use64 = (B > 32);
            const dims = [4]u32{ in_dim, out_dim, @intCast(B), 0 };
            const pso = if (use64) switch (codec) {
                .bf16 => self.p_mma64_bf16.pso,
                .q8 => self.p_mma64_q8.pso,
                .q4_had => self.p_mma64_q4.pso,
                .q3_had => self.p_mma64_q3.pso,
                .q2_had => self.p_mma64_q2.pso,
            } else switch (codec) {
                .bf16 => self.p_mma_bf16.pso,
                .q8 => self.p_mma_q8.pso,
                .q4_had => self.p_mma_q4.pso,
                .q3_had => self.p_mma_q3.pso,
                .q2_had => self.p_mma_q2.pso,
            };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_buf, x_byte_off, @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ w_buf, w_data_off, @as(usize, 1) });
            if (codec == .bf16) {
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 3) });
            } else {
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ w_sc_buf, w_sc_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 4) });
            }
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = @as(usize, out_dim) >> 6, .h = if (use64) ((B + 63) >> 6) else ((B + 31) >> 5), .d = 1 },
                mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
            });
            return;
        }
        const dims = [4]u32{ in_dim, out_dim, 0, out_elem_off };
        const pso = switch (codec) {
            .bf16 => self.p_mv_bf16.pso,
            .q8 => self.p_mv_q8.pso,
            .q4_had => self.p_mv_q4.pso,
            .q3_had => self.p_mv_q3.pso,
            .q2_had => self.p_mv_q2.pso,
        };
        const rows_per_tg: usize = switch (codec) {
            .q4_had => 32,
            else => 16,
        };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_buf, x_byte_off, @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ w_buf, w_data_off, @as(usize, 1) });
        if (codec == .bf16) {
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 3) });
        } else {
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ w_sc_buf, w_sc_off, @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_buf, @as(usize, 0), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 4) });
        }
        const tg_x = (@as(usize, out_dim) + rows_per_tg - 1) / rows_per_tg;
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = tg_x, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    pub fn dispatchRmsNorm(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        x_buf: mtl.Id,
        w_buf: mtl.Id,
        w_off: usize,
        out_buf: mtl.Id,
        out_rot_buf: mtl.Id,
        d: u32,
        do_fwht: bool,
        x_base_off: u32,
        B: usize,
    ) void {
        const dims = [4]u32{ d, @bitCast(self.hdr.cfg.rms_norm_eps), if (do_fwht) 1 else 0, x_base_off };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_rmsnorm.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ w_buf, w_off, @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_buf, @as(usize, 0), @as(usize, 2) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ out_rot_buf, @as(usize, 0), @as(usize, 3) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 4) });
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = 1, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    pub fn dispatchFwht64(self: *const Qwen35MetalEngine, enc: mtl.Id, x_in: mtl.Id, x_out: mtl.Id, dim: u32, B: usize) void {
        const dims = [4]u32{ dim, 0, 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_fwht64.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_in, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_out, @as(usize, 0), @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 2) });
        const n_blks = @as(usize, dim) / 64;
        const tg_x = (n_blks + 7) / 8;
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = tg_x, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    pub fn dispatchResidAdd(self: *const Qwen35MetalEngine, enc: mtl.Id, x_buf: mtl.Id, d_buf: mtl.Id, dim: u32, B: usize) void {
        const dims = [4]u32{ dim, 0, 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_resid_add.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ x_buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ d_buf, @as(usize, 0), @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 2) });
        const tg_x = (@as(usize, dim) + 255) / 256;
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = tg_x, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    fn dispatchCopyF32(self: *const Qwen35MetalEngine, enc: mtl.Id, src_buf: mtl.Id, dst_buf: mtl.Id, dst_byte_off: usize, count: u32) void {
        if (count == 0) return;
        const dims = [4]u32{ count, 0, 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_copy_f32.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ src_buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ dst_buf, dst_byte_off, @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&dims)), @as(usize, 16), @as(usize, 2) });
        const tg_x = (@as(usize, count) + 255) / 256;
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = tg_x, .h = 1, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    fn encodeLayer(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        l: usize,
        layer_buf: mtl.Id,
        B: usize,
        pos0: usize,
        capture_slot: ?usize,
        tree: ?*const TreeSpec,
    ) void {
        const cfg = self.hdr.cfg;
        const codecs = self.hdr.codecs;
        const D = cfg.hidden_size;
        const F = cfg.intermediate_size;
        const attn_had = codecs.attn.usesHadamard();
        const ab_had = codecs.gdn_ab.usesHadamard();
        const mlp_had = codecs.mlp.usesHadamard();

        if (!cfg.isFullAttn(l)) {
            const gl = self.gdn_lay;
            const g_idx = cfg.gdnLayerIdx(l);
            const C: u32 = @intCast(cfg.gdnConvDim());
            const VAL: u32 = @intCast(cfg.gdnValDim());
            const VH: u32 = cfg.gdn_num_v_heads;
            const KD: u32 = cfg.gdn_head_k_dim;
            const VD: u32 = cfg.gdn_head_v_dim;

            // 1. input_layernorm (+ optional FWHT-64)
            self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(gl.in_norm_off), self.x_norm.buf, self.x_rot.buf, D, attn_had or ab_had, 0, B);
            const x_attn = if (attn_had) self.x_rot.buf else self.x_norm.buf;
            const x_ab = if (ab_had) self.x_rot.buf else self.x_norm.buf;

            // 2. QKV, Z, A, B projections
            self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(gl.in_proj_qkv.data_off), layer_buf, @intCast(gl.in_proj_qkv.sc_off), self.qkv_raw.buf, D, C, B);
            self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(gl.in_proj_z.data_off), layer_buf, @intCast(gl.in_proj_z.sc_off), self.z_buf.buf, D, VAL, B);
            self.dispatchMatVec(enc, codecs.gdn_ab, x_ab, layer_buf, @intCast(gl.in_proj_a.data_off), layer_buf, @intCast(gl.in_proj_a.sc_off), self.a_buf.buf, D, VH, B);
            self.dispatchMatVec(enc, codecs.gdn_ab, x_ab, layer_buf, @intCast(gl.in_proj_b.data_off), layer_buf, @intCast(gl.in_proj_b.sc_off), self.b_buf.buf, D, VH, B);

            // 2b. Optional speculative GDN projection capture inside the SAME compute encoder!
            if (capture_slot) |slot0| {
                const sb = self.spec_bufs.?;
                const qkv_off = (g_idx * sb.max_b + slot0) * @as(usize, C) * 4;
                const ab_off = (g_idx * sb.max_b + slot0) * @as(usize, VH) * 4;
                self.dispatchCopyF32(enc, self.qkv_raw.buf, sb.verify_qkv.?.buf, qkv_off, @intCast(B * @as(usize, C)));
                self.dispatchCopyF32(enc, self.a_buf.buf, sb.verify_a.?.buf, ab_off, @intCast(B * @as(usize, VH)));
                self.dispatchCopyF32(enc, self.b_buf.buf, sb.verify_b.?.buf, ab_off, @intCast(B * @as(usize, VH)));
            }

            // 3. Causal depthwise conv1d (L=4) + SiLU & 4. Fused GDN recurrence
            const conv_state_off = g_idx * @as(usize, C) * 3 * 4;
            const s_off = g_idx * @as(usize, VH) * @as(usize, KD) * @as(usize, VD) * 4;
            const r_dims0 = [4]u32{ cfg.gdn_num_k_heads, VH, KD, VD };
            if (tree) |ts| {
                const conv_dims = [4]u32{ C, @intCast(B), 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_conv_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.conv_w_off)), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_conv_states.?.buf, conv_state_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_silu.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&conv_dims)), @as(usize, 16), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&ts.parent)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, C) + 255) / 256, .h = B, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                const r_dims1 = [4]u32{ @intCast(B), @bitCast(cfg.rms_norm_eps), @intCast(GDN_TREE_STACK_SLOTS), 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_recur_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_silu.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.z_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.a_buf.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.b_buf.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.a_log_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.dt_bias_off)), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.gdn_norm_off)), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_states.?.buf, s_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.spec_bufs.?.gdn_branch_root.?.buf, @as(usize, 0), @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_out.buf, @as(usize, 0), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims0)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims1)), @as(usize, 16), @as(usize, 11) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&ts.gdn_ops)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 12) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = VH, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = VD, .h = 1, .d = 1 },
                });
            } else {
                const conv_dims = [4]u32{ C, @intCast(B), 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_conv.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.conv_w_off)), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_conv_states.?.buf, conv_state_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_silu.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&conv_dims)), @as(usize, 16), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = (@as(usize, C) + 255) / 256, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });

                const r_dims1 = [4]u32{ @intCast(B), @bitCast(cfg.rms_norm_eps), 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_gdn_recur.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qkv_silu.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.z_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.a_buf.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.b_buf.buf, @as(usize, 0), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.a_log_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.dt_bias_off)), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(gl.gdn_norm_off)), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_states.?.buf, s_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.gdn_out.buf, @as(usize, 0), @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims0)), @as(usize, 16), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&r_dims1)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = VH, .h = 1, .d = 1 },
                    mtl.MTLSize{ .w = VD, .h = 1, .d = 1 },
                });
            }

            // 5. out_proj (+ FWHT-64 if attn_had) + residual add
            const o_in = if (attn_had) blk: {
                self.dispatchFwht64(enc, self.gdn_out.buf, self.gdn_out_rot.buf, VAL, B);
                break :blk self.gdn_out_rot.buf;
            } else self.gdn_out.buf;
            self.dispatchMatVec(enc, codecs.attn, o_in, layer_buf, @intCast(gl.out_proj.data_off), layer_buf, @intCast(gl.out_proj.sc_off), self.delta_buf.buf, VAL, D, B);
            self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, D, B);

            // 6. Post-attention norm + SwiGLU MLP + residual add
            self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(gl.post_norm_off), self.x_norm.buf, self.x_rot.buf, D, mlp_had, 0, B);
            const x_mlp = if (mlp_had) self.x_rot.buf else self.x_norm.buf;
            self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(gl.gate_proj.data_off), layer_buf, @intCast(gl.gate_proj.sc_off), self.mlp_gate.buf, D, F, B);
            self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(gl.up_proj.data_off), layer_buf, @intCast(gl.up_proj.sc_off), self.mlp_up.buf, D, F, B);
            const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_swiglu_fwht64.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = B, .d = 1 },
                mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
            });
            self.dispatchMatVec(enc, codecs.mlp, self.mlp_act.buf, layer_buf, @intCast(gl.down_proj.data_off), layer_buf, @intCast(gl.down_proj.sc_off), self.delta_buf.buf, F, D, B);
            self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, D, B);
        } else {
            const al = self.attn_lay;
            const a_idx = cfg.attnLayerIdx(l);
            const Q: u32 = @intCast(cfg.qDim());
            const QG: u32 = @intCast(cfg.qGateDim());
            const KV: u32 = @intCast(cfg.kvDim());
            const HD: u32 = cfg.head_dim;
            const kv_off = a_idx * self.max_seq * @as(usize, KV) * 2;

            // 1. input_layernorm (+ FWHT-64)
            self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.in_norm_off), self.x_norm.buf, self.x_rot.buf, D, attn_had, 0, B);
            const x_attn = if (attn_had) self.x_rot.buf else self.x_norm.buf;

            // 2. Q(+Gate), K, V projections
            self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.q_proj.data_off), layer_buf, @intCast(al.q_proj.sc_off), self.qg_raw.buf, D, QG, B);
            self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.k_proj.data_off), layer_buf, @intCast(al.k_proj.sc_off), self.k_raw.buf, D, KV, B);
            self.dispatchMatVec(enc, codecs.attn, x_attn, layer_buf, @intCast(al.v_proj.data_off), layer_buf, @intCast(al.v_proj.sc_off), self.v_raw.buf, D, KV, B);

            // 3. De-interleave [Q, Gate], Q/K RMSNorm, Partial NeoX RoPE, FP16 KV cache store
            // & 4. Causal GQA Softmax + Sigmoid Output Gate (linear OR Fork-Tree!)
            const qk_d0 = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, cfg.rotary_dim };
            const gqa_d = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, @intCast(pos0) };
            if (tree) |ts| {
                const qk_d1 = [4]u32{ @intCast(pos0), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), @intCast(B) };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_qk_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_raw.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_raw.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.q_norm_off)), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.k_norm_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&ts.depth)), @as(usize, MAX_PREFILL_BATCH), @as(usize, 11) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = B, .d = 1 },
                    mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
                });

                const tree_d = [4]u32{ @intCast(B), 0, 0, 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_gqa_tree.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.attn_out.buf, @as(usize, 0), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&tree_d)), @as(usize, 16), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&ts.anc_mask)), @as(usize, @sizeOf([MAX_PREFILL_BATCH][4]u32)), @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = cfg.num_q_heads, .h = B, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });
            } else {
                const qk_d1 = [4]u32{ @intCast(pos0), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), 0 };
                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_qk.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_raw.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_raw.buf, @as(usize, 0), @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.q_norm_off)), @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ layer_buf, @as(usize, @intCast(al.k_norm_off)), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 7) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 8) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = B, .d = 1 },
                    mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
                });

                mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_attn_gqa.pso});
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.q_buf.buf, @as(usize, 0), @as(usize, 0) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.?.buf, kv_off, @as(usize, 2) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.?.buf, kv_off, @as(usize, 3) });
                mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.attn_out.buf, @as(usize, 0), @as(usize, 4) });
                mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
                mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                    mtl.MTLSize{ .w = cfg.num_q_heads, .h = B, .d = 1 },
                    mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
                });
            }

            // 5. o_proj (+ FWHT-64 if attn_had) + residual add
            const o_in = if (attn_had) blk: {
                self.dispatchFwht64(enc, self.attn_out.buf, self.attn_out_rot.buf, Q, B);
                break :blk self.attn_out_rot.buf;
            } else self.attn_out.buf;
            self.dispatchMatVec(enc, codecs.attn, o_in, layer_buf, @intCast(al.o_proj.data_off), layer_buf, @intCast(al.o_proj.sc_off), self.delta_buf.buf, Q, D, B);
            self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, D, B);

            // 6. Post-attention norm + SwiGLU MLP + residual add
            self.dispatchRmsNorm(enc, self.x_resid.buf, layer_buf, @intCast(al.post_norm_off), self.x_norm.buf, self.x_rot.buf, D, mlp_had, 0, B);
            const x_mlp = if (mlp_had) self.x_rot.buf else self.x_norm.buf;
            self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.gate_proj.data_off), layer_buf, @intCast(al.gate_proj.sc_off), self.mlp_gate.buf, D, F, B);
            self.dispatchMatVec(enc, codecs.mlp, x_mlp, layer_buf, @intCast(al.up_proj.data_off), layer_buf, @intCast(al.up_proj.sc_off), self.mlp_up.buf, D, F, B);
            const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_swiglu_fwht64.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = B, .d = 1 },
                mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
            });
            self.dispatchMatVec(enc, codecs.mlp, self.mlp_act.buf, layer_buf, @intCast(al.down_proj.data_off), layer_buf, @intCast(al.down_proj.sc_off), self.delta_buf.buf, F, D, B);
            self.dispatchResidAdd(enc, self.x_resid.buf, self.delta_buf.buf, D, B);
        }
    }

    fn encodeFinalNormForLmHead(self: *const Qwen35MetalEngine, enc: mtl.Id, B: usize, last_only: bool) void {
        const cfg = self.hdr.cfg;
        const D = cfg.hidden_size;
        const lm_had = self.hdr.codecs.lm_head.usesHadamard();
        if (last_only) {
            const last_off: u32 = @intCast((B - 1) * @as(usize, D));
            self.dispatchRmsNorm(enc, self.x_resid.buf, self.final_norm_buf.buf, 0, self.x_norm.buf, self.x_rot.buf, D, lm_had, last_off, 1);
        } else {
            self.dispatchRmsNorm(enc, self.x_resid.buf, self.final_norm_buf.buf, 0, self.x_norm.buf, self.x_rot.buf, D, lm_had, 0, B);
        }
    }

    pub fn dispatchTopKChunk(
        self: *const Qwen35MetalEngine,
        enc: mtl.Id,
        B: usize,
        v0: usize,
        v_len: usize,
        temp: f32,
        has_children: bool,
    ) void {
        const sb = self.spec_bufs.?;
        const inv_temp: f32 = if (temp > 1.0e-5) (1.0 / temp) else 1.0;
        const d0 = [4]u32{ @intCast(v0), @intCast(v_len), @intCast(B), if (v0 == 0) 1 else 0 };
        const d1 = [4]u32{ @bitCast(inv_temp), if (has_children) 1 else 0, 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{self.p_logits_topk.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_logits.?.buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_child_toks.?.buf, @as(usize, 0), @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ sb.verify_summary.?.buf, @as(usize, 0), @as(usize, 2) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&d0)), @as(usize, 16), @as(usize, 3) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&d1)), @as(usize, 16), @as(usize, 4) });
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = B, .h = 1, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
    }

    /// Projects row `row_idx` of `self.x_norm`/`self.x_rot` through pinned `lm_head` into `self.logits_buf`.
    pub fn encodeLmHeadRowOnCurrentNorm(self: *const Qwen35MetalEngine, enc: mtl.Id, row_idx: usize) void {
        const cfg = self.hdr.cfg;
        const D = cfg.hidden_size;
        const lm_had = self.hdr.codecs.lm_head.usesHadamard();
        const lm_in = if (lm_had) self.x_rot.buf else self.x_norm.buf;
        const lm_d = self.lm_head_data.?.buf;
        const sc_buf = if (self.lm_head_sc) |sb| sb.buf else lm_d;
        const x_byte_off = row_idx * @as(usize, D) * 4;
        self.dispatchMatVecXOff(enc, self.hdr.codecs.lm_head, lm_in, x_byte_off, lm_d, 0, sc_buf, 0, self.logits_buf.buf, 0, D, cfg.vocab_size, 1);
    }

    /// Projects all `B` rows of `self.x_norm`/`self.x_rot` through pinned `lm_head` into `spec_bufs.verify_summary[0..B]`.
    pub fn encodeLmHeadTopKOnCurrentNorm(self: *const Qwen35MetalEngine, enc: mtl.Id, B: usize, temp: f32, has_children: bool) void {
        const cfg = self.hdr.cfg;
        const D = cfg.hidden_size;
        const V: usize = cfg.vocab_size;
        const lm_had = self.hdr.codecs.lm_head.usesHadamard();
        const lm_in = if (lm_had) self.x_rot.buf else self.x_norm.buf;
        const lm_d = self.lm_head_data.?.buf;
        const sc_buf = if (self.lm_head_sc) |sb| sb.buf else lm_d;
        const row_d: usize = @intCast(matrixDataBytesU64(1, D, self.hdr.codecs.lm_head) catch unreachable);
        const row_s: usize = @intCast(matrixScaleBytesU64(1, D, self.hdr.codecs.lm_head) catch unreachable);
        const sb = self.spec_bufs.?;

        var v0: usize = 0;
        while (v0 < V) {
            const v_len = @min(self.lm_chunk_rows, V - v0);
            self.dispatchMatVec(
                enc,
                self.hdr.codecs.lm_head,
                lm_in,
                lm_d,
                v0 * row_d,
                sc_buf,
                v0 * row_s,
                sb.verify_logits.?.buf,
                D,
                @intCast(v_len),
                B,
            );
            self.dispatchTopKChunk(enc, B, v0, v_len, temp, has_children);
            v0 += v_len;
        }
    }

    fn encodeFinalLogits(self: *const Qwen35MetalEngine, enc: mtl.Id, B: usize, capture_all_h: bool) void {
        if (capture_all_h) {
            self.encodeFinalNormForLmHead(enc, B, false);
            self.encodeLmHeadRowOnCurrentNorm(enc, B - 1);
            return;
        }
        self.encodeFinalNormForLmHead(enc, B, true);
        self.encodeLmHeadRowOnCurrentNorm(enc, 0);
    }

    fn encodeFinalLogitsAll(self: *const Qwen35MetalEngine, enc: mtl.Id, B: usize) void {
        const cfg = self.hdr.cfg;
        const D = cfg.hidden_size;
        const lm_had = self.hdr.codecs.lm_head.usesHadamard();
        self.encodeFinalNormForLmHead(enc, B, false);
        const lm_in = if (lm_had) self.x_rot.buf else self.x_norm.buf;
        const lm_d = self.lm_head_data.?.buf;
        const sc_buf = if (self.lm_head_sc) |sb| sb.buf else lm_d;
        self.dispatchMatVec(enc, self.hdr.codecs.lm_head, lm_in, lm_d, 0, sc_buf, 0, self.spec_bufs.?.verify_logits.?.buf, D, cfg.vocab_size, B);
    }

    fn encodeFinalLogitsTopKPinned(self: *const Qwen35MetalEngine, enc: mtl.Id, B: usize, temp: f32, has_children: bool) void {
        self.encodeFinalNormForLmHead(enc, B, false);
        self.encodeLmHeadTopKOnCurrentNorm(enc, B, temp, has_children);
    }

    fn startLmHeadChunkPrefetch(
        self: *Qwen35MetalEngine,
        pf: *LayerPrefetcher,
        slot: usize,
        v0: usize,
        v_len: usize,
        row_d: usize,
        row_s: usize,
    ) usize {
        const d_bytes = v_len * row_d;
        const s_bytes = v_len * row_s;
        const sc_buf_off = (d_bytes + INTRA_ALIGN - 1) & ~(INTRA_ALIGN - 1);
        const slot_bytes = self.ping_pong[slot].?.bytes;
        const d_off = self.hdr.lm_head.data_off + @as(u64, v0) * @as(u64, row_d);
        if (s_bytes > 0) {
            const s_off = self.hdr.lm_head.sc_off + @as(u64, v0) * @as(u64, row_s);
            pf.startDual(d_off, slot_bytes[0..d_bytes], s_off, slot_bytes[sc_buf_off .. sc_buf_off + s_bytes]);
        } else {
            pf.start(d_off, slot_bytes[0..d_bytes]);
        }
        self.bytes_read += d_bytes + s_bytes;
        return sc_buf_off;
    }

    fn runStreamedLmHead(
        self: *Qwen35MetalEngine,
        B: usize,
        logits_mode: LogitsMode,
        summary_temp: f32,
        has_children: bool,
        first_slot: usize,
        first_already_started: bool,
        last_row_byte_off: usize,
    ) !void {
        const cfg = self.hdr.cfg;
        const D = cfg.hidden_size;
        const V: usize = cfg.vocab_size;
        const lm_had = self.hdr.codecs.lm_head.usesHadamard();
        const lm_in = if (lm_had) self.x_rot.buf else self.x_norm.buf;
        const row_d: usize = @intCast(try matrixDataBytesU64(1, D, self.hdr.codecs.lm_head));
        const row_s: usize = @intCast(try matrixScaleBytesU64(1, D, self.hdr.codecs.lm_head));
        const pf = self.prefetcher.?;

        var pf_inflight = first_already_started;
        defer if (pf_inflight) {
            pf.wait() catch |err| errPrint("[janus] lm_head prefetch drain err: {s}\n", .{@errorName(err)});
        };

        var cur_slot = first_slot;
        var v0: usize = 0;
        const first_v_len = @min(self.lm_chunk_rows, V);
        var cur_sc_off: usize = (first_v_len * row_d + INTRA_ALIGN - 1) & ~(INTRA_ALIGN - 1);

        if (!first_already_started) {
            const t_io0 = roster.monotonicNs();
            cur_sc_off = self.startLmHeadChunkPrefetch(pf, cur_slot, 0, first_v_len, row_d, row_s);
            try pf.wait();
            self.io_ns += roster.monotonicNs() -| t_io0;
        } else {
            const t_io0 = roster.monotonicNs();
            pf_inflight = false;
            try pf.wait();
            self.io_ns += roster.monotonicNs() -| t_io0;
        }

        while (v0 < V) {
            const v_len = @min(self.lm_chunk_rows, V - v0);
            const next_v0 = v0 + v_len;
            const has_next = (next_v0 < V);
            const next_slot = cur_slot ^ 1;
            var next_sc_off: usize = 0;

            const t_io0 = roster.monotonicNs();
            if (has_next) {
                const next_v_len = @min(self.lm_chunk_rows, V - next_v0);
                next_sc_off = self.startLmHeadChunkPrefetch(pf, next_slot, next_v0, next_v_len, row_d, row_s);
                pf_inflight = true;
            }

            const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            const pp_buf = self.ping_pong[cur_slot].?.buf;
            const sc_off_eff: usize = if (row_s > 0) cur_sc_off else 0;

            switch (logits_mode) {
                .none => {},
                .last => {
                    self.dispatchMatVecXOff(enc, self.hdr.codecs.lm_head, lm_in, last_row_byte_off, pp_buf, 0, pp_buf, sc_off_eff, self.logits_buf.buf, @intCast(v0), D, @intCast(v_len), 1);
                },
                .all_verify => {
                    if (v0 != 0 or v_len != V) return error.InvalidBatchSize;
                    self.dispatchMatVec(enc, self.hdr.codecs.lm_head, lm_in, pp_buf, 0, pp_buf, sc_off_eff, self.spec_bufs.?.verify_logits.?.buf, D, @intCast(v_len), B);
                },
                .topk_summary => {
                    self.dispatchMatVec(enc, self.hdr.codecs.lm_head, lm_in, pp_buf, 0, pp_buf, sc_off_eff, self.spec_bufs.?.verify_logits.?.buf, D, @intCast(v_len), B);
                    self.dispatchTopKChunk(enc, B, v0, v_len, summary_temp, has_children);
                },
            }
            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});

            const gpu_res = self.submitAndWait(cb);
            if (has_next) {
                pf_inflight = false;
                const wait_res = pf.wait();
                self.io_ns += roster.monotonicNs() -| t_io0;
                try gpu_res;
                try wait_res;
            } else {
                try gpu_res;
            }

            v0 = next_v0;
            cur_slot = next_slot;
            cur_sc_off = next_sc_off;
        }
    }

    pub fn submitAndWait(self: *Qwen35MetalEngine, cb: mtl.Id) !void {
        const tg0 = roster.monotonicNs();
        mtl.msgSel(void, cb, mtl.sels.commit, .{});
        mtl.msgSel(void, cb, mtl.sels.waitUntilCompleted, .{});
        self.gpu_ns += roster.monotonicNs() -| tg0;
        const st_code = mtl.msgSel(usize, cb, mtl.sels.status, .{});
        if (st_code != 4) return error.MetalCommandBufferError;
    }

    const LogitsMode = enum { none, last, all_verify, topk_summary };

    fn stepBatchInternal(
        self: *Qwen35MetalEngine,
        tokens: []const u32,
        logits_mode: LogitsMode,
        capture_slot: ?usize,
        tree: ?*const TreeSpec,
        summary_temp: f32,
        has_children: bool,
        capture_all_h: bool,
    ) ![]const f32 {
        errdefer self.drainFirstLayerPrefetch();
        const B = tokens.len;
        if (B == 0 or B > self.max_batch or B > MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        if (self.cur_pos + B > self.max_seq) return error.ContextOverflow;
        if (capture_slot) |s0| {
            const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
            if (s0 + B > sb.max_b) return error.InvalidBatchSize;
        }
        if (logits_mode == .all_verify or logits_mode == .topk_summary) {
            const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
            if (sb.verify_logits == null or B > sb.logits_cap or (logits_mode == .all_verify and !sb.with_logits)) return error.InvalidBatchSize;
            if (logits_mode == .all_verify and self.hdr.cfg.vocab_size > self.lm_chunk_rows) return error.InvalidBatchSize;
        }
        if (tree) |ts| {
            if (ts.num_nodes != B or ts.max_stack > GDN_TREE_STACK_SLOTS) return error.InvalidBatchSize;
            const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
            if (self.hdr.cfg.numGdnLayers() > 0 and sb.gdn_branch_root == null) return error.SpecVerifyNotEnabled;
        }

        const cfg = self.hdr.cfg;
        const D: usize = cfg.hidden_size;
        const pos0 = self.cur_pos;

        // 1. O(1) NVMe embed row lookup into UMA `x_resid[0 .. B*D]`
        const t_emb0 = roster.monotonicNs();
        const x_f32: [*]f32 = @ptrCast(@alignCast(self.x_resid.bytes.ptr));
        for (tokens, 0..) |tok, b| {
            try self.loadEmbedToken(tok, x_f32[b * D .. (b + 1) * D]);
        }
        self.io_ns += roster.monotonicNs() -| t_emb0;

        const pool = mtl.poolPush();
        defer mtl.poolPop(pool);

        const n_layers: usize = cfg.num_layers;
        const n_res = self.num_resident;

        // 2. Fast path: 100% GPU resident layers (and pinned lm_head if computing logits)
        if (n_res == n_layers) {
            const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            for (0..n_layers) |l| self.encodeLayer(enc, l, self.resident_layers[l].buf, B, pos0, capture_slot, tree);
            if (!self.stream_lm_head) {
                switch (logits_mode) {
                    .none => if (capture_all_h) self.encodeFinalNormForLmHead(enc, B, false),
                    .last => self.encodeFinalLogits(enc, B, capture_all_h),
                    .all_verify => self.encodeFinalLogitsAll(enc, B),
                    .topk_summary => self.encodeFinalLogitsTopKPinned(enc, B, summary_temp, has_children),
                }
            } else if (logits_mode != .none) {
                self.encodeFinalNormForLmHead(enc, B, logits_mode == .last and !capture_all_h);
            } else if (capture_all_h) {
                self.encodeFinalNormForLmHead(enc, B, false);
            }
            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
            try self.submitAndWait(cb);
            if (self.stream_lm_head and logits_mode != .none) {
                const last_off = if (logits_mode == .last and capture_all_h) (B - 1) * D * 4 else 0;
                try self.runStreamedLmHead(B, logits_mode, summary_temp, has_children, 0, false, last_off);
            }
            self.cur_pos += B;
            if (logits_mode == .all_verify) {
                const vlg: [*]const f32 = @ptrCast(@alignCast(self.spec_bufs.?.verify_logits.?.bytes.ptr));
                return vlg[0 .. B * @as(usize, cfg.vocab_size)];
            }
            const lg: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.bytes.ptr));
            return lg[0..cfg.vocab_size];
        }

        // 3. Hybrid Resident Prefix + 2-Slot Ping-Pong NVMe Streaming (`GPU || NVMe` overlap!)
        const pf = self.prefetcher.?;
        var pf_inflight = false;
        defer if (pf_inflight) {
            pf.wait() catch |err| errPrint("[janus] prefetch drain err: {s}\n", .{@errorName(err)});
        };

        const first_stream_bytes: usize = @intCast(self.hdr.layerBytes(n_res));
        const t_pf0 = roster.monotonicNs();
        var next_already_ready = false;
        var next_already_inflight = false;
        if (self.first_layers_prefetched > 0) {
            const pre_n = self.first_layers_prefetched;
            self.first_layers_prefetched = 0;
            self.bytes_read += first_stream_bytes;
            if (pre_n == 2) self.bytes_read += @intCast(self.hdr.layerBytes(n_res + 1));
            try pf.wait();
            if (pre_n == 2) {
                next_already_ready = true;
            }
            if (n_res > 0) {
                if (!next_already_ready and n_res + 1 < n_layers) {
                    const nb1: usize = @intCast(self.hdr.layerBytes(n_res + 1));
                    pf_inflight = true;
                    pf.start(self.hdr.layer_offsets[n_res + 1], self.ping_pong[1].?.bytes[0..nb1]);
                    self.bytes_read += nb1;
                    next_already_inflight = true;
                }
                const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
                const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
                for (0..n_res) |l| self.encodeLayer(enc, l, self.resident_layers[l].buf, B, pos0, capture_slot, tree);
                mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
                try self.submitAndWait(cb);
            }
            self.io_ns += roster.monotonicNs() -| t_pf0;
        } else {
            pf_inflight = true;
            pf.start(self.hdr.layer_offsets[n_res], self.ping_pong[0].?.bytes[0..first_stream_bytes]);
            self.bytes_read += first_stream_bytes;

            if (n_res > 0) {
                const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
                const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
                for (0..n_res) |l| self.encodeLayer(enc, l, self.resident_layers[l].buf, B, pos0, capture_slot, tree);
                mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
                try self.submitAndWait(cb);
            }
            pf_inflight = false;
            try pf.wait();
            self.io_ns += roster.monotonicNs() -| t_pf0;
        }

        const lm_row_d: usize = @intCast(try matrixDataBytesU64(1, D, self.hdr.codecs.lm_head));
        const lm_row_s: usize = @intCast(try matrixScaleBytesU64(1, D, self.hdr.codecs.lm_head));
        var lm_first_slot: usize = 0;
        var lm_first_started = false;

        var s_idx: usize = 0;
        var l: usize = n_res;
        while (l < n_layers) : ({
            l += 1;
            s_idx += 1;
        }) {
            const cur_slot = s_idx & 1;
            const next_slot = cur_slot ^ 1;
            const has_next = (l + 1) < n_layers;

            const t_io0 = roster.monotonicNs();
            var need_wait_next = false;
            if (has_next) {
                if (next_already_ready) {
                    next_already_ready = false;
                } else if (next_already_inflight) {
                    next_already_inflight = false;
                    need_wait_next = true;
                } else {
                    const nb: usize = @intCast(self.hdr.layerBytes(l + 1));
                    pf_inflight = true;
                    pf.start(self.hdr.layer_offsets[l + 1], self.ping_pong[next_slot].?.bytes[0..nb]);
                    self.bytes_read += nb;
                    need_wait_next = true;
                }
            } else if (self.stream_lm_head and logits_mode != .none) {
                // Overlap lm_head chunk 0 NVMe read with the final layer's GPU execution!
                const v_len0 = @min(self.lm_chunk_rows, @as(usize, cfg.vocab_size));
                _ = self.startLmHeadChunkPrefetch(pf, next_slot, 0, v_len0, lm_row_d, lm_row_s);
                pf_inflight = true;
                lm_first_slot = next_slot;
                lm_first_started = true;
            }

            const cb = mtl.msgSel(mtl.Id, self.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            self.encodeLayer(enc, l, self.ping_pong[cur_slot].?.buf, B, pos0, capture_slot, tree);
            if (!has_next) {
                if (!self.stream_lm_head) {
                    switch (logits_mode) {
                        .none => if (capture_all_h) self.encodeFinalNormForLmHead(enc, B, false),
                        .last => self.encodeFinalLogits(enc, B, capture_all_h),
                        .all_verify => self.encodeFinalLogitsAll(enc, B),
                        .topk_summary => self.encodeFinalLogitsTopKPinned(enc, B, summary_temp, has_children),
                    }
                } else if (logits_mode != .none) {
                    self.encodeFinalNormForLmHead(enc, B, logits_mode == .last and !capture_all_h);
                } else if (capture_all_h) {
                    self.encodeFinalNormForLmHead(enc, B, false);
                }
            }
            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});

            const gpu_res = self.submitAndWait(cb);
            if (need_wait_next) {
                pf_inflight = false;
                const wait_res = pf.wait();
                self.io_ns += roster.monotonicNs() -| t_io0;
                try gpu_res;
                try wait_res;
            } else {
                try gpu_res;
            }
        }

        if (self.stream_lm_head and logits_mode != .none) {
            pf_inflight = false; // ownership transferred to runStreamedLmHead
            const last_off = if (logits_mode == .last and capture_all_h) (B - 1) * D * 4 else 0;
            try self.runStreamedLmHead(B, logits_mode, summary_temp, has_children, lm_first_slot, lm_first_started, last_off);
        }

        self.cur_pos += B;
        if (logits_mode == .all_verify) {
            const vlg: [*]const f32 = @ptrCast(@alignCast(self.spec_bufs.?.verify_logits.?.bytes.ptr));
            return vlg[0 .. B * @as(usize, cfg.vocab_size)];
        }
        const lg: [*]const f32 = @ptrCast(@alignCast(self.logits_buf.bytes.ptr));
        return lg[0..cfg.vocab_size];
    }

    /// Runs `1 <= tokens.len <= self.max_batch` tokens through all layers in a single NVMe sweep!
    pub fn stepBatch(self: *Qwen35MetalEngine, tokens: []const u32, compute_logits: bool) ![]const f32 {
        return self.stepBatchInternal(tokens, if (compute_logits) .last else .none, null, null, 1.0, false, false);
    }

    /// Returns a read-only slice over the first `B` post-`final_norm` hidden vectors `[B * D]` in `self.x_norm`.
    pub fn lastNormHiddenSlice(self: *const Qwen35MetalEngine, B: usize) []const f32 {
        const D: usize = self.hdr.cfg.hidden_size;
        const ptr: [*]const f32 = @ptrCast(@alignCast(self.x_norm.bytes.ptr));
        return ptr[0 .. B * D];
    }

    /// Single NVMe sweep speculative verify: snapshots GDN base state, runs `B = tokens.len` tokens,
    /// caches GDN projections for `<5 ms` Zero-NVMe rollback, and returns ALL `B * vocab_size` logits (small V)!
    pub fn stepBatchVerify(self: *Qwen35MetalEngine, tokens: []const u32) ![]const f32 {
        try self.captureBaseSnapshot();
        return self.stepBatchInternal(tokens, .all_verify, 0, null, 1.0, false, false);
    }

    /// Single NVMe sweep Arbitrary-Topology Tree verify returning full `[B, V]` logits (when `V <= lm_chunk_rows`).
    pub fn stepBatchVerifyTree(self: *Qwen35MetalEngine, tokens: []const u32, tree: *const TreeSpec) ![]const f32 {
        try self.captureBaseSnapshot();
        return self.stepBatchInternal(tokens, .all_verify, 0, tree, 1.0, false, false);
    }

    /// Single NVMe sweep Arbitrary-Topology Tree verify (`B <= 128`, ANY `V`, pinned OR streamed `lm_head`):
    /// computes exact GPU Top-32 + `child_logits[8]` + full-vocab `sum_exp` summaries (`38 KiB` UMA output)!
    pub fn stepBatchVerifyTreeSummary(
        self: *Qwen35MetalEngine,
        tokens: []const u32,
        tree: *const TreeSpec,
        child_toks: ?[]const [MAX_NODE_CHILDREN]u32,
        temp: f32,
    ) ![]const NodeLogitSummary {
        const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
        const B = tokens.len;
        if (B == 0 or B > sb.logits_cap or B > self.max_batch) return error.InvalidBatchSize;
        const has_ch = (child_toks != null);
        if (child_toks) |ct| {
            if (ct.len < B) return error.InvalidBatchSize;
            const dst: [*][MAX_NODE_CHILDREN]u32 = @ptrCast(@alignCast(sb.verify_child_toks.?.bytes.ptr));
            for (0..B) |i| dst[i] = ct[i];
        }
        try self.captureBaseSnapshot();
        _ = try self.stepBatchInternal(tokens, .topk_summary, 0, tree, temp, has_ch, false);
        const sum_ptr: [*]const NodeLogitSummary = @ptrCast(@alignCast(sb.verify_summary.?.bytes.ptr));
        return sum_ptr[0..B];
    }

    /// Single NVMe sweep Linear verify returning GPU Top-32 + exact draft child logit summaries (works at ANY `B <= 128`!).
    pub fn stepBatchVerifySummary(
        self: *Qwen35MetalEngine,
        tokens: []const u32,
        child_toks: ?[]const [MAX_NODE_CHILDREN]u32,
        temp: f32,
    ) ![]const NodeLogitSummary {
        const sb = self.spec_bufs orelse return error.SpecVerifyNotEnabled;
        const B = tokens.len;
        if (B == 0 or B > sb.logits_cap or B > self.max_batch) return error.InvalidBatchSize;
        const has_ch = (child_toks != null);
        if (child_toks) |ct| {
            if (ct.len < B) return error.InvalidBatchSize;
            const dst: [*][MAX_NODE_CHILDREN]u32 = @ptrCast(@alignCast(sb.verify_child_toks.?.bytes.ptr));
            for (0..B) |i| dst[i] = ct[i];
        }
        try self.captureBaseSnapshot();
        _ = try self.stepBatchInternal(tokens, .topk_summary, 0, null, temp, has_ch, false);
        const sum_ptr: [*]const NodeLogitSummary = @ptrCast(@alignCast(sb.verify_summary.?.bytes.ptr));
        return sum_ptr[0..B];
    }

    /// Single-token drafter step that captures GDN projections at `slot_idx` for exact drafter rollback.
    pub fn stepTokenCaptureSpec(self: *Qwen35MetalEngine, tok: u32, slot_idx: usize) ![]const f32 {
        return self.stepBatchInternal(&[_]u32{tok}, .last, slot_idx, null, 1.0, false, false);
    }

    pub fn prefillTokens(self: *Qwen35MetalEngine, tokens: []const u32, compute_last_logits: bool) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < tokens.len) {
            const n = @min(self.max_batch, tokens.len - off);
            const is_last = (off + n == tokens.len);
            last_logits = try self.stepBatch(tokens[off .. off + n], compute_last_logits and is_last);
            off += n;
        }
        return last_logits;
    }

    /// Prefills `tokens` in `max_batch`-sized sweeps while capturing ALL post-`final_norm` hidden states into `h_out[tokens.len * D]`.
    pub fn prefillTokensCaptureHidden(
        self: *Qwen35MetalEngine,
        tokens: []const u32,
        h_out: []f32,
        compute_last_logits: bool,
    ) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        const D: usize = self.hdr.cfg.hidden_size;
        if (h_out.len != tokens.len * D) return error.InvalidBatchSize;
        var off: usize = 0;
        var last_logits: []const f32 = &.{};
        while (off < tokens.len) {
            const n = @min(self.max_batch, tokens.len - off);
            const is_last = (off + n == tokens.len);
            last_logits = try self.stepBatchInternal(
                tokens[off .. off + n],
                if (compute_last_logits and is_last) .last else .none,
                null,
                null,
                1.0,
                false,
                true,
            );
            @memcpy(h_out[off * D .. (off + n) * D], self.lastNormHiddenSlice(n));
            off += n;
        }
        return last_logits;
    }

    pub fn stepToken(self: *Qwen35MetalEngine, tok: u32) ![]const f32 {
        return self.stepBatch(&[_]u32{tok}, true);
    }

    pub fn hashTokenPrefix(tokens: []const u32) [32]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        var b4: [4]u8 = undefined;
        for (tokens) |t| {
            std.mem.writeInt(u32, &b4, t, .little);
            h.update(&b4);
        }
        var out: [32]u8 = undefined;
        h.final(&out);
        return out;
    }

    /// Atomically saves active recurrent (GDN + conv1d) + prefix FP16 KV state (`JNKV0001`).
    pub fn savePrefixState(self: *const Qwen35MetalEngine, path: []const u8, prefix_ids: []const u32) !PrefixSnapResult {
        const t0 = roster.monotonicNs();
        if (prefix_ids.len == 0 or prefix_ids.len != self.cur_pos or prefix_ids.len > self.max_seq) return error.InvalidPrefixState;

        const cfg = self.hdr.cfg;
        const n_attn = cfg.numAttnLayers();
        const kv_row_bytes: usize = @intCast(cfg.kvDim() * 2);
        const active_kv_per_layer = prefix_ids.len * kv_row_bytes;
        const gdn_s_len = if (self.gdn_states) |b| b.bytes.len else 0;
        const gdn_c_len = if (self.gdn_conv_states) |b| b.bytes.len else 0;
        const payload_bytes: u64 = @intCast(gdn_s_len + gdn_c_len + n_attn * active_kv_per_layer * 2);

        var pay_h = std.crypto.hash.sha2.Sha256.init(.{});
        if (self.gdn_states) |b| pay_h.update(b.bytes);
        if (self.gdn_conv_states) |b| pay_h.update(b.bytes);
        const layer_stride = self.max_seq * kv_row_bytes;
        if (n_attn > 0) {
            const kb = self.k_cache.?.bytes;
            const vb = self.v_cache.?.bytes;
            for (0..n_attn) |a| {
                const off = a * layer_stride;
                pay_h.update(kb[off .. off + active_kv_per_layer]);
                pay_h.update(vb[off .. off + active_kv_per_layer]);
            }
        }
        var payload_sha: [32]u8 = undefined;
        pay_h.final(&payload_sha);

        const prefix_sha = hashTokenPrefix(prefix_ids);
        var hdr_b: [SNAP_HEADER_SIZE]u8 = @splat(0);
        @memcpy(hdr_b[0..8], &SNAP_MAGIC);
        std.mem.writeInt(u32, hdr_b[8..12], 1, .little);
        std.mem.writeInt(u32, hdr_b[12..16], @intCast(prefix_ids.len), .little);
        std.mem.writeInt(u64, hdr_b[16..24], payload_bytes, .little);
        @memcpy(hdr_b[24..56], &self.model_identity_sha);
        @memcpy(hdr_b[56..88], &prefix_sha);
        @memcpy(hdr_b[88..120], &payload_sha);

        const tmp_path = try std.fmt.allocPrint(self.alloc, "{s}.tmp.{d}", .{ path, std.c.getpid() });
        defer self.alloc.free(tmp_path);
        const tmp_z = try self.alloc.dupeSentinel(u8, tmp_path, 0);
        defer self.alloc.free(tmp_z);
        const dst_z = try self.alloc.dupeSentinel(u8, path, 0);
        defer self.alloc.free(dst_z);

        const fd = std.c.open(tmp_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.FileCreateFailed;
        var closed = false;
        errdefer {
            if (!closed) _ = std.c.close(fd);
            _ = std.c.unlink(tmp_z.ptr);
        }

        var w_off: u64 = 0;
        try pwriteExact(fd, &hdr_b, w_off);
        w_off += SNAP_HEADER_SIZE;
        if (self.gdn_states) |b| {
            try pwriteExact(fd, b.bytes, w_off);
            w_off += b.bytes.len;
        }
        if (self.gdn_conv_states) |b| {
            try pwriteExact(fd, b.bytes, w_off);
            w_off += b.bytes.len;
        }
        if (n_attn > 0) {
            const kb = self.k_cache.?.bytes;
            const vb = self.v_cache.?.bytes;
            for (0..n_attn) |a| {
                const off = a * layer_stride;
                try pwriteExact(fd, kb[off .. off + active_kv_per_layer], w_off);
                w_off += active_kv_per_layer;
                try pwriteExact(fd, vb[off .. off + active_kv_per_layer], w_off);
                w_off += active_kv_per_layer;
            }
        }
        _ = std.c.fsync(fd);
        _ = std.c.close(fd);
        closed = true;
        if (std.c.rename(tmp_z.ptr, dst_z.ptr) != 0) return error.RenameFailed;

        return .{
            .hit = true,
            .tokens = prefix_ids.len,
            .bytes = @intCast(w_off),
            .elapsed_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9,
        };
    }

    /// Strictly validates & loads a `JNKV0001` snapshot; leaves live state untouched on any mismatch/corruption!
    pub fn loadPrefixState(self: *Qwen35MetalEngine, path: []const u8, prefix_ids: []const u32) !PrefixSnapResult {
        const t0 = roster.monotonicNs();
        if (prefix_ids.len == 0 or prefix_ids.len > self.max_seq) return .{ .hit = false };

        const pz = try self.alloc.dupeSentinel(u8, path, 0);
        defer self.alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return .{ .hit = false };
        defer _ = std.c.close(fd);

        var st_f: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_f) != 0 or (st_f.mode & std.c.S.IFMT) != std.c.S.IFREG) return .{ .hit = false };
        if (st_f.size < SNAP_HEADER_SIZE) return .{ .hit = false };
        const fsz: u64 = @intCast(st_f.size);

        var hdr_b: [SNAP_HEADER_SIZE]u8 = undefined;
        preadExact(fd, &hdr_b, 0) catch return .{ .hit = false };
        if (!std.mem.eql(u8, hdr_b[0..8], &SNAP_MAGIC)) return .{ .hit = false };
        if (std.mem.readInt(u32, hdr_b[8..12], .little) != 1) return .{ .hit = false };
        const n_toks = std.mem.readInt(u32, hdr_b[12..16], .little);
        if (n_toks != prefix_ids.len) return .{ .hit = false };
        const payload_bytes = std.mem.readInt(u64, hdr_b[16..24], .little);
        if (!std.mem.eql(u8, hdr_b[24..56], &self.model_identity_sha)) return .{ .hit = false };
        const exp_pfx_sha = hashTokenPrefix(prefix_ids);
        if (!std.mem.eql(u8, hdr_b[56..88], &exp_pfx_sha)) return .{ .hit = false };
        const stored_pay_sha = hdr_b[88..120];

        const cfg = self.hdr.cfg;
        const n_attn = cfg.numAttnLayers();
        const kv_row_bytes: usize = @intCast(cfg.kvDim() * 2);
        const active_kv_per_layer = prefix_ids.len * kv_row_bytes;
        const gdn_s_len = if (self.gdn_states) |b| b.bytes.len else 0;
        const gdn_c_len = if (self.gdn_conv_states) |b| b.bytes.len else 0;
        const exp_payload: u64 = @intCast(gdn_s_len + gdn_c_len + n_attn * active_kv_per_layer * 2);
        if (payload_bytes != exp_payload or fsz != SNAP_HEADER_SIZE + exp_payload) return .{ .hit = false };

        // Read payload into staging buffer first so SHA-256 verification never corrupts live GPU state!
        const staging = try self.alloc.alloc(u8, @intCast(exp_payload));
        defer self.alloc.free(staging);
        preadExact(fd, staging, SNAP_HEADER_SIZE) catch return .{ .hit = false };

        var got_sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(staging, &got_sha, .{});
        if (!std.mem.eql(u8, &got_sha, stored_pay_sha)) return .{ .hit = false };

        var off: usize = 0;
        if (self.gdn_states) |*b| {
            @memcpy(b.bytes, staging[off .. off + gdn_s_len]);
            off += gdn_s_len;
        }
        if (self.gdn_conv_states) |*b| {
            @memcpy(b.bytes, staging[off .. off + gdn_c_len]);
            off += gdn_c_len;
        }
        const layer_stride = self.max_seq * kv_row_bytes;
        if (n_attn > 0) {
            const kb = self.k_cache.?.bytes;
            const vb = self.v_cache.?.bytes;
            for (0..n_attn) |a| {
                const loff = a * layer_stride;
                @memcpy(kb[loff .. loff + active_kv_per_layer], staging[off .. off + active_kv_per_layer]);
                off += active_kv_per_layer;
                @memcpy(vb[loff .. loff + active_kv_per_layer], staging[off .. off + active_kv_per_layer]);
                off += active_kv_per_layer;
            }
        }
        self.cur_pos = prefix_ids.len;

        return .{
            .hit = true,
            .tokens = prefix_ids.len,
            .bytes = @intCast(fsz),
            .elapsed_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9,
        };
    }
};

// ============================================================================
// Lossless Batched Speculative Decoding (`Qwen3.5-0.8B/2B` -> `Qwen3.5-27B`)
// ============================================================================

pub fn isStopToken(cfg: Qwen35Config, tok: u32) bool {
    return tok == cfg.eos_token_id or tok == cfg.eos_token_id_2 or tok == TOK_IM_END or tok == TOK_ENDOFTEXT;
}

pub const SpecConfig = struct {
    draft_k: usize = 12,
    min_draft_prob: f32 = 0.0,
    tree_branches: usize = 1, // 1 = linear, 2..8 = Best-First Priority Tree!
    fork_prob: f32 = 0.75, // Fork when drafter top1_prob < fork_prob
    tree_budget: usize = 20, // Total draft nodes (prefix + branches) per NVMe sweep (<= max_spec_b - 1)
    spec_tol: f32 = 0.0, // Opt-in Bounded-KL greedy tolerance in nats (0.0 = 100% bit-exact lossless!)
    temp: f32 = 0.0,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    rep_penalty: f32 = 1.0,
    seed: u64 = 42,
};

pub const SpecStats = struct {
    sweeps: usize = 0,
    total_drafted: usize = 0,
    total_accepted: usize = 0,
    total_emitted: usize = 0,
    alt_branch_hits: usize = 0,
    alt_branch_rescued: usize = 0,
    tol_accepted: usize = 0,
    draft_waves: usize = 0,
    depth1_top1_hits: usize = 0,
    depth1_tree_hits: usize = 0,
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    verify_io_ns: u64 = 0,
    verify_gpu_ns: u64 = 0,
    rollback_ns: u64 = 0,
    verify_bytes_read: u64 = 0,

    pub fn acceptRate(self: SpecStats) f64 {
        if (self.total_drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.total_drafted));
    }

    pub fn meanEmittedPerSweep(self: SpecStats) f64 {
        if (self.sweeps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_emitted)) / @as(f64, @floatFromInt(self.sweeps));
    }
};

pub const SpecGenResult = struct {
    emitted: usize = 0,
    hit_eos: bool = false,
    aborted: bool = false,
    last_pending_tok: ?u32 = null,
    stats: SpecStats = .{},
};

pub const MtpAnchor = struct {
    ctx: *anyopaque,
    extend_fn: *const fn (ctx: *anyopaque, toks: []const u32, h_vecs: []const f32, want_top8: bool, temp: f32) anyerror!SpeculativeSession.Top8,
    wave_d1_fn: *const fn (ctx: *anyopaque, d1_toks: []const u32, base_pos: usize, temp: f32, out_d2: *[8]SpeculativeSession.Top8) anyerror!void,
    prev_h_fn: *const fn (ctx: *anyopaque) []f32,
    set_has_prev_h_fn: *const fn (ctx: *anyopaque, v: bool) void,
};

pub const SpeculativeSession = struct {
    target: *Qwen35MetalEngine,
    draft: *Qwen35MetalEngine,
    max_spec_b: usize,
    mtp_anchor: ?MtpAnchor = null,

    pub fn init(target: *Qwen35MetalEngine, draft: *Qwen35MetalEngine, max_spec_b: usize) !SpeculativeSession {
        if (target.hdr.cfg.vocab_size != draft.hdr.cfg.vocab_size) return error.VocabMismatch;
        if (max_spec_b < 2 or max_spec_b > MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        try target.enableSpecVerify(max_spec_b, true);
        try draft.enableSpecVerify(max_spec_b, false);
        return .{ .target = target, .draft = draft, .max_spec_b = max_spec_b };
    }

    pub fn attachMtpAnchor(self: *SpeculativeSession, anchor: MtpAnchor) void {
        self.mtp_anchor = anchor;
    }

    pub fn resetState(self: *SpeculativeSession) void {
        self.target.resetState();
        self.draft.resetState();
        if (self.mtp_anchor) |a| a.set_has_prev_h_fn(a.ctx, false);
    }

    pub fn prefill(self: *SpeculativeSession, tokens: []const u32, compute_target_logits: bool) ![]const f32 {
        _ = try self.draft.prefillTokens(tokens, false);
        if (self.mtp_anchor) |a| {
            const alloc = self.target.alloc;
            const D: usize = self.target.hdr.cfg.hidden_size;
            const h_buf = try alloc.alloc(f32, tokens.len * D);
            defer alloc.free(h_buf);
            const lg = try self.target.prefillTokensCaptureHidden(tokens, h_buf, compute_target_logits);
            const prev_h = a.prev_h_fn(a.ctx);
            if (self.target.cur_pos > tokens.len) {
                const pair_h = try alloc.alloc(f32, tokens.len * D);
                defer alloc.free(pair_h);
                @memcpy(pair_h[0..D], prev_h);
                if (tokens.len > 1) @memcpy(pair_h[D .. tokens.len * D], h_buf[0 .. (tokens.len - 1) * D]);
                _ = try a.extend_fn(a.ctx, tokens, pair_h, false, 1.0);
            } else if (tokens.len > 1) {
                _ = try a.extend_fn(a.ctx, tokens[1..], h_buf[0 .. (tokens.len - 1) * D], false, 1.0);
            }
            @memcpy(prev_h, h_buf[(tokens.len - 1) * D .. tokens.len * D]);
            a.set_has_prev_h_fn(a.ctx, true);
            return lg;
        }
        return try self.target.prefillTokens(tokens, compute_target_logits);
    }

    pub fn blendTop8(primary: Top8, secondary: Top8, w_primary: f32) Top8 {
        const w_sec: f32 = 1.0 - w_primary;
        var ids: [16]u32 = undefined;
        var probs: [16]f32 = undefined;
        var n: usize = 0;
        for (0..primary.count) |i| {
            ids[n] = primary.ids[i];
            probs[n] = primary.probs[i] * w_primary;
            n += 1;
        }
        for (0..secondary.count) |j| {
            const id = secondary.ids[j];
            const add_p = secondary.probs[j] * w_sec;
            var found = false;
            for (0..n) |k| {
                if (ids[k] == id) {
                    probs[k] += add_p;
                    found = true;
                    break;
                }
            }
            if (!found and n < 16) {
                ids[n] = id;
                probs[n] = add_p;
                n += 1;
            }
        }
        for (1..n) |i| {
            const ki = ids[i];
            const kp = probs[i];
            var j: usize = i;
            while (j > 0 and probs[j - 1] < kp) : (j -= 1) {
                ids[j] = ids[j - 1];
                probs[j] = probs[j - 1];
            }
            ids[j] = ki;
            probs[j] = kp;
        }
        var out = Top8{};
        const keep = @min(n, 8);
        for (0..keep) |k| {
            out.ids[k] = ids[k];
            out.probs[k] = probs[k];
        }
        out.count = keep;
        return out;
    }

    pub fn argmaxWithTop1Prob(logits: []const f32, need_prob: bool) struct { id: u32, prob: f32 } {
        var best_id: usize = 0;
        var max_l: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| {
            if (v > max_l) {
                max_l = v;
                best_id = i;
            }
        }
        if (!need_prob or !std.math.isFinite(max_l)) return .{ .id = @intCast(best_id), .prob = 1.0 };
        const cut = max_l - 12.0;
        var sum_e: f64 = 0.0;
        for (logits) |v| {
            if (v >= cut) sum_e += @exp(@as(f64, v - max_l));
        }
        return .{ .id = @intCast(best_id), .prob = @floatCast(1.0 / @max(sum_e, 1.0)) };
    }

    pub const Top8 = struct {
        ids: [8]u32 = @splat(0),
        probs: [8]f32 = @splat(0.0),
        count: usize = 0,
    };

    pub fn top8SoftmaxProbs(logits: []const f32, temp: f32) Top8 {
        var ids: [8]u32 = @splat(0);
        var vals: [8]f32 = @splat(-std.math.inf(f32));
        for (logits, 0..) |v, i| {
            if (v > vals[7]) {
                var k: usize = 7;
                while (k > 0 and v > vals[k - 1]) : (k -= 1) {
                    vals[k] = vals[k - 1];
                    ids[k] = ids[k - 1];
                }
                vals[k] = v;
                ids[k] = @intCast(i);
            }
        }
        var out = Top8{ .ids = ids };
        const max_l = vals[0];
        if (!std.math.isFinite(max_l)) {
            out.probs[0] = 1.0;
            out.count = 1;
            return out;
        }
        const inv_t: f64 = if (temp > 1.0e-5) (1.0 / @as(f64, temp)) else 1.0;
        const cut: f32 = max_l - @as(f32, @floatCast(12.0 / inv_t));
        var sum_e: f64 = 0.0;
        for (logits) |v| {
            if (v >= cut) sum_e += @exp(@as(f64, v - max_l) * inv_t);
        }
        const inv_s: f64 = 1.0 / @max(sum_e, 1.0);
        var cnt: usize = 0;
        for (0..8) |k| {
            if (k < logits.len and std.math.isFinite(vals[k])) {
                out.probs[k] = @floatCast(@exp(@as(f64, vals[k] - max_l) * inv_t) * inv_s);
                cnt += 1;
            }
        }
        out.count = cnt;
        return out;
    }

    pub fn top8FromSummary(sum: *const NodeLogitSummary, temp: f32) Top8 {
        var out = Top8{};
        const max_l = sum.max_logit;
        if (!std.math.isFinite(max_l)) {
            out.ids[0] = sum.top_ids[0];
            out.probs[0] = 1.0;
            out.count = 1;
            return out;
        }
        const use_temp = (temp > 1.0e-5);
        const inv_t: f64 = if (use_temp) (1.0 / @as(f64, temp)) else 1.0;
        const den: f64 = @max(@as(f64, if (use_temp) sum.sum_exp_temp else sum.sum_exp_t1), 1.0);
        const inv_s: f64 = 1.0 / den;
        var cnt: usize = 0;
        for (0..8) |k| {
            const v = sum.top_logits[k];
            if (std.math.isFinite(v)) {
                out.ids[k] = sum.top_ids[k];
                out.probs[k] = @floatCast(@exp(@as(f64, v - max_l) * inv_t) * inv_s);
                cnt += 1;
            }
        }
        out.count = cnt;
        return out;
    }

    pub const SupportDist = struct {
        ids: [LOGITS_TOPK]u32 = @splat(0),
        probs: [LOGITS_TOPK]f64 = @splat(0.0),
        count: usize = 0,

        pub fn fromSummary(sum: *const NodeLogitSummary, temp: f32, top_p: f32, min_p: f32) SupportDist {
            var sd = SupportDist{};
            const max_l = sum.max_logit;
            if (!std.math.isFinite(max_l)) {
                sd.ids[0] = sum.top_ids[0];
                sd.probs[0] = 1.0;
                sd.count = 1;
                return sd;
            }
            const inv_t: f64 = if (temp > 1.0e-5) (1.0 / @as(f64, temp)) else 1.0;
            const full_z: f64 = @max(@as(f64, sum.sum_exp_temp), 1.0);
            const min_w: f64 = if (min_p > 0.0) @as(f64, min_p) else 0.0;
            const tp_lim: f64 = @min(@max(@as(f64, top_p), 1.0e-6), 1.0);

            var ws: [LOGITS_TOPK]f64 = @splat(0.0);
            var n: usize = 0;
            var cum_p: f64 = 0.0;
            var z_kept: f64 = 0.0;
            for (0..LOGITS_TOPK) |k| {
                const lv = sum.top_logits[k];
                if (!std.math.isFinite(lv)) break;
                const w = @exp(@as(f64, lv - max_l) * inv_t);
                if (k > 0 and min_w > 0.0 and w < min_w) break;
                sd.ids[n] = sum.top_ids[k];
                ws[n] = w;
                z_kept += w;
                cum_p += w / full_z;
                n += 1;
                if (tp_lim < 0.99999 and cum_p >= tp_lim) break;
            }
            if (n == 0) {
                sd.ids[0] = sum.top_ids[0];
                sd.probs[0] = 1.0;
                sd.count = 1;
                return sd;
            }
            const inv_z = 1.0 / @max(z_kept, 1.0e-30);
            for (0..n) |k| sd.probs[k] = ws[k] * inv_z;
            sd.count = n;
            return sd;
        }

        pub fn probOf(self: *const SupportDist, tok: u32) f64 {
            for (0..self.count) |k| {
                if (self.ids[k] == tok) return self.probs[k];
            }
            return 0.0;
        }
    };

    fn sparseDistFromSummary(sum: *const NodeLogitSummary, hist: []const u32, s_cfg: roster.SamplerConfig, extra_tok: ?u32, extra_logit: f32) roster.SparseDist {
        var sd = roster.SparseDist{};
        const max_l = sum.max_logit;
        if (!std.math.isFinite(max_l)) {
            sd.items[0] = .{ .id = sum.top_ids[0], .p = 1.0 };
            sd.count = 1;
            return sd;
        }
        var raw_ids: [LOGITS_TOPK + 1]u32 = undefined;
        var raw_vals: [LOGITS_TOPK + 1]f32 = undefined;
        var n_raw: usize = 0;
        var seen_extra = (extra_tok == null);
        for (0..LOGITS_TOPK) |k| {
            const lv = sum.top_logits[k];
            if (!std.math.isFinite(lv)) break;
            const id = sum.top_ids[k];
            if (extra_tok) |et| if (id == et) {
                seen_extra = true;
            };
            raw_ids[n_raw] = id;
            raw_vals[n_raw] = lv;
            n_raw += 1;
        }
        if (!seen_extra) {
            if (extra_tok) |et| if (std.math.isFinite(extra_logit)) {
                raw_ids[n_raw] = et;
                raw_vals[n_raw] = extra_logit;
                n_raw += 1;
            };
        }
        if (s_cfg.rep_penalty != 1.0 and hist.len > 0) {
            for (0..n_raw) |k| {
                const id = raw_ids[k];
                for (hist) |h| {
                    if (h == id) {
                        raw_vals[k] = if (raw_vals[k] > 0.0) raw_vals[k] / s_cfg.rep_penalty else raw_vals[k] * s_cfg.rep_penalty;
                        break;
                    }
                }
            }
        }
        // Sort descending by adjusted logit
        for (1..n_raw) |i| {
            const kv = raw_vals[i];
            const ki = raw_ids[i];
            var j: usize = i;
            while (j > 0 and raw_vals[j - 1] < kv) : (j -= 1) {
                raw_vals[j] = raw_vals[j - 1];
                raw_ids[j] = raw_ids[j - 1];
            }
            raw_vals[j] = kv;
            raw_ids[j] = ki;
        }
        const mx = raw_vals[0];
        const inv_t: f64 = if (s_cfg.temp > 1.0e-5) (1.0 / @as(f64, s_cfg.temp)) else 1.0;
        var ws: [LOGITS_TOPK + 1]f64 = undefined;
        var z: f64 = 0.0;
        for (0..n_raw) |k| {
            ws[k] = @exp(@as(f64, raw_vals[k] - mx) * inv_t);
            z += ws[k];
        }
        // When rep_penalty == 1.0, calibrate `top_p` denominator against full-vocab `sum_exp_temp`
        // (scaled cleanly to `mx`) rather than truncating against top-33 local mass.
        const full_z: f64 = if (s_cfg.rep_penalty == 1.0 and sum.sum_exp_temp > 0.0 and std.math.isFinite(sum.sum_exp_temp))
            @max(@as(f64, sum.sum_exp_temp) * @exp(@as(f64, max_l - mx) * inv_t), z)
        else
            z;
        const inv_z = 1.0 / @max(full_z, 1.0e-30);
        const top_p_lim: f64 = @min(@max(@as(f64, s_cfg.top_p), 1.0e-6), 1.0);
        const min_w: f64 = @as(f64, s_cfg.min_p) * ws[0];
        var kept: usize = 0;
        var kept_z: f64 = 0.0;
        var cum: f64 = 0.0;
        for (0..@min(n_raw, roster.SparseDist.MAX_ITEMS)) |k| {
            if (k > 0 and s_cfg.min_p > 0.0 and ws[k] < min_w) break;
            sd.items[kept].id = raw_ids[k];
            kept_z += ws[k];
            cum += ws[k] * inv_z;
            kept += 1;
            if (top_p_lim < 0.99999 and cum >= top_p_lim) break;
        }
        if (kept == 0) {
            sd.items[0] = .{ .id = raw_ids[0], .p = 1.0 };
            sd.count = 1;
            return sd;
        }
        const inv_kz: f64 = 1.0 / @max(kept_z, 1.0e-30);
        for (0..kept) |k| sd.items[k].p = @floatCast(ws[k] * inv_kz);
        sd.count = kept;
        return sd;
    }

    /// General Arbitrary-Topology Best-First Priority Tree Speculation (`B <= 128`, Hybrid GDN + Full Attn):
    /// - Batched Multi-Node Wave Drafting (`W <= 8` frontier nodes per MMA GPU pass on GPU-resident drafter)
    /// - Single NVMe Sweep Arbitrary-Topology Verification with heavy-light DFS GDN stacking (`<= 6` slots)
    /// - On-GPU Vocab-Chunked Top-32 + Child-Logit + Full-Vocab Softmax Extraction (`<= 30.3 MiB` RAM)
    /// - Supports:
    ///   1. 100% Bit-Exact Lossless Greedy (`temp == 0, spec_tol == 0`)
    ///   2. Maximal-Coupling Stochastic Tree (`temp > 0`, exact over Top-32 support `LOGITS_TOPK = 32` with full-vocab `sum_exp_temp` top-p)
    ///   3. Opt-in Bounded-KL Mentored Greedy (`temp == 0, spec_tol > 0`, max NLL gap <= `spec_tol` nats)
    fn generateFromLogitsTree(
        self: *SpeculativeSession,
        init_logits: []const f32,
        max_tokens: usize,
        cfg: SpecConfig,
        on_token_ctx: ?*anyopaque,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) anyerror!bool,
    ) !SpecGenResult {
        errdefer self.target.drainFirstLayerPrefetch();
        var res = SpecGenResult{};
        if (max_tokens == 0) return res;
        if (self.target.cur_pos != self.draft.cur_pos) return error.SpecStateDesync;

        const t_cfg = self.target.hdr.cfg;
        const d_cfg = self.draft.hdr.cfg;
        const eff_max_seq = @min(self.target.max_seq, self.draft.max_seq);
        const is_stoch = (cfg.temp > 1.0e-5);
        const eff_temp: f32 = if (is_stoch) cfg.temp else 1.0;
        // Keep drafter branching temp >= 1.0 so sub-1.0 target temps (e.g. 0.6) never over-sharpen
        // the drafter into starving tree forks (Maximal Coupling stays 100% exact for any candidate set S!).
        const draft_temp: f32 = if (is_stoch) @max(cfg.temp, 1.0) else 1.0;
        const s_cfg = roster.SamplerConfig{
            .temp = if (is_stoch) cfg.temp else 0.0,
            .top_p = cfg.top_p,
            .min_p = cfg.min_p,
            .rep_penalty = 1.0,
            .seed = cfg.seed,
        };
        var rng = roster.Rng.init(cfg.seed);

        const tok0: u32 = if (!is_stoch)
            argmaxWithTop1Prob(init_logits, false).id
        else
            roster.sampleFromLogits(init_logits, &.{}, s_cfg, &rng);
        res.emitted = 1;
        if (isStopToken(t_cfg, tok0)) {
            res.hit_eos = true;
            return res;
        }
        if (on_token) |cb| {
            if (!try cb(on_token_ctx, tok0)) {
                res.aborted = true;
                res.last_pending_tok = tok0;
                return res;
            }
        }
        if (res.emitted >= max_tokens or self.target.cur_pos >= eff_max_seq) {
            res.last_pending_tok = tok0;
            return res;
        }

        const max_m: usize = @min(@max(cfg.tree_branches, 2), MAX_NODE_CHILDREN);
        const budget_cap: usize = @max(@as(usize, 2), @min(cfg.tree_budget, self.max_spec_b - 1));
        const expand_min_p: f32 = if (cfg.min_draft_prob > 0.0) cfg.min_draft_prob else 0.04;

        const TreeCand = struct {
            tok: u32,
            parent: u8,
            depth: u8,
            cum_prob: f32,
            is_top1: bool,
        };
        const enqueueTop8 = struct {
            fn f(
                pool: *[1024]TreeCand,
                pool_len: *usize,
                parent_u: u8,
                parent_depth: u8,
                parent_cum_p: f32,
                tk: Top8,
                m_lim: usize,
                fork_p: f32,
                depth_cap: usize,
            ) void {
                if (@as(usize, parent_depth) >= depth_cap or tk.count == 0) return;
                const k_lim: usize = if (tk.probs[0] < fork_p) @min(m_lim, tk.count) else 1;
                for (0..k_lim) |k| {
                    if (k > 0 and tk.probs[k] < 0.015) break;
                    if (pool_len.* >= pool.len) break;
                    pool[pool_len.*] = .{
                        .tok = tk.ids[k],
                        .parent = parent_u,
                        .depth = parent_depth + 1,
                        .cum_prob = parent_cum_p * tk.probs[k],
                        .is_top1 = (k == 0),
                    };
                    pool_len.* += 1;
                }
            }
        }.f;

        var raw_toks: [MAX_PREFILL_BATCH]u32 = undefined;
        var raw_parents: [MAX_PREFILL_BATCH]u8 = undefined;
        var raw_is_top1: [MAX_PREFILL_BATCH]bool = undefined;
        var verify_toks: [MAX_PREFILL_BATCH]u32 = undefined;
        var draft_pending: [MAX_PREFILL_BATCH]u32 = undefined;
        draft_pending[0] = tok0;
        var n_dp: usize = 1;
        var cur_tok: u32 = tok0;

        const D: usize = t_cfg.hidden_size;
        var mtp_pend_h: ?[]f32 = null;
        defer if (mtp_pend_h) |buf| self.target.alloc.free(buf);
        if (self.mtp_anchor) |a| {
            const buf = try self.target.alloc.alloc(f32, MAX_PREFILL_BATCH * D);
            @memcpy(buf[0..D], a.prev_h_fn(a.ctx));
            mtp_pend_h = buf;
        }

        while (res.emitted < max_tokens and self.target.cur_pos < eff_max_seq) {
            const pos0 = self.target.cur_pos;
            const rem_gen = max_tokens - res.emitted;
            const rem_ctx = eff_max_seq - pos0 - 1;
            const budget = @min(budget_cap, rem_ctx);

            if (budget < 2 or rem_gen == 1) {
                const t_d0 = roster.monotonicNs();
                if (self.mtp_anchor) |a| {
                    if (n_dp > 0) _ = try a.extend_fn(a.ctx, draft_pending[0..n_dp], mtp_pend_h.?[0 .. n_dp * D], false, draft_temp);
                }
                {
                    var off: usize = 0;
                    while (off < n_dp) {
                        const cn = @min(self.draft.max_batch, n_dp - off);
                        _ = try self.draft.stepBatch(draft_pending[off .. off + cn], false);
                        off += cn;
                    }
                }
                n_dp = 0;
                res.stats.draft_ns += roster.monotonicNs() -| t_d0;

                const t_v0 = roster.monotonicNs();
                const io0 = self.target.io_ns;
                const gpu0 = self.target.gpu_ns;
                const br0 = self.target.bytes_read;
                const t_lg = if (self.mtp_anchor) |a| blk: {
                    const h_one = a.prev_h_fn(a.ctx);
                    const lg = try self.target.prefillTokensCaptureHidden(&[_]u32{cur_tok}, h_one, true);
                    a.set_has_prev_h_fn(a.ctx, true);
                    break :blk lg;
                } else try self.target.stepToken(cur_tok);
                res.stats.sweeps += 1;
                res.stats.verify_ns += roster.monotonicNs() -| t_v0;
                res.stats.verify_io_ns += self.target.io_ns -| io0;
                res.stats.verify_gpu_ns += self.target.gpu_ns -| gpu0;
                res.stats.verify_bytes_read += self.target.bytes_read -| br0;

                const next_tok: u32 = if (!is_stoch)
                    argmaxWithTop1Prob(t_lg, false).id
                else
                    roster.sampleFromLogits(t_lg, &.{}, s_cfg, &rng);
                res.emitted += 1;
                res.stats.total_emitted += 1;
                if (isStopToken(t_cfg, next_tok)) {
                    res.hit_eos = true;
                    break;
                }
                if (on_token) |cb| {
                    if (!try cb(on_token_ctx, next_tok)) {
                        res.aborted = true;
                        res.last_pending_tok = next_tok;
                        break;
                    }
                }
                if (res.emitted >= max_tokens or self.target.cur_pos >= eff_max_seq) {
                    res.last_pending_tok = next_tok;
                    break;
                }
                cur_tok = next_tok;
                draft_pending[0] = next_tok;
                if (self.mtp_anchor) |a| @memcpy(mtp_pend_h.?[0..D], a.prev_h_fn(a.ctx));
                n_dp = 1;
                continue;
            }

            // 1. Overlap Target's first streamed NVMe layer while building the Priority Tree on Drafter (+ optional MTP Anchor)!
            self.target.startFirstLayerPrefetch();
            const t_d0 = roster.monotonicNs();

            var mtp_d1_top8: ?Top8 = null;
            var mtp_d1_toks: [8]u32 = @splat(0);
            var mtp_d2_top8: [8]Top8 = @splat(.{});
            var mtp_d2_cnt: usize = 0;
            if (self.mtp_anchor) |a| {
                mtp_d1_top8 = try a.extend_fn(a.ctx, draft_pending[0..n_dp], mtp_pend_h.?[0 .. n_dp * D], true, draft_temp);
            }

            // Flush any pending accepted tokens onto `draft` (chunked safely by `draft.max_batch`!)
            var cur_lg: []const f32 = &.{};
            {
                var off: usize = 0;
                while (off < n_dp) {
                    const cn = @min(self.draft.max_batch, n_dp - off);
                    const is_last = (off + cn == n_dp);
                    cur_lg = try self.draft.stepBatch(draft_pending[off .. off + cn], is_last);
                    off += cn;
                }
                n_dp = 0;
            }
            try self.draft.captureBaseSnapshot(); // anchored cleanly at `pos0 + 1`!

            const max_depth_cap: usize = @max(@as(usize, 1), @min(cfg.draft_k, @min(budget, rem_gen)));
            raw_toks[0] = cur_tok;
            raw_parents[0] = 0xFF;
            raw_is_top1[0] = true;
            var n_nodes: usize = 1;

            var cand_pool: [1024]TreeCand = undefined;
            var cand_len: usize = 0;
            const d2b_root = top8SoftmaxProbs(cur_lg, draft_temp);
            const root_top8 = if (mtp_d1_top8) |mtk| blendTop8(mtk, d2b_root, 0.78) else d2b_root;
            if (self.mtp_anchor) |a| {
                if (max_depth_cap >= 2 and root_top8.count > 0) {
                    const m_d2 = @min(max_m, root_top8.count);
                    for (0..m_d2) |k| mtp_d1_toks[k] = root_top8.ids[k];
                    try a.wave_d1_fn(a.ctx, mtp_d1_toks[0..m_d2], pos0, draft_temp, &mtp_d2_top8);
                    mtp_d2_cnt = m_d2;
                }
            }
            enqueueTop8(&cand_pool, &cand_len, 0, 0, 1.0, root_top8, max_m, if (self.mtp_anchor != null) @max(cfg.fork_prob, 0.92) else cfg.fork_prob, max_depth_cap);

            var last_exp: u8 = 0;
            const zero_recompute_draft = (self.draft.num_resident == self.draft.hdr.cfg.num_layers and !self.draft.stream_lm_head);
            var exp_slot: [MAX_PREFILL_BATCH]u8 = @splat(0xFF);
            var exp_parent_slot: [MAX_PREFILL_BATCH]u8 = @splat(0xFF);
            var exp_anc_mask: [MAX_PREFILL_BATCH][4]u32 = @splat(.{ 0, 0, 0, 0 });
            var next_exp_slot: usize = 0;
            var path_rev: [MAX_PREFILL_BATCH]u32 = undefined;
            var path_fwd: [MAX_PREFILL_BATCH]u32 = undefined;

            const popBest = struct {
                fn f(pool: *[1024]TreeCand, len: *usize) TreeCand {
                    var bi: usize = 0;
                    var bp: f32 = pool[0].cum_prob;
                    for (1..len.*) |i| {
                        if (pool[i].cum_prob > bp) {
                            bp = pool[i].cum_prob;
                            bi = i;
                        }
                    }
                    const out = pool[bi];
                    len.* -= 1;
                    pool[bi] = pool[len.*];
                    return out;
                }
            }.f;

            const peekBestIdx = struct {
                fn f(pool: *const [1024]TreeCand, len: usize) usize {
                    var bi: usize = 0;
                    var bp: f32 = pool[0].cum_prob;
                    for (1..len) |i| {
                        if (pool[i].cum_prob > bp) {
                            bp = pool[i].cum_prob;
                            bi = i;
                        }
                    }
                    return bi;
                }
            }.f;

            while (n_nodes < 1 + budget and cand_len > 0) {
                if (zero_recompute_draft and next_exp_slot < self.max_spec_b) {
                    var w_u: [MAX_DRAFT_WAVE]usize = undefined;
                    var w_c: [MAX_DRAFT_WAVE]TreeCand = undefined;
                    var w_tok: [MAX_DRAFT_WAVE]u32 = undefined;
                    var w_dep: [MAX_DRAFT_WAVE]u8 = undefined;
                    var w_sl: [MAX_DRAFT_WAVE]u8 = undefined;
                    var w_anc: [MAX_DRAFT_WAVE][4]u32 = undefined;
                    var w_cnt: usize = 0;
                    const wave_lim = @min(MAX_DRAFT_WAVE, @min(self.draft.max_batch, self.max_spec_b - next_exp_slot));

                    const c0 = popBest(&cand_pool, &cand_len);
                    const node0: usize = n_nodes;
                    raw_toks[node0] = c0.tok;
                    raw_parents[node0] = c0.parent;
                    raw_is_top1[node0] = c0.is_top1;
                    n_nodes += 1;

                    const rem0 = (1 + budget) - n_nodes;
                    const exp0 = (rem0 > 0) and (!isStopToken(d_cfg, c0.tok)) and
                        (@as(usize, c0.depth) < max_depth_cap) and
                        (cand_len < rem0 or c0.cum_prob >= expand_min_p);

                    if (exp0) {
                        const sl0 = next_exp_slot;
                        next_exp_slot += 1;
                        exp_slot[node0] = @intCast(sl0);
                        exp_parent_slot[sl0] = if (c0.parent == 0) 0xFF else exp_slot[c0.parent];
                        var m0: [4]u32 = if (c0.parent == 0) .{ 0, 0, 0, 0 } else exp_anc_mask[c0.parent];
                        setAncBit(&m0, sl0);
                        exp_anc_mask[node0] = m0;

                        w_u[0] = node0;
                        w_c[0] = c0;
                        w_tok[0] = c0.tok;
                        w_dep[0] = c0.depth - 1;
                        w_sl[0] = @intCast(sl0);
                        w_anc[0] = m0;
                        w_cnt = 1;

                        const spine_reserve = max_depth_cap -| @as(usize, c0.depth);
                        while (w_cnt < wave_lim and n_nodes < 1 + budget and cand_len > 0) {
                            const bi = peekBestIdx(&cand_pool, cand_len);
                            const cn = cand_pool[bi];
                            const rem_after = (1 + budget) - (n_nodes + 1);
                            const can_exp = (rem_after > 0) and (!isStopToken(d_cfg, cn.tok)) and
                                (@as(usize, cn.depth) < max_depth_cap) and
                                (cn.cum_prob >= expand_min_p or cn.cum_prob >= c0.cum_prob * 0.25);
                            const safe_budget = (rem_after >= spine_reserve) or (cn.cum_prob >= c0.cum_prob * 0.35);
                            if (!can_exp or !safe_budget) break;

                            // Pop candidate into this batched wave!
                            cand_len -= 1;
                            cand_pool[bi] = cand_pool[cand_len];
                            const uw = n_nodes;
                            raw_toks[uw] = cn.tok;
                            raw_parents[uw] = cn.parent;
                            raw_is_top1[uw] = cn.is_top1;
                            n_nodes += 1;

                            const slw = next_exp_slot;
                            next_exp_slot += 1;
                            exp_slot[uw] = @intCast(slw);
                            exp_parent_slot[slw] = if (cn.parent == 0) 0xFF else exp_slot[cn.parent];
                            var mw: [4]u32 = if (cn.parent == 0) .{ 0, 0, 0, 0 } else exp_anc_mask[cn.parent];
                            setAncBit(&mw, slw);
                            exp_anc_mask[uw] = mw;

                            w_u[w_cnt] = uw;
                            w_c[w_cnt] = cn;
                            w_tok[w_cnt] = cn.tok;
                            w_dep[w_cnt] = cn.depth - 1;
                            w_sl[w_cnt] = @intCast(slw);
                            w_anc[w_cnt] = mw;
                            w_cnt += 1;
                        }

                        if (w_cnt == 1) {
                            // Single-node step: if switching branches (or coming off a batched wave),
                            // do ONE fast `<0.4 ms` `rollbackGdnPathOnly` and re-anchor `last_exp` so
                            // all subsequent linear spine steps stay ZERO-REPLAY O(1)!
                            if (w_c[0].parent != last_exp) {
                                var slot_rev: [MAX_PREFILL_BATCH]u8 = undefined;
                                var slot_fwd: [MAX_PREFILL_BATCH]u8 = undefined;
                                var slen: usize = 0;
                                var cu: usize = w_c[0].parent;
                                while (cu != 0) {
                                    slot_rev[slen] = exp_slot[cu];
                                    slen += 1;
                                    cu = raw_parents[cu];
                                }
                                for (0..slen) |si| slot_fwd[si] = slot_rev[slen - 1 - si];
                                try self.draft.rollbackGdnPathOnly(slot_fwd[0..slen]);
                            }
                            cur_lg = try self.draft.stepTreeDraftNode(w_tok[0], pos0 + 1, w_sl[0], w_dep[0], w_anc[0]);
                            last_exp = @intCast(w_u[0]);
                            res.stats.draft_waves += 1;
                            var ch_top8 = top8SoftmaxProbs(cur_lg, draft_temp);
                            if (mtp_d2_cnt > 0 and w_c[0].depth == 1) {
                                for (0..mtp_d2_cnt) |k| {
                                    if (mtp_d1_toks[k] == w_tok[0]) {
                                        ch_top8 = blendTop8(mtp_d2_top8[k], ch_top8, 0.55);
                                        break;
                                    }
                                }
                            }
                            enqueueTop8(&cand_pool, &cand_len, @intCast(w_u[0]), w_c[0].depth, w_c[0].cum_prob, ch_top8, max_m, cfg.fork_prob, max_depth_cap);
                        } else {
                            // Batched Multi-Node Wave Pass (`w_cnt >= 2`: MMA GEMM + minimal induced GDN subtree!)
                            const plan = try WaveGdnPlan.build(exp_parent_slot[0..next_exp_slot], next_exp_slot, w_sl[0..w_cnt]);
                            const w_sums = try self.draft.stepTreeDraftWave(
                                w_tok[0..w_cnt],
                                pos0 + 1,
                                w_sl[0],
                                w_dep[0..w_cnt],
                                w_anc[0..w_cnt],
                                &plan,
                                draft_temp,
                            );
                            last_exp = 0xFF; // next linear step re-anchors once via <0.4ms rollbackGdnPathOnly
                            res.stats.draft_waves += 1;
                            for (0..w_cnt) |wi| {
                                var ch_top8 = top8FromSummary(&w_sums[wi], draft_temp);
                                if (mtp_d2_cnt > 0 and w_c[wi].depth == 1) {
                                    for (0..mtp_d2_cnt) |k| {
                                        if (mtp_d1_toks[k] == w_tok[wi]) {
                                            ch_top8 = blendTop8(mtp_d2_top8[k], ch_top8, 0.55);
                                            break;
                                        }
                                    }
                                }
                                enqueueTop8(
                                    &cand_pool,
                                    &cand_len,
                                    @intCast(w_u[wi]),
                                    w_c[wi].depth,
                                    w_c[wi].cum_prob,
                                    ch_top8,
                                    max_m,
                                    cfg.fork_prob,
                                    max_depth_cap,
                                );
                            }
                        }
                    }
                    continue;
                }

                // Fallback path for non-resident drafter
                const c = popBest(&cand_pool, &cand_len);
                const u: usize = n_nodes;
                raw_toks[u] = c.tok;
                raw_parents[u] = c.parent;
                raw_is_top1[u] = c.is_top1;
                n_nodes += 1;

                const rem_slots = (1 + budget) - n_nodes;
                const should_expand = (rem_slots > 0) and
                    (!isStopToken(d_cfg, c.tok)) and
                    (@as(usize, c.depth) < max_depth_cap) and
                    (cand_len < rem_slots or c.cum_prob >= expand_min_p);

                if (should_expand) {
                    if (c.parent == last_exp) {
                        cur_lg = try self.draft.stepToken(c.tok);
                    } else {
                        var plen: usize = 0;
                        var cur_u: usize = u;
                        while (cur_u != 0) {
                            path_rev[plen] = raw_toks[cur_u];
                            plen += 1;
                            cur_u = raw_parents[cur_u];
                        }
                        for (0..plen) |pi| path_fwd[pi] = path_rev[plen - 1 - pi];
                        try self.draft.rollbackSpecVerify(pos0 + 1, 0);
                        var off: usize = 0;
                        while (off < plen) {
                            const cn = @min(self.draft.max_batch, plen - off);
                            cur_lg = try self.draft.stepBatch(path_fwd[off .. off + cn], off + cn == plen);
                            off += cn;
                        }
                    }
                    last_exp = @intCast(u);
                    res.stats.draft_waves += 1;
                    enqueueTop8(&cand_pool, &cand_len, @intCast(u), c.depth, c.cum_prob, top8SoftmaxProbs(cur_lg, draft_temp), max_m, cfg.fork_prob, max_depth_cap);
                }
            }

            const tree = try TreeSpec.buildFromParents(raw_toks[0..n_nodes], raw_parents[0..n_nodes], raw_is_top1[0..n_nodes], verify_toks[0..n_nodes]);
            res.stats.draft_ns += roster.monotonicNs() -| t_d0;
            res.stats.total_drafted += (n_nodes - 1);

            // Build per-node child lookup table (`<= 8` children per node) for GPU exact child-logit extraction!
            var child_toks: [MAX_PREFILL_BATCH][MAX_NODE_CHILDREN]u32 = @splat(@splat(0xFFFF_FFFF));
            var child_nodes: [MAX_PREFILL_BATCH][MAX_NODE_CHILDREN]u8 = @splat(@splat(0));
            var child_cnt: [MAX_PREFILL_BATCH]u8 = @splat(0);
            for (1..n_nodes) |ci| {
                const p = tree.parent[ci];
                const cnt = child_cnt[p];
                if (cnt < MAX_NODE_CHILDREN) {
                    child_toks[p][cnt] = verify_toks[ci];
                    child_nodes[p][cnt] = @intCast(ci);
                    child_cnt[p] = cnt + 1;
                }
            }

            // 2. Single NVMe Sweep Arbitrary-Topology Tree Verification on Target (+ GPU Top-32 Summary!)
            const t_v0 = roster.monotonicNs();
            const io0 = self.target.io_ns;
            const gpu0 = self.target.gpu_ns;
            const br0 = self.target.bytes_read;
            const sums = try self.target.stepBatchVerifyTreeSummary(verify_toks[0..n_nodes], &tree, child_toks[0..n_nodes], eff_temp);
            res.stats.sweeps += 1;
            res.stats.verify_ns += roster.monotonicNs() -| t_v0;
            res.stats.verify_io_ns += self.target.io_ns -| io0;
            res.stats.verify_gpu_ns += self.target.gpu_ns -| gpu0;
            res.stats.verify_bytes_read += self.target.bytes_read -| br0;

            // 3. Tree Descent Verification (Bit-Exact Greedy / Exact Maximal-Coupling Stochastic / Opt-In Bounded-KL Tol)
            var win_nodes: [MAX_PREFILL_BATCH]u8 = undefined;
            win_nodes[0] = 0;
            var win_len: usize = 1;
            var cur_node: usize = 0;
            var off_greedy = false;
            var stop_hit = false;
            var aborted = false;
            var have_next = false;
            var next_tok: u32 = 0;

            while (!stop_hit and !aborted and res.emitted < max_tokens) {
                const sm = &sums[cur_node];
                const n_ch: usize = child_cnt[cur_node];

                if (!is_stoch) {
                    const t_top = sm.top_ids[0];
                    var matched_c: ?usize = null;
                    var used_tol = false;
                    for (0..n_ch) |k| {
                        const ci: usize = child_nodes[cur_node][k];
                        if (verify_toks[ci] == t_top) {
                            matched_c = ci;
                            break;
                        }
                    }
                    if (matched_c == null and cfg.spec_tol > 0.0 and n_ch > 0 and std.math.isFinite(sm.max_logit)) {
                        var best_ci: ?usize = null;
                        var best_gap: f32 = cfg.spec_tol + 1.0;
                        for (0..n_ch) |k| {
                            const clg = sm.child_logits[k];
                            if (!std.math.isFinite(clg)) continue;
                            const gap = sm.max_logit - clg;
                            if (gap <= cfg.spec_tol and gap < best_gap) {
                                best_gap = gap;
                                best_ci = child_nodes[cur_node][k];
                            }
                        }
                        if (best_ci) |bci| {
                            matched_c = bci;
                            used_tol = true;
                        }
                    }

                    if (matched_c) |mc| {
                        const acc_tok = verify_toks[mc];
                        if (win_len == 1) {
                            res.stats.depth1_tree_hits += 1;
                            if (tree.is_top1[mc]) res.stats.depth1_top1_hits += 1;
                        }
                        if (used_tol) res.stats.tol_accepted += 1;
                        if (!tree.is_top1[mc]) {
                            res.stats.alt_branch_hits += 1;
                            off_greedy = true;
                        }
                        win_nodes[win_len] = @intCast(mc);
                        win_len += 1;
                        cur_node = mc;
                        res.emitted += 1;
                        res.stats.total_accepted += 1;
                        res.stats.total_emitted += 1;
                        if (off_greedy) res.stats.alt_branch_rescued += 1;
                        if (isStopToken(t_cfg, acc_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, acc_tok)) aborted = true;
                        }
                    } else {
                        have_next = true;
                        next_tok = t_top;
                        res.emitted += 1;
                        res.stats.total_emitted += 1;
                        if (off_greedy and n_ch == 0) res.stats.alt_branch_rescued += 1;
                        if (isStopToken(t_cfg, next_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, next_tok)) aborted = true;
                        }
                        break;
                    }
                } else {
                    // Exact Maximal-Coupling Stochastic Tree Verification (Sequoia / SpecTree Optimal Transport):
                    // Because candidate set S = children(cur_node) is deterministic given drafter logits (independent of u),
                    // accepting child c_k with probability p_T(c_k) and otherwise sampling from p_T(v | v not in S)
                    // reproduces Target's EXACT categorical distribution while maximizing acceptance rate sum_{c in S} p_T(c)!
                    const sd = SupportDist.fromSummary(sm, cfg.temp, cfg.top_p, cfg.min_p);
                    const u: f64 = @floatCast(rng.nextF32());
                    var acc_p: f64 = 0.0;
                    var matched_c: ?usize = null;
                    for (0..n_ch) |k| {
                        const ci: usize = child_nodes[cur_node][k];
                        const pc = sd.probOf(verify_toks[ci]);
                        acc_p += pc;
                        if (u < acc_p) {
                            matched_c = ci;
                            break;
                        }
                    }

                    if (matched_c) |mc| {
                        const acc_tok = verify_toks[mc];
                        if (!tree.is_top1[mc]) {
                            res.stats.alt_branch_hits += 1;
                            off_greedy = true;
                        }
                        win_nodes[win_len] = @intCast(mc);
                        win_len += 1;
                        cur_node = mc;
                        res.emitted += 1;
                        res.stats.total_accepted += 1;
                        res.stats.total_emitted += 1;
                        if (off_greedy) res.stats.alt_branch_rescued += 1;
                        if (isStopToken(t_cfg, acc_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, acc_tok)) aborted = true;
                        }
                    } else {
                        // Sample from residual target distribution `S_sup \ children(cur_node)`
                        var rem_z: f64 = 0.0;
                        var is_ch_mask: u32 = 0;
                        for (0..sd.count) |i| {
                            var in_ch = false;
                            for (0..n_ch) |k| {
                                if (verify_toks[child_nodes[cur_node][k]] == sd.ids[i]) {
                                    in_ch = true;
                                    break;
                                }
                            }
                            if (in_ch) {
                                is_ch_mask |= (@as(u32, 1) << @as(u5, @intCast(i)));
                            } else {
                                rem_z += sd.probs[i];
                            }
                        }
                        var sampled_tok: u32 = sd.ids[0];
                        if (rem_z > 1.0e-12) {
                            const r = @as(f64, @floatCast(rng.nextF32())) * rem_z;
                            var cum: f64 = 0.0;
                            for (0..sd.count) |i| {
                                if (((is_ch_mask >> @as(u5, @intCast(i))) & 1) != 0) continue;
                                cum += sd.probs[i];
                                sampled_tok = sd.ids[i];
                                if (r <= cum) break;
                            }
                        }
                        have_next = true;
                        next_tok = sampled_tok;
                        res.emitted += 1;
                        res.stats.total_emitted += 1;
                        if (off_greedy and n_ch == 0) res.stats.alt_branch_rescued += 1;
                        if (isStopToken(t_cfg, next_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, next_tok)) aborted = true;
                        }
                        break;
                    }
                }
            }

            // 4. Zero-NVMe Arbitrary-Path Tree Rollback + KV Compaction + Drafter & MTP Sync
            const t_rb0 = roster.monotonicNs();
            const finishing = stop_hit or aborted or (res.emitted >= max_tokens);
            const keep_len: usize = if (finishing and !have_next) (win_len - 1) else win_len;
            const t_h_all = self.target.lastNormHiddenSlice(n_nodes);
            if (self.mtp_anchor) |a| {
                if (keep_len > 0) {
                    const last_nd: usize = win_nodes[keep_len - 1];
                    @memcpy(a.prev_h_fn(a.ctx), t_h_all[last_nd * D .. (last_nd + 1) * D]);
                    a.set_has_prev_h_fn(a.ctx, true);
                }
            }
            try self.target.rollbackSpecVerifyPath(pos0, win_nodes[0..keep_len]);
            try self.draft.rollbackSpecVerify(pos0 + 1, 0);

            if (finishing) {
                if (keep_len > 1) {
                    for (1..keep_len) |i| {
                        draft_pending[i - 1] = verify_toks[win_nodes[i]];
                        if (mtp_pend_h) |mh| {
                            const src_nd: usize = win_nodes[i - 1];
                            @memcpy(mh[(i - 1) * D .. i * D], t_h_all[src_nd * D .. (src_nd + 1) * D]);
                        }
                    }
                    if (self.mtp_anchor) |a| {
                        _ = try a.extend_fn(a.ctx, draft_pending[0 .. keep_len - 1], mtp_pend_h.?[0 .. (keep_len - 1) * D], false, draft_temp);
                    }
                    var off: usize = 0;
                    const tot_sync = keep_len - 1;
                    while (off < tot_sync) {
                        const cn = @min(self.draft.max_batch, tot_sync - off);
                        _ = try self.draft.stepBatch(draft_pending[off .. off + cn], false);
                        off += cn;
                    }
                }
                res.stats.rollback_ns += roster.monotonicNs() -| t_rb0;
                res.hit_eos = stop_hit;
                res.aborted = aborted;
                if (!stop_hit) {
                    res.last_pending_tok = if (have_next) next_tok else verify_toks[win_nodes[win_len - 1]];
                }
                break;
            } else {
                n_dp = 0;
                for (1..keep_len) |i| {
                    draft_pending[n_dp] = verify_toks[win_nodes[i]];
                    if (mtp_pend_h) |mh| {
                        const src_nd: usize = win_nodes[i - 1];
                        @memcpy(mh[n_dp * D .. (n_dp + 1) * D], t_h_all[src_nd * D .. (src_nd + 1) * D]);
                    }
                    n_dp += 1;
                }
                draft_pending[n_dp] = next_tok;
                if (mtp_pend_h) |mh| {
                    const last_nd: usize = win_nodes[keep_len - 1];
                    @memcpy(mh[n_dp * D .. (n_dp + 1) * D], t_h_all[last_nd * D .. (last_nd + 1) * D]);
                }
                n_dp += 1;
                res.stats.rollback_ns += roster.monotonicNs() -| t_rb0;
                cur_tok = next_tok;
            }
        }

        // Sync any remaining un-digested accepted tree tokens onto `draft` if loop ended at `eff_max_seq`
        if (n_dp > 1) {
            const sync_n = @min(n_dp - 1, eff_max_seq -| self.draft.cur_pos);
            var off: usize = 0;
            while (off < sync_n) {
                const cn = @min(self.draft.max_batch, sync_n - off);
                _ = try self.draft.stepBatch(draft_pending[off .. off + cn], false);
                off += cn;
            }
            res.last_pending_tok = cur_tok;
        } else if (!res.hit_eos and !res.aborted and res.last_pending_tok == null and res.emitted > 0) {
            res.last_pending_tok = cur_tok;
        }
        return res;
    }

    /// Generates up to `max_tokens` lossless tokens starting from `init_logits` (exact greedy when `temp <= 1e-5`,
    /// exact Maximal-Coupling Stochastic Tree / Leviathan-Chen rejection sampling when `temp > 1e-5`), keeping BOTH target & drafter synchronized!
    pub fn generateFromLogits(
        self: *SpeculativeSession,
        alloc: std.mem.Allocator,
        init_logits: []const f32,
        max_tokens: usize,
        cfg: SpecConfig,
        on_token_ctx: ?*anyopaque,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) anyerror!bool,
    ) !SpecGenResult {
        if (cfg.tree_branches >= 2 and cfg.rep_penalty == 1.0) {
            return self.generateFromLogitsTree(init_logits, max_tokens, cfg, on_token_ctx, on_token);
        }
        errdefer self.target.drainFirstLayerPrefetch();
        var res = SpecGenResult{};
        if (max_tokens == 0) return res;
        if (self.target.cur_pos != self.draft.cur_pos) return error.SpecStateDesync;

        const t_cfg = self.target.hdr.cfg;
        const d_cfg = self.draft.hdr.cfg;
        const eff_max_seq = @min(self.target.max_seq, self.draft.max_seq);
        const fast_greedy = (cfg.temp <= 1.0e-5 and cfg.rep_penalty == 1.0);
        const eff_temp: f32 = if (cfg.temp > 1.0e-5) cfg.temp else 1.0;
        const s_cfg = roster.SamplerConfig{
            .temp = if (cfg.temp <= 1.0e-5) 0.0 else cfg.temp,
            .top_p = cfg.top_p,
            .min_p = cfg.min_p,
            .rep_penalty = cfg.rep_penalty,
            .seed = cfg.seed,
        };
        var rng = roster.Rng.init(cfg.seed);

        var hist: std.ArrayList(u32) = .empty;
        defer hist.deinit(alloc);

        // 1. Sample & emit initial token from prefill logits
        const tok0: u32 = if (fast_greedy)
            argmaxWithTop1Prob(init_logits, false).id
        else
            roster.sampleFromLogits(init_logits, hist.items, s_cfg, &rng);
        res.emitted = 1;
        if (isStopToken(t_cfg, tok0)) {
            res.hit_eos = true;
            return res;
        }
        if (cfg.rep_penalty != 1.0) try hist.append(alloc, tok0);
        if (on_token) |cb| {
            if (!try cb(on_token_ctx, tok0)) {
                res.aborted = true;
                res.last_pending_tok = tok0;
                return res;
            }
        }
        if (res.emitted >= max_tokens or self.target.cur_pos >= eff_max_seq) {
            res.last_pending_tok = tok0;
            return res;
        }

        const draft_k_cap = @max(@as(usize, 1), @min(cfg.draft_k, self.max_spec_b - 1));
        var draft_toks: [MAX_PREFILL_BATCH]u32 = undefined;
        var verify_toks: [MAX_PREFILL_BATCH]u32 = undefined;
        var draft_dists: [MAX_PREFILL_BATCH]roster.SparseDist = undefined;
        var lin_child_toks: [MAX_PREFILL_BATCH][MAX_NODE_CHILDREN]u32 = @splat(@splat(0xFFFF_FFFF));

        var cur_tok: u32 = tok0;
        var draft_carry: ?u32 = null;

        while (res.emitted < max_tokens and self.target.cur_pos < eff_max_seq) {
            const pos0 = self.target.cur_pos;
            const rem_gen = max_tokens - res.emitted;
            const rem_ctx = eff_max_seq - pos0 - 1;
            const k_lim = @min(draft_k_cap, @min(rem_gen, rem_ctx));

            // Single remaining context slot or single remaining token: direct 1-token step!
            if (k_lim == 0 or rem_gen == 1) {
                const t_d0 = roster.monotonicNs();
                if (draft_carry) |dc| {
                    if (self.draft.max_batch >= 2) {
                        _ = try self.draft.stepBatch(&[_]u32{ dc, cur_tok }, false);
                    } else {
                        _ = try self.draft.stepBatch(&[_]u32{dc}, false);
                        _ = try self.draft.stepBatch(&[_]u32{cur_tok}, false);
                    }
                    draft_carry = null;
                } else {
                    _ = try self.draft.stepBatch(&[_]u32{cur_tok}, false);
                }
                res.stats.draft_ns += roster.monotonicNs() -| t_d0;

                const t_v0 = roster.monotonicNs();
                const io0 = self.target.io_ns;
                const gpu0 = self.target.gpu_ns;
                const br0 = self.target.bytes_read;
                const t_lg = try self.target.stepToken(cur_tok);
                res.stats.sweeps += 1;
                res.stats.verify_ns += roster.monotonicNs() -| t_v0;
                res.stats.verify_io_ns += self.target.io_ns -| io0;
                res.stats.verify_gpu_ns += self.target.gpu_ns -| gpu0;
                res.stats.verify_bytes_read += self.target.bytes_read -| br0;

                const next_tok: u32 = if (fast_greedy)
                    argmaxWithTop1Prob(t_lg, false).id
                else
                    roster.sampleFromLogits(t_lg, hist.items, s_cfg, &rng);
                res.emitted += 1;
                res.stats.total_emitted += 1;
                if (isStopToken(t_cfg, next_tok)) {
                    res.hit_eos = true;
                } else {
                    if (cfg.rep_penalty != 1.0) try hist.append(alloc, next_tok);
                    if (on_token) |cb| {
                        if (!try cb(on_token_ctx, next_tok)) res.aborted = true;
                    }
                    res.last_pending_tok = next_tok;
                }
                break;
            }

            // 2. Draft Phase on GPU-resident drafter (`cur_tok` -> `d_0 .. d_{k_actual-1}`)
            self.target.startFirstLayerPrefetch();
            const t_d0 = roster.monotonicNs();
            const base_hist_len = hist.items.len;
            const d0_lg = if (draft_carry) |dc| blk: {
                draft_carry = null;
                if (self.draft.max_batch >= 2) {
                    break :blk try self.draft.stepBatch(&[_]u32{ dc, cur_tok }, true);
                }
                _ = try self.draft.stepBatch(&[_]u32{dc}, false);
                break :blk try self.draft.stepToken(cur_tok);
            } else try self.draft.stepToken(cur_tok);

            try self.draft.captureBaseSnapshot();

            var k_actual: usize = 0;
            const need_prob = (cfg.min_draft_prob > 0.0);
            {
                var d0_tok: u32 = 0;
                var d0_prob: f32 = 1.0;
                if (fast_greedy) {
                    const ap = argmaxWithTop1Prob(d0_lg, need_prob);
                    d0_tok = ap.id;
                    d0_prob = ap.prob;
                } else {
                    draft_dists[0] = roster.SparseDist.fromLogits(d0_lg, hist.items, s_cfg);
                    d0_tok = draft_dists[0].sample(&rng);
                    d0_prob = draft_dists[0].probOf(d0_tok);
                }
                draft_toks[0] = d0_tok;
                k_actual = 1;
                if (cfg.rep_penalty != 1.0) try hist.append(alloc, d0_tok);

                var keep_drafting = !isStopToken(d_cfg, d0_tok) and (!need_prob or d0_prob >= cfg.min_draft_prob);
                while (keep_drafting and k_actual < k_lim) {
                    const slot_j = k_actual - 1;
                    const dj_lg = try self.draft.stepTokenCaptureSpec(draft_toks[slot_j], slot_j);
                    var dj_tok: u32 = 0;
                    var dj_prob: f32 = 1.0;
                    if (fast_greedy) {
                        const ap = argmaxWithTop1Prob(dj_lg, need_prob);
                        dj_tok = ap.id;
                        dj_prob = ap.prob;
                    } else {
                        draft_dists[k_actual] = roster.SparseDist.fromLogits(dj_lg, hist.items, s_cfg);
                        dj_tok = draft_dists[k_actual].sample(&rng);
                        dj_prob = draft_dists[k_actual].probOf(dj_tok);
                    }
                    draft_toks[k_actual] = dj_tok;
                    k_actual += 1;
                    if (cfg.rep_penalty != 1.0) try hist.append(alloc, dj_tok);
                    if (isStopToken(d_cfg, dj_tok) or (need_prob and dj_prob < cfg.min_draft_prob)) {
                        keep_drafting = false;
                    }
                }
            }
            hist.items.len = base_hist_len;
            res.stats.draft_ns += roster.monotonicNs() -| t_d0;
            res.stats.total_drafted += k_actual;

            // 3. Single Batched NVMe Verification Sweep on Target (`[cur_tok, d_0 .. d_{k_actual-1}]`, GPU Top-32 Summary!)
            verify_toks[0] = cur_tok;
            @memcpy(verify_toks[1 .. 1 + k_actual], draft_toks[0..k_actual]);
            for (0..k_actual) |j| {
                lin_child_toks[j] = @splat(0xFFFF_FFFF);
                lin_child_toks[j][0] = draft_toks[j];
            }
            lin_child_toks[k_actual] = @splat(0xFFFF_FFFF);

            const t_v0 = roster.monotonicNs();
            const io0 = self.target.io_ns;
            const gpu0 = self.target.gpu_ns;
            const br0 = self.target.bytes_read;
            const sums = try self.target.stepBatchVerifySummary(verify_toks[0 .. 1 + k_actual], lin_child_toks[0 .. 1 + k_actual], eff_temp);
            res.stats.sweeps += 1;
            res.stats.verify_ns += roster.monotonicNs() -| t_v0;
            res.stats.verify_io_ns += self.target.io_ns -| io0;
            res.stats.verify_gpu_ns += self.target.gpu_ns -| gpu0;
            res.stats.verify_bytes_read += self.target.bytes_read -| br0;

            // 4. Exact Verification (Greedy / Opt-In Tol / Leviathan-Chen Rejection Sampling)
            var n_acc: usize = 0;
            var rejected = false;
            var stop_hit = false;
            var aborted = false;
            var have_next = false;
            var next_tok: u32 = 0;

            for (0..k_actual) |j| {
                const sm = &sums[j];
                const vr: roster.SpecVerifyResult = if (fast_greedy) blk: {
                    const top_id = sm.top_ids[0];
                    if (draft_toks[j] == top_id) {
                        break :blk .{ .accepted = true, .token = top_id };
                    }
                    if (cfg.spec_tol > 0.0 and std.math.isFinite(sm.max_logit) and std.math.isFinite(sm.child_logits[0]) and (sm.max_logit - sm.child_logits[0]) <= cfg.spec_tol) {
                        res.stats.tol_accepted += 1;
                        break :blk .{ .accepted = true, .token = draft_toks[j] };
                    }
                    break :blk .{ .accepted = false, .token = top_id };
                } else blk: {
                    const t_dist = sparseDistFromSummary(sm, hist.items, s_cfg, draft_toks[j], sm.child_logits[0]);
                    break :blk roster.speculativeVerifyStep(draft_toks[j], &draft_dists[j], &t_dist, s_cfg, &rng);
                };

                if (vr.accepted) {
                    n_acc += 1;
                    res.emitted += 1;
                    res.stats.total_accepted += 1;
                    res.stats.total_emitted += 1;
                    if (isStopToken(t_cfg, draft_toks[j])) {
                        stop_hit = true;
                        break;
                    }
                    if (cfg.rep_penalty != 1.0) try hist.append(alloc, draft_toks[j]);
                    if (on_token) |cb| {
                        if (!try cb(on_token_ctx, draft_toks[j])) {
                            aborted = true;
                            break;
                        }
                    }
                    if (res.emitted >= max_tokens) break;
                } else {
                    rejected = true;
                    have_next = true;
                    next_tok = vr.token;
                    res.emitted += 1;
                    res.stats.total_emitted += 1;
                    if (isStopToken(t_cfg, next_tok)) {
                        stop_hit = true;
                    } else {
                        if (cfg.rep_penalty != 1.0) try hist.append(alloc, next_tok);
                        if (on_token) |cb| {
                            if (!try cb(on_token_ctx, next_tok)) aborted = true;
                        }
                    }
                    break;
                }
            }

            if (!rejected and !stop_hit and !aborted and res.emitted < max_tokens) {
                const bsm = &sums[k_actual];
                next_tok = if (fast_greedy)
                    bsm.top_ids[0]
                else blk: {
                    const bd = sparseDistFromSummary(bsm, hist.items, s_cfg, null, -std.math.inf(f32));
                    break :blk bd.sample(&rng);
                };
                have_next = true;
                res.emitted += 1;
                res.stats.total_emitted += 1;
                if (isStopToken(t_cfg, next_tok)) {
                    stop_hit = true;
                } else {
                    if (cfg.rep_penalty != 1.0) try hist.append(alloc, next_tok);
                    if (on_token) |cb| {
                        if (!try cb(on_token_ctx, next_tok)) aborted = true;
                    }
                }
            }

            // 5. Exact Zero-NVMe GDN State Replay Rollback & Target/Drafter Sync
            const t_rb0 = roster.monotonicNs();
            const finishing = stop_hit or aborted or (res.emitted >= max_tokens);
            if (finishing) {
                const keep_target: usize = if (have_next) (1 + n_acc) else n_acc;
                if (keep_target < 1 + k_actual) {
                    try self.target.rollbackSpecVerify(pos0, keep_target);
                }
                const draft_keep: usize = keep_target - 1; // 0 .. k_actual
                if (draft_keep < k_actual - 1) {
                    try self.draft.rollbackSpecVerify(pos0 + 1, draft_keep);
                } else if (draft_keep == k_actual) {
                    _ = try self.draft.stepBatch(&[_]u32{draft_toks[k_actual - 1]}, false);
                }
                res.stats.rollback_ns += roster.monotonicNs() -| t_rb0;
                res.hit_eos = stop_hit;
                res.aborted = aborted;
                if (!stop_hit) {
                    res.last_pending_tok = if (have_next) next_tok else draft_toks[n_acc - 1];
                }
                break;
            } else {
                const keep_target: usize = 1 + n_acc;
                if (keep_target < 1 + k_actual) {
                    try self.target.rollbackSpecVerify(pos0, keep_target);
                }
                if (n_acc < k_actual - 1) {
                    try self.draft.rollbackSpecVerify(pos0 + 1, n_acc);
                } else if (n_acc == k_actual) {
                    draft_carry = draft_toks[k_actual - 1];
                }
                res.stats.rollback_ns += roster.monotonicNs() -| t_rb0;
                cur_tok = next_tok;
            }
        }

        if (draft_carry) |dc| {
            if (self.draft.cur_pos < eff_max_seq) _ = try self.draft.stepBatch(&[_]u32{dc}, false);
            res.last_pending_tok = cur_tok;
        } else if (!res.hit_eos and !res.aborted and res.last_pending_tok == null and res.emitted > 0) {
            res.last_pending_tok = cur_tok;
        }
        return res;
    }
};

// ============================================================================
// Pure-Zig Independent CPU Reference Oracle (Verbatim `modeling_qwen3_5.py`)
// ============================================================================

const CpuRefModel = struct {
    alloc: std.mem.Allocator,
    hdr: Qwen35Header,
    embed: []f32, // [V * D]
    final_norm: []f32, // [D]
    lm_head: []f32, // [V * D]
    layers: []LayerF32,
    gdn_states: [][]f32,
    gdn_conv: [][]f32,
    k_cache: [][]f32,
    v_cache: [][]f32,
    max_seq: usize,
    cur_pos: usize = 0,

    const LayerF32 = struct {
        is_full_attn: bool,
        in_norm: []f32,
        post_norm: []f32,
        // GDN
        conv_w: []f32 = &.{},
        a_log: []f32 = &.{},
        dt_bias: []f32 = &.{},
        gdn_norm: []f32 = &.{},
        in_proj_qkv: []f32 = &.{},
        in_proj_z: []f32 = &.{},
        in_proj_a: []f32 = &.{},
        in_proj_b: []f32 = &.{},
        out_proj: []f32 = &.{},
        // Full Attn
        q_norm: []f32 = &.{},
        k_norm: []f32 = &.{},
        q_proj: []f32 = &.{},
        k_proj: []f32 = &.{},
        v_proj: []f32 = &.{},
        o_proj: []f32 = &.{},
        // MLP
        gate_proj: []f32,
        up_proj: []f32,
        down_proj: []f32,
    };

    fn loadMatFromPack(
        alloc: std.mem.Allocator,
        fd: std.c.fd_t,
        base_off: u64,
        ms: MatSlice,
        rows: usize,
        cols: usize,
        codec: roster.MatrixCodec,
    ) ![]f32 {
        const out = try alloc.alloc(f32, rows * cols);
        errdefer alloc.free(out);
        const rd = try alloc.alignedAlloc(u8, .fromByteUnits(64), @intCast(ms.data_len));
        defer alloc.free(rd);
        try preadExact(fd, rd, base_off + ms.data_off);
        const rs = try alloc.alignedAlloc(u8, .fromByteUnits(64), @max(@as(usize, @intCast(ms.sc_len)), 64));
        defer alloc.free(rs);
        if (ms.sc_len > 0) try preadExact(fd, rs[0..@intCast(ms.sc_len)], base_off + ms.sc_off);

        const row_d: usize = @intCast(try matrixDataBytesU64(1, cols, codec));
        const row_s: usize = @intCast(try matrixScaleBytesU64(1, cols, codec));
        for (0..rows) |r| {
            const sc_r = if (row_s > 0) rs[r * row_s .. (r + 1) * row_s] else &[_]u8{};
            try dequantRowF32(codec, cols, rd[r * row_d .. (r + 1) * row_d], sc_r, out[r * cols .. (r + 1) * cols]);
        }
        return out;
    }

    fn loadVecFromPack(alloc: std.mem.Allocator, fd: std.c.fd_t, off: u64, len: usize) ![]f32 {
        const out = try alloc.alloc(f32, len);
        errdefer alloc.free(out);
        try preadExact(fd, std.mem.sliceAsBytes(out), off);
        return out;
    }

    /// Loads exact dequantized weights directly from `.jns` so CPU vs GPU parity isolates kernel math!
    fn loadFromPack(alloc: std.mem.Allocator, pack_path: []const u8, max_seq: usize) !CpuRefModel {
        const pz = try alloc.dupeSentinel(u8, pack_path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);

        var hdr_b: [HEADER_SIZE]u8 = undefined;
        try preadExact(fd, &hdr_b, 0);
        const hdr = try Qwen35Header.decode(&hdr_b);
        const cfg = hdr.cfg;
        const codecs = hdr.codecs;
        const gl = try GdnLayerLayout.compute(cfg, codecs);
        const al = try AttnLayerLayout.compute(cfg, codecs);

        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const V: usize = cfg.vocab_size;

        const embed = try loadMatFromPack(alloc, fd, 0, hdr.embed, V, D, codecs.embed);
        const final_norm = try loadVecFromPack(alloc, fd, hdr.final_norm_off, D);
        const lm_head = try loadMatFromPack(alloc, fd, 0, hdr.lm_head, V, D, codecs.lm_head);

        const layers = try alloc.alloc(LayerF32, cfg.num_layers);
        for (0..cfg.num_layers) |l| {
            const lo = hdr.layer_offsets[l];
            if (cfg.isFullAttn(l)) {
                const Q: usize = @intCast(cfg.qDim());
                const QG: usize = @intCast(cfg.qGateDim());
                const KV: usize = @intCast(cfg.kvDim());
                const HD: usize = cfg.head_dim;
                layers[l] = .{
                    .is_full_attn = true,
                    .in_norm = try loadVecFromPack(alloc, fd, lo + al.in_norm_off, D),
                    .post_norm = try loadVecFromPack(alloc, fd, lo + al.post_norm_off, D),
                    .q_norm = try loadVecFromPack(alloc, fd, lo + al.q_norm_off, HD),
                    .k_norm = try loadVecFromPack(alloc, fd, lo + al.k_norm_off, HD),
                    .q_proj = try loadMatFromPack(alloc, fd, lo, al.q_proj, QG, D, codecs.attn),
                    .k_proj = try loadMatFromPack(alloc, fd, lo, al.k_proj, KV, D, codecs.attn),
                    .v_proj = try loadMatFromPack(alloc, fd, lo, al.v_proj, KV, D, codecs.attn),
                    .o_proj = try loadMatFromPack(alloc, fd, lo, al.o_proj, D, Q, codecs.attn),
                    .gate_proj = try loadMatFromPack(alloc, fd, lo, al.gate_proj, F, D, codecs.mlp),
                    .up_proj = try loadMatFromPack(alloc, fd, lo, al.up_proj, F, D, codecs.mlp),
                    .down_proj = try loadMatFromPack(alloc, fd, lo, al.down_proj, D, F, codecs.mlp),
                };
            } else {
                const C: usize = @intCast(cfg.gdnConvDim());
                const VAL: usize = @intCast(cfg.gdnValDim());
                const VH: usize = cfg.gdn_num_v_heads;
                const VD: usize = cfg.gdn_head_v_dim;
                layers[l] = .{
                    .is_full_attn = false,
                    .in_norm = try loadVecFromPack(alloc, fd, lo + gl.in_norm_off, D),
                    .post_norm = try loadVecFromPack(alloc, fd, lo + gl.post_norm_off, D),
                    .conv_w = try loadVecFromPack(alloc, fd, lo + gl.conv_w_off, C * 4),
                    .a_log = try loadVecFromPack(alloc, fd, lo + gl.a_log_off, VH),
                    .dt_bias = try loadVecFromPack(alloc, fd, lo + gl.dt_bias_off, VH),
                    .gdn_norm = try loadVecFromPack(alloc, fd, lo + gl.gdn_norm_off, VD),
                    .in_proj_qkv = try loadMatFromPack(alloc, fd, lo, gl.in_proj_qkv, C, D, codecs.attn),
                    .in_proj_z = try loadMatFromPack(alloc, fd, lo, gl.in_proj_z, VAL, D, codecs.attn),
                    .in_proj_a = try loadMatFromPack(alloc, fd, lo, gl.in_proj_a, VH, D, codecs.gdn_ab),
                    .in_proj_b = try loadMatFromPack(alloc, fd, lo, gl.in_proj_b, VH, D, codecs.gdn_ab),
                    .out_proj = try loadMatFromPack(alloc, fd, lo, gl.out_proj, D, VAL, codecs.attn),
                    .gate_proj = try loadMatFromPack(alloc, fd, lo, gl.gate_proj, F, D, codecs.mlp),
                    .up_proj = try loadMatFromPack(alloc, fd, lo, gl.up_proj, F, D, codecs.mlp),
                    .down_proj = try loadMatFromPack(alloc, fd, lo, gl.down_proj, D, F, codecs.mlp),
                };
            }
        }

        const n_gdn = cfg.numGdnLayers();
        const n_attn = cfg.numAttnLayers();
        const gdn_states = try alloc.alloc([]f32, n_gdn);
        const gdn_conv = try alloc.alloc([]f32, n_gdn);
        for (0..n_gdn) |i| {
            gdn_states[i] = try alloc.alloc(f32, @as(usize, cfg.gdn_num_v_heads) * cfg.gdn_head_k_dim * cfg.gdn_head_v_dim);
            @memset(gdn_states[i], 0);
            gdn_conv[i] = try alloc.alloc(f32, @as(usize, @intCast(cfg.gdnConvDim())) * 3);
            @memset(gdn_conv[i], 0);
        }
        const k_cache = try alloc.alloc([]f32, n_attn);
        const v_cache = try alloc.alloc([]f32, n_attn);
        for (0..n_attn) |i| {
            k_cache[i] = try alloc.alloc(f32, max_seq * @as(usize, @intCast(cfg.kvDim())));
            @memset(k_cache[i], 0);
            v_cache[i] = try alloc.alloc(f32, max_seq * @as(usize, @intCast(cfg.kvDim())));
            @memset(v_cache[i], 0);
        }

        return .{
            .alloc = alloc,
            .hdr = hdr,
            .embed = embed,
            .final_norm = final_norm,
            .lm_head = lm_head,
            .layers = layers,
            .gdn_states = gdn_states,
            .gdn_conv = gdn_conv,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .max_seq = max_seq,
        };
    }

    fn deinit(self: *CpuRefModel) void {
        for (self.gdn_states) |s| self.alloc.free(s);
        for (self.gdn_conv) |s| self.alloc.free(s);
        for (self.k_cache) |s| self.alloc.free(s);
        for (self.v_cache) |s| self.alloc.free(s);
        self.alloc.free(self.gdn_states);
        self.alloc.free(self.gdn_conv);
        self.alloc.free(self.k_cache);
        self.alloc.free(self.v_cache);
        for (self.layers) |l| {
            self.alloc.free(l.in_norm);
            self.alloc.free(l.post_norm);
            if (l.is_full_attn) {
                self.alloc.free(l.q_norm);
                self.alloc.free(l.k_norm);
                self.alloc.free(l.q_proj);
                self.alloc.free(l.k_proj);
                self.alloc.free(l.v_proj);
                self.alloc.free(l.o_proj);
            } else {
                self.alloc.free(l.conv_w);
                self.alloc.free(l.a_log);
                self.alloc.free(l.dt_bias);
                self.alloc.free(l.gdn_norm);
                self.alloc.free(l.in_proj_qkv);
                self.alloc.free(l.in_proj_z);
                self.alloc.free(l.in_proj_a);
                self.alloc.free(l.in_proj_b);
                self.alloc.free(l.out_proj);
            }
            self.alloc.free(l.gate_proj);
            self.alloc.free(l.up_proj);
            self.alloc.free(l.down_proj);
        }
        self.alloc.free(self.layers);
        self.alloc.free(self.lm_head);
        self.alloc.free(self.final_norm);
        self.alloc.free(self.embed);
    }

    fn rmsNorm(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
        var sq_sum: f64 = 0.0;
        for (x) |v| sq_sum += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(sq_sum / @as(f64, @floatFromInt(x.len)) + @as(f64, eps)));
        for (x, 0..) |v, i| out[i] = v * inv * w[i];
    }

    fn matvec(x: []const f32, w: []const f32, out: []f32) void {
        const cols = x.len;
        for (0..out.len) |r| {
            var s: f64 = 0.0;
            for (0..cols) |c| s += @as(f64, x[c]) * @as(f64, w[r * cols + c]);
            out[r] = @floatCast(s);
        }
    }

    fn silu(x: f32) f32 {
        return x / (1.0 + @exp(-x));
    }

    fn sigmoid(x: f32) f32 {
        return 1.0 / (1.0 + @exp(-x));
    }

    fn softplus(x: f32) f32 {
        return if (x > 20.0) x else @log(1.0 + @exp(x));
    }

    fn stepToken(self: *CpuRefModel, tok: u32, logits_out: []f32) !void {
        const cfg = self.hdr.cfg;
        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const pos = self.cur_pos;

        const x = try self.alloc.alloc(f32, D);
        defer self.alloc.free(x);
        const xn = try self.alloc.alloc(f32, D);
        defer self.alloc.free(xn);
        const delta = try self.alloc.alloc(f32, D);
        defer self.alloc.free(delta);
        const mg = try self.alloc.alloc(f32, F);
        defer self.alloc.free(mg);
        const mu = try self.alloc.alloc(f32, F);
        defer self.alloc.free(mu);
        @memcpy(x, self.embed[tok * D .. (tok + 1) * D]);

        for (0..cfg.num_layers) |l| {
            const lay = self.layers[l];
            rmsNorm(x, lay.in_norm, xn, cfg.rms_norm_eps);

            if (!lay.is_full_attn) {
                const gi = cfg.gdnLayerIdx(l);
                const C: usize = @intCast(cfg.gdnConvDim());
                const KDIM: usize = @intCast(cfg.gdnKeyDim());
                const VAL: usize = @intCast(cfg.gdnValDim());
                const KH: usize = cfg.gdn_num_k_heads;
                const VH: usize = cfg.gdn_num_v_heads;
                const KD: usize = cfg.gdn_head_k_dim;
                const VD: usize = cfg.gdn_head_v_dim;

                const qkv = try self.alloc.alloc(f32, C);
                defer self.alloc.free(qkv);
                const qkv_s = try self.alloc.alloc(f32, C);
                defer self.alloc.free(qkv_s);
                const z = try self.alloc.alloc(f32, VAL);
                defer self.alloc.free(z);
                const a_v = try self.alloc.alloc(f32, VH);
                defer self.alloc.free(a_v);
                const b_v = try self.alloc.alloc(f32, VH);
                defer self.alloc.free(b_v);
                const g_out = try self.alloc.alloc(f32, VAL);
                defer self.alloc.free(g_out);

                matvec(xn, lay.in_proj_qkv, qkv);
                matvec(xn, lay.in_proj_z, z);
                matvec(xn, lay.in_proj_a, a_v);
                matvec(xn, lay.in_proj_b, b_v);

                const cst = self.gdn_conv[gi];
                for (0..C) |c| {
                    const s0 = cst[c * 3 + 0];
                    const s1 = cst[c * 3 + 1];
                    const s2 = cst[c * 3 + 2];
                    const cur = qkv[c];
                    const y = lay.conv_w[c * 4 + 0] * s0 + lay.conv_w[c * 4 + 1] * s1 + lay.conv_w[c * 4 + 2] * s2 + lay.conv_w[c * 4 + 3] * cur;
                    cst[c * 3 + 0] = s1;
                    cst[c * 3 + 1] = s2;
                    cst[c * 3 + 2] = cur;
                    qkv_s[c] = silu(y);
                }

                const S = self.gdn_states[gi];
                const q_hat = try self.alloc.alloc(f32, KD);
                defer self.alloc.free(q_hat);
                const k_hat = try self.alloc.alloc(f32, KD);
                defer self.alloc.free(k_hat);
                const ov = try self.alloc.alloc(f32, VD);
                defer self.alloc.free(ov);
                const on = try self.alloc.alloc(f32, VD);
                defer self.alloc.free(on);

                const v_per_k = VH / KH;
                for (0..VH) |hv| {
                    const hk = hv / v_per_k;
                    const qs = qkv_s[hk * KD .. (hk + 1) * KD];
                    const ks = qkv_s[KDIM + hk * KD .. KDIM + (hk + 1) * KD];
                    const vs = qkv_s[2 * KDIM + hv * VD .. 2 * KDIM + (hv + 1) * VD];

                    var sq_q: f64 = 0.0;
                    var sq_k: f64 = 0.0;
                    for (0..KD) |k| {
                        sq_q += @as(f64, qs[k]) * @as(f64, qs[k]);
                        sq_k += @as(f64, ks[k]) * @as(f64, ks[k]);
                    }
                    const inv_q: f32 = @floatCast((1.0 / @sqrt(sq_q + 1.0e-6)) / @sqrt(@as(f64, @floatFromInt(KD))));
                    const inv_k: f32 = @floatCast(1.0 / @sqrt(sq_k + 1.0e-6));
                    for (0..KD) |k| {
                        q_hat[k] = qs[k] * inv_q;
                        k_hat[k] = ks[k] * inv_k;
                    }

                    const decay: f32 = @exp(-@exp(lay.a_log[hv]) * softplus(a_v[hv] + lay.dt_bias[hv]));
                    const beta: f32 = sigmoid(b_v[hv]);
                    const sh = S[hv * KD * VD .. (hv + 1) * KD * VD];

                    for (0..VD) |vj| {
                        var kv_mem: f64 = 0.0;
                        for (0..KD) |ki| {
                            const sv = sh[ki * VD + vj] * decay;
                            sh[ki * VD + vj] = sv;
                            kv_mem += @as(f64, sv) * @as(f64, k_hat[ki]);
                        }
                        const d_v: f32 = (vs[vj] - @as(f32, @floatCast(kv_mem))) * beta;
                        var acc: f64 = 0.0;
                        for (0..KD) |ki| {
                            const sv = sh[ki * VD + vj] + k_hat[ki] * d_v;
                            sh[ki * VD + vj] = sv;
                            acc += @as(f64, sv) * @as(f64, q_hat[ki]);
                        }
                        ov[vj] = @floatCast(acc);
                    }
                    rmsNorm(ov, lay.gdn_norm, on, cfg.rms_norm_eps);
                    for (0..VD) |vj| g_out[hv * VD + vj] = on[vj] * silu(z[hv * VD + vj]);
                }
                matvec(g_out, lay.out_proj, delta);
            } else {
                const ai = cfg.attnLayerIdx(l);
                const Q: usize = @intCast(cfg.qDim());
                const QG: usize = @intCast(cfg.qGateDim());
                const KV: usize = @intCast(cfg.kvDim());
                const QH: usize = cfg.num_q_heads;
                const KVH: usize = cfg.num_kv_heads;
                const HD: usize = cfg.head_dim;
                const rdim: usize = cfg.rotary_dim;
                const half_r = rdim / 2;

                const qg = try self.alloc.alloc(f32, QG);
                defer self.alloc.free(qg);
                const kr = try self.alloc.alloc(f32, KV);
                defer self.alloc.free(kr);
                const vr = try self.alloc.alloc(f32, KV);
                defer self.alloc.free(vr);
                const q_v = try self.alloc.alloc(f32, Q);
                defer self.alloc.free(q_v);
                const g_v = try self.alloc.alloc(f32, Q);
                defer self.alloc.free(g_v);
                const a_out = try self.alloc.alloc(f32, Q);
                defer self.alloc.free(a_out);

                matvec(xn, lay.q_proj, qg);
                matvec(xn, lay.k_proj, kr);
                matvec(xn, lay.v_proj, vr);

                for (0..QH) |h| {
                    rmsNorm(qg[h * 2 * HD .. h * 2 * HD + HD], lay.q_norm, q_v[h * HD .. (h + 1) * HD], cfg.rms_norm_eps);
                    @memcpy(g_v[h * HD .. (h + 1) * HD], qg[h * 2 * HD + HD .. (h + 1) * 2 * HD]);
                    for (0..half_r) |i| {
                        const freq = std.math.pow(f64, @as(f64, cfg.rope_theta), -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rdim)));
                        const ang = @as(f64, @floatFromInt(pos)) * freq;
                        const cs: f32 = @floatCast(@cos(ang));
                        const sn: f32 = @floatCast(@sin(ang));
                        const x0 = q_v[h * HD + i];
                        const x1 = q_v[h * HD + i + half_r];
                        q_v[h * HD + i] = x0 * cs - x1 * sn;
                        q_v[h * HD + i + half_r] = x1 * cs + x0 * sn;
                    }
                }
                const kc = self.k_cache[ai];
                const vc = self.v_cache[ai];
                const ktmp = try self.alloc.alloc(f32, HD);
                defer self.alloc.free(ktmp);
                for (0..KVH) |kh| {
                    rmsNorm(kr[kh * HD .. (kh + 1) * HD], lay.k_norm, ktmp, cfg.rms_norm_eps);
                    for (0..half_r) |i| {
                        const freq = std.math.pow(f64, @as(f64, cfg.rope_theta), -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rdim)));
                        const ang = @as(f64, @floatFromInt(pos)) * freq;
                        const cs: f32 = @floatCast(@cos(ang));
                        const sn: f32 = @floatCast(@sin(ang));
                        const x0 = ktmp[i];
                        const x1 = ktmp[i + half_r];
                        ktmp[i] = x0 * cs - x1 * sn;
                        ktmp[i + half_r] = x1 * cs + x0 * sn;
                    }
                    for (0..HD) |d| {
                        // Roundtrip through f16 to match GPU FP16 KV cache exactly
                        kc[pos * KV + kh * HD + d] = @floatCast(@as(f16, @floatCast(ktmp[d])));
                        vc[pos * KV + kh * HD + d] = @floatCast(@as(f16, @floatCast(vr[kh * HD + d])));
                    }
                }

                const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
                const scores = try self.alloc.alloc(f64, pos + 1);
                defer self.alloc.free(scores);
                for (0..QH) |h| {
                    const kh = h / (QH / KVH);
                    var mx: f64 = -std.math.inf(f64);
                    for (0..pos + 1) |t| {
                        var dot: f64 = 0.0;
                        for (0..HD) |d| dot += @as(f64, q_v[h * HD + d]) * @as(f64, kc[t * KV + kh * HD + d]);
                        scores[t] = dot * scale;
                        mx = @max(mx, scores[t]);
                    }
                    var den: f64 = 0.0;
                    for (0..pos + 1) |t| {
                        scores[t] = @exp(scores[t] - mx);
                        den += scores[t];
                    }
                    for (0..HD) |d| {
                        var acc: f64 = 0.0;
                        for (0..pos + 1) |t| acc += (scores[t] / den) * @as(f64, vc[t * KV + kh * HD + d]);
                        a_out[h * HD + d] = @as(f32, @floatCast(acc)) * sigmoid(g_v[h * HD + d]);
                    }
                }
                matvec(a_out, lay.o_proj, delta);
            }

            for (0..D) |i| x[i] += delta[i];
            rmsNorm(x, lay.post_norm, xn, cfg.rms_norm_eps);
            matvec(xn, lay.gate_proj, mg);
            matvec(xn, lay.up_proj, mu);
            for (0..F) |i| mg[i] = silu(mg[i]) * mu[i];
            matvec(mg, lay.down_proj, delta);
            for (0..D) |i| x[i] += delta[i];
        }

        rmsNorm(x, self.final_norm, xn, cfg.rms_norm_eps);
        matvec(xn, self.lm_head, logits_out);
        self.cur_pos += 1;
    }
};

// ============================================================================
// Unit Tests (`QWEN35-CPU-VS-GPU-PARITY` + `QWEN35-HEADER-VALIDATION`)
// ============================================================================

fn writeSyntheticShardSeeded(
    alloc: std.mem.Allocator,
    path: []const u8,
    cfg: Qwen35Config,
    mlx_format: bool,
    seed: u64,
    omit_lm_head: bool,
) !void {
    const Entry = struct { name: []u8, dtype: []const u8, shape: [3]usize, ndim: usize, bytes: []u8 };
    var entries: std.ArrayList(Entry) = .empty;
    defer {
        for (entries.items) |e| {
            alloc.free(e.name);
            alloc.free(e.bytes);
        }
        entries.deinit(alloc);
    }

    var rng = std.Random.DefaultPrng.init(seed);
    const rnd = rng.random();
    const pfx: []const u8 = if (mlx_format) "language_model.model." else "model.language_model.";
    const lm_pfx: []const u8 = if (mlx_format) "language_model." else "";

    const addVec = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(Entry), name: []const u8, n: usize, base: f32, amp: f32, r: std.Random) !void {
            const raw = try a.alloc(u8, n * 2);
            for (0..n) |i| {
                const v = base + (r.float(f32) * 2.0 - 1.0) * amp;
                std.mem.writeInt(u16, raw[i * 2 ..][0..2], st.f32ToBf16Rne(v), .little);
            }
            try list.append(a, .{ .name = try a.dupe(u8, name), .dtype = "BF16", .shape = .{ n, 0, 0 }, .ndim = 1, .bytes = raw });
        }
    }.f;

    const addMat = struct {
        fn f(a: std.mem.Allocator, list: *std.ArrayList(Entry), base_name: []const u8, rows: usize, cols: usize, amp: f32, as_mlx4: bool, r: std.Random) !void {
            if (!as_mlx4) {
                const wn = try std.fmt.allocPrint(a, "{s}.weight", .{base_name});
                const raw = try a.alloc(u8, rows * cols * 2);
                for (0..rows * cols) |i| {
                    const v = (r.float(f32) * 2.0 - 1.0) * amp;
                    std.mem.writeInt(u16, raw[i * 2 ..][0..2], st.f32ToBf16Rne(v), .little);
                }
                try list.append(a, .{ .name = wn, .dtype = "BF16", .shape = .{ rows, cols, 0 }, .ndim = 2, .bytes = raw });
                return;
            }
            // Exact MLX Affine 4-bit (group_size = 64): weight U32 [rows, cols/8], scales/biases BF16 [rows, cols/64]
            const gs: usize = 64;
            const ng = cols / gs;
            const nw = cols / 8;
            const w_raw = try a.alloc(u8, rows * nw * 4);
            const s_raw = try a.alloc(u8, rows * ng * 2);
            const b_raw = try a.alloc(u8, rows * ng * 2);
            for (0..rows) |row| {
                for (0..ng) |g| {
                    const sc = (0.01 + r.float(f32) * amp) / 15.0;
                    const bi = -amp * 0.5;
                    std.mem.writeInt(u16, s_raw[(row * ng + g) * 2 ..][0..2], st.f32ToBf16Rne(sc), .little);
                    std.mem.writeInt(u16, b_raw[(row * ng + g) * 2 ..][0..2], st.f32ToBf16Rne(bi), .little);
                }
                for (0..nw) |wi| {
                    var word: u32 = 0;
                    for (0..8) |j| word |= (@as(u32, r.intRangeAtMost(u8, 0, 15)) << @intCast(j * 4));
                    std.mem.writeInt(u32, w_raw[(row * nw + wi) * 4 ..][0..4], word, .little);
                }
            }
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{base_name}), .dtype = "U32", .shape = .{ rows, nw, 0 }, .ndim = 2, .bytes = w_raw });
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.scales", .{base_name}), .dtype = "BF16", .shape = .{ rows, ng, 0 }, .ndim = 2, .bytes = s_raw });
            try list.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.biases", .{base_name}), .dtype = "BF16", .shape = .{ rows, ng, 0 }, .ndim = 2, .bytes = b_raw });
        }
    }.f;

    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    const V: usize = cfg.vocab_size;
    const norm_base: f32 = if (mlx_format) 1.0 else 0.0; // MLX=1-centered, HF=0-centered!

    var nb: [256]u8 = undefined;
    try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}embed_tokens", .{pfx}), V, D, 0.25, mlx_format, rnd);
    try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}norm.weight", .{pfx}), D, norm_base, 0.1, rnd);
    if (!omit_lm_head) {
        try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}lm_head", .{lm_pfx}), V, D, 0.15, mlx_format, rnd);
    }

    for (0..cfg.num_layers) |l| {
        try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.input_layernorm.weight", .{ pfx, l }), D, norm_base, 0.1, rnd);
        try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.post_attention_layernorm.weight", .{ pfx, l }), D, norm_base, 0.1, rnd);
        if (cfg.isFullAttn(l)) {
            const Q: usize = @intCast(cfg.qDim());
            const QG: usize = @intCast(cfg.qGateDim());
            const KV: usize = @intCast(cfg.kvDim());
            const HD: usize = cfg.head_dim;
            try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_norm.weight", .{ pfx, l }), HD, norm_base, 0.1, rnd);
            try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_norm.weight", .{ pfx, l }), HD, norm_base, 0.1, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_proj", .{ pfx, l }), QG, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.k_proj", .{ pfx, l }), KV, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.v_proj", .{ pfx, l }), KV, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.o_proj", .{ pfx, l }), D, Q, 0.12, mlx_format, rnd);
        } else {
            const C: usize = @intCast(cfg.gdnConvDim());
            const VAL: usize = @intCast(cfg.gdnValDim());
            const VH: usize = cfg.gdn_num_v_heads;
            const VD: usize = cfg.gdn_head_v_dim;
            const cw_raw = try alloc.alloc(u8, C * 4 * 2);
            for (0..C * 4) |i| std.mem.writeInt(u16, cw_raw[i * 2 ..][0..2], st.f32ToBf16Rne((rnd.float(f32) * 2.0 - 1.0) * 0.2), .little);
            const cw_shape: [3]usize = if (mlx_format) .{ C, 4, 1 } else .{ C, 1, 4 };
            try entries.append(alloc, .{
                .name = try std.fmt.allocPrint(alloc, "{s}layers.{d}.linear_attn.conv1d.weight", .{ pfx, l }),
                .dtype = "BF16",
                .shape = cw_shape,
                .ndim = 3,
                .bytes = cw_raw,
            });
            try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.A_log", .{ pfx, l }), VH, 0.0, 1.0, rnd);
            try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.dt_bias", .{ pfx, l }), VH, -2.0, 1.0, rnd);
            // linear_attn.norm.weight is ALWAYS 1-centered in both HF and MLX!
            try addVec(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.norm.weight", .{ pfx, l }), VD, 1.0, 0.1, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_qkv", .{ pfx, l }), C, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_z", .{ pfx, l }), VAL, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_a", .{ pfx, l }), VH, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.in_proj_b", .{ pfx, l }), VH, D, 0.12, mlx_format, rnd);
            try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.linear_attn.out_proj", .{ pfx, l }), D, VAL, 0.12, mlx_format, rnd);
        }
        try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.gate_proj", .{ pfx, l }), F, D, 0.12, mlx_format, rnd);
        try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.up_proj", .{ pfx, l }), F, D, 0.12, mlx_format, rnd);
        try addMat(alloc, &entries, try std.fmt.bufPrint(&nb, "{s}layers.{d}.mlp.down_proj", .{ pfx, l }), D, F, 0.12, mlx_format, rnd);
    }

    var hdr_json: std.ArrayList(u8) = .empty;
    defer hdr_json.deinit(alloc);
    try hdr_json.append(alloc, '{');
    var data_off: usize = 0;
    for (entries.items, 0..) |e, i| {
        if (i > 0) try hdr_json.append(alloc, ',');
        const end = data_off + e.bytes.len;
        var s_str_buf: [64]u8 = undefined;
        const s_str = switch (e.ndim) {
            1 => try std.fmt.bufPrint(&s_str_buf, "[{d}]", .{e.shape[0]}),
            2 => try std.fmt.bufPrint(&s_str_buf, "[{d},{d}]", .{ e.shape[0], e.shape[1] }),
            else => try std.fmt.bufPrint(&s_str_buf, "[{d},{d},{d}]", .{ e.shape[0], e.shape[1], e.shape[2] }),
        };
        const item = try std.fmt.allocPrint(alloc, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":{s},\"data_offsets\":[{d},{d}]}}", .{
            e.name, e.dtype, s_str, data_off, end,
        });
        defer alloc.free(item);
        try hdr_json.appendSlice(alloc, item);
        data_off = end;
    }
    try hdr_json.append(alloc, '}');

    const pz = try alloc.dupeSentinel(u8, path, 0);
    defer alloc.free(pz);
    const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);
    var hlen_b: [8]u8 = undefined;
    std.mem.writeInt(u64, &hlen_b, hdr_json.items.len, .little);
    var w_off: u64 = 0;
    try pwriteExact(fd, &hlen_b, w_off);
    w_off += 8;
    try pwriteExact(fd, hdr_json.items, w_off);
    w_off += hdr_json.items.len;
    for (entries.items) |e| {
        try pwriteExact(fd, e.bytes, w_off);
        w_off += e.bytes.len;
    }
}

fn writeSyntheticShard(alloc: std.mem.Allocator, path: []const u8, cfg: Qwen35Config, mlx_format: bool) !void {
    return writeSyntheticShardSeeded(alloc, path, cfg, mlx_format, 0x517E_3527, false);
}

fn cosineSim(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * @as(f64, y);
        na += @as(f64, x) * @as(f64, x);
        nb += @as(f64, y) * @as(f64, y);
    }
    const den = @sqrt(na) * @sqrt(nb);
    return if (den > 0.0) dot / den else 0.0;
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0.0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

test "QWEN35-CPU-VS-GPU-PARITY: BF16/Q8/Q4_HAD/Q3_HAD/Q2_ATTN_Q3 + MLX-4bit + Ping-Pong NVMe + Batched Prefill + JNKV0001" {
    const alloc = std.testing.allocator;
    const cfg = Qwen35Config{
        .hidden_size = 128,
        .intermediate_size = 256,
        .num_layers = 8,
        .vocab_size = 64,
        .num_q_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .rotary_dim = 16,
        .gdn_num_k_heads = 2,
        .gdn_num_v_heads = 4,
        .gdn_head_k_dim = 64,
        .gdn_head_v_dim = 64,
        .gdn_conv_kernel = 4,
        .full_attn_mask = (1 << 3) | (1 << 7),
    };

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(alloc, "/tmp/janus_q35_test_{d}", .{pid});
    defer alloc.free(tmp_dir);
    const dir_z = try alloc.dupeSentinel(u8, tmp_dir, 0);
    defer alloc.free(dir_z);
    _ = std.c.mkdir(dir_z.ptr, 0o755);
    defer {
        const rm_files = [_][]const u8{
            "config.json", "hf.safetensors", "mlx.safetensors",
            "bf16.jns", "q8.jns", "q4_had.jns", "q3_had.jns", "q2_attn_q3.jns", "snap.qwkv",
        };
        for (rm_files) |f| {
            const fp = std.fmt.allocPrint(alloc, "{s}/{s}", .{ tmp_dir, f }) catch continue;
            defer alloc.free(fp);
            const fz = alloc.dupeSentinel(u8, fp, 0) catch continue;
            defer alloc.free(fz);
            _ = std.c.unlink(fz.ptr);
        }
        _ = std.c.rmdir(dir_z.ptr);
    }

    const cfg_path = try std.fmt.allocPrint(alloc, "{s}/config.json", .{tmp_dir});
    defer alloc.free(cfg_path);
    {
        const cfg_json =
            \\{"eos_token_id":[248046,248044],"text_config":{"hidden_size":128,"intermediate_size":256,"num_hidden_layers":8,"vocab_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":64,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"full_attention_interval":4,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
        ;
        const cz = try alloc.dupeSentinel(u8, cfg_path, 0);
        defer alloc.free(cz);
        const cfd = std.c.open(cz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(cfd >= 0);
        defer _ = std.c.close(cfd);
        try pwriteExact(cfd, cfg_json, 0);
    }

    const hf_shard = try std.fmt.allocPrint(alloc, "{s}/hf.safetensors", .{tmp_dir});
    defer alloc.free(hf_shard);
    const mlx_shard = try std.fmt.allocPrint(alloc, "{s}/mlx.safetensors", .{tmp_dir});
    defer alloc.free(mlx_shard);
    try writeSyntheticShard(alloc, hf_shard, cfg, false);
    try writeSyntheticShard(alloc, mlx_shard, cfg, true);

    const toks = [_]u32{ 3, 17, 42, 5, 61, 11, 29, 8 };

    // Part A + B: Verify ALL 5 presets (BF16 on HF zero-centered + Q8/Q4_HAD/Q3_HAD/Q2_ATTN_Q3 on MLX Affine 4-bit!)
    const cases = [_]struct { fname: []const u8, preset: []const u8, shard: []const u8 }{
        .{ .fname = "bf16.jns", .preset = "bf16", .shard = hf_shard },
        .{ .fname = "q8.jns", .preset = "q8", .shard = mlx_shard },
        .{ .fname = "q4_had.jns", .preset = "q4_had", .shard = mlx_shard },
        .{ .fname = "q3_had.jns", .preset = "q3_had", .shard = mlx_shard },
        .{ .fname = "q2_attn_q3.jns", .preset = "q2_attn_q3", .shard = mlx_shard },
    };

    for (cases) |tc| {
        const sp = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ tmp_dir, tc.fname });
        defer alloc.free(sp);
        _ = try initPackFile(alloc, cfg_path, sp, tc.preset);
        const ps = try packShardIntoPack(alloc, sp, tc.shard, false);
        try std.testing.expect(ps.complete);
        try std.testing.expectEqual(@as(usize, 3 + 6 * 14 + 2 * 11), ps.total_packed);

        var cpu = try CpuRefModel.loadFromPack(alloc, sp, 64);
        defer cpu.deinit();
        // Verify HF zero-centered norm weights were shifted +1.0 (mean ~1.0), and MLX 1-centered were NOT double-shifted!
        var norm_mean: f64 = 0.0;
        for (cpu.layers[0].in_norm) |v| norm_mean += v;
        norm_mean /= @as(f64, @floatFromInt(cfg.hidden_size));
        try std.testing.expect(norm_mean > 0.8 and norm_mean < 1.2);

        const cpu_lg = try alloc.alloc(f32, cfg.vocab_size);
        defer alloc.free(cpu_lg);
        for (toks) |t| try cpu.stepToken(t, cpu_lg);

        // 100%-resident GPU step-by-step
        var gpu = try Qwen35MetalEngine.open(alloc, sp, 512, 64);
        defer gpu.deinit();
        try std.testing.expectEqual(@as(usize, cfg.num_layers), gpu.num_resident);
        var gpu_lg: []const f32 = &.{};
        for (toks) |t| gpu_lg = try gpu.stepToken(t);
        const cos_res = cosineSim(cpu_lg, gpu_lg);
        const md_res = maxAbsDiff(cpu_lg, gpu_lg);
        try std.testing.expect(cos_res > 0.99999);
        try std.testing.expect(md_res < 2.0e-3);

        if (std.mem.eql(u8, tc.preset, "bf16") or std.mem.eql(u8, tc.preset, "q2_attn_q3")) {
            // Ping-Pong NVMe-streamed GPU (`max_resident = 2`, 6 layers streamed via 4-thread prefetcher!)
            var stream_gpu = try Qwen35MetalEngine.openWithResidentLimit(alloc, sp, 512, 64, 2);
            defer stream_gpu.deinit();
            try std.testing.expectEqual(@as(usize, 2), stream_gpu.num_resident);
            var stream_lg: []const f32 = &.{};
            for (toks) |t| stream_lg = try stream_gpu.stepToken(t);
            try std.testing.expect(maxAbsDiff(gpu_lg, stream_lg) < 1.0e-5);
            try std.testing.expect(stream_gpu.bytes_read > 0);

            // Part C: Batched Prefill (`B = 8`) vs Token-by-Token parity!
            stream_gpu.resetState();
            const batch_lg = try stream_gpu.prefillTokens(&toks, true);
            try std.testing.expect(maxAbsDiff(gpu_lg, batch_lg) < 5.0e-4);

            // Step one more decode token after batched prefill vs token-by-token
            const next_tok: u32 = 19;
            const dec_after_batch = try stream_gpu.stepToken(next_tok);
            const dec_after_tok = try gpu.stepToken(next_tok);
            try std.testing.expect(maxAbsDiff(dec_after_tok, dec_after_batch) < 5.0e-4);

            // Part D: `JNKV0001` Snapshot save/restore + corruption/mismatch rejection!
            if (std.mem.eql(u8, tc.preset, "q2_attn_q3")) {
                const snap_p = try std.fmt.allocPrint(alloc, "{s}/snap.qwkv", .{tmp_dir});
                defer alloc.free(snap_p);
                gpu.resetState();
                _ = try gpu.prefillTokens(toks[0..5], false);
                const saved = try gpu.savePrefixState(snap_p, toks[0..5]);
                try std.testing.expect(saved.hit and saved.tokens == 5);

                // Prefix mismatch MUST return hit=false and leave live state untouched
                const bad_pfx = [_]u32{ 3, 17, 42, 5, 60 };
                const miss1 = try stream_gpu.loadPrefixState(snap_p, &bad_pfx);
                try std.testing.expect(!miss1.hit);

                // Exact prefix restore + continue remaining tokens MUST match fresh run bit-closely!
                stream_gpu.resetState();
                const loaded = try stream_gpu.loadPrefixState(snap_p, toks[0..5]);
                try std.testing.expect(loaded.hit and loaded.tokens == 5);
                const cont_lg = try stream_gpu.prefillTokens(toks[5..], true);
                const cont_next = try stream_gpu.stepToken(next_tok);
                _ = cont_lg;
                try std.testing.expect(maxAbsDiff(dec_after_tok, cont_next) < 1.0e-4);

                // 1-bit payload corruption MUST be rejected cleanly!
                const sz = try alloc.dupeSentinel(u8, snap_p, 0);
                defer alloc.free(sz);
                const sfd = std.c.open(sz.ptr, .{ .ACCMODE = .RDWR }, @as(std.c.mode_t, 0));
                try std.testing.expect(sfd >= 0);
                defer _ = std.c.close(sfd);
                var one_b: [1]u8 = undefined;
                try preadExact(sfd, &one_b, SNAP_HEADER_SIZE + 16);
                one_b[0] ^= 0x01;
                try pwriteExact(sfd, &one_b, SNAP_HEADER_SIZE + 16);
                const miss_corrupt = try stream_gpu.loadPrefixState(snap_p, toks[0..5]);
                try std.testing.expect(!miss_corrupt.hit);
            }
        }
    }
}

test "QWEN35-HEADER-VALIDATION: rejects bad codecs, overflows, capacity caps, non-finite floats, and offset tampering" {
    const base_cfg = Qwen35Config{};
    const base_codecs = try CodecSpec.fromPreset("q2_attn_q3");
    const hdr = try Qwen35Header.buildLayout(base_cfg, base_codecs);
    try std.testing.expectEqual(@as(usize, 851), hdr.expectedTensorCount());
    try std.testing.expect(hdr.total_file_bytes > 9 * 1024 * 1024 * 1024 and hdr.total_file_bytes < 11 * 1024 * 1024 * 1024);

    var raw: [HEADER_SIZE]u8 = undefined;
    hdr.encode(&raw);
    const dec = try Qwen35Header.decode(&raw);
    try std.testing.expectEqual(hdr.total_file_bytes, dec.total_file_bytes);

    // Pin exact `.jns` wire ABI tags (`bf16=0, q8=1, q4_had=5, q3_had=7, q2_had=8`) and reject removed/unknown tags
    try std.testing.expectEqual(roster.MatrixCodec.bf16, try codecFromU8(0));
    try std.testing.expectEqual(roster.MatrixCodec.q8, try codecFromU8(1));
    try std.testing.expectEqual(roster.MatrixCodec.q4_had, try codecFromU8(5));
    try std.testing.expectEqual(roster.MatrixCodec.q3_had, try codecFromU8(7));
    try std.testing.expectEqual(roster.MatrixCodec.q2_had, try codecFromU8(8));
    try std.testing.expectError(error.UnsupportedCodec, codecFromU8(2));
    try std.testing.expectError(error.UnsupportedCodec, codecFromU8(3));
    try std.testing.expectError(error.UnsupportedCodec, codecFromU8(4));
    try std.testing.expectError(error.UnsupportedCodec, codecFromU8(6));
    try std.testing.expectError(error.UnsupportedCodec, codecFromU8(99));

    // Reject Metal kernel capacity violations
    var bad_cfg = base_cfg;
    bad_cfg.head_dim = 512;
    try std.testing.expectError(error.InvalidConfig, bad_cfg.validate());

    bad_cfg = base_cfg;
    bad_cfg.gdn_conv_kernel = 5;
    try std.testing.expectError(error.InvalidConfig, bad_cfg.validate());

    bad_cfg = base_cfg;
    bad_cfg.rotary_dim = 300;
    try std.testing.expectError(error.InvalidConfig, bad_cfg.validate());

    bad_cfg = base_cfg;
    bad_cfg.rms_norm_eps = std.math.nan(f32);
    try std.testing.expectError(error.InvalidConfig, bad_cfg.validate());

    bad_cfg = base_cfg;
    bad_cfg.rope_theta = 0.5;
    try std.testing.expectError(error.InvalidConfig, bad_cfg.validate());

    // Reject u64 arithmetic overflow in matrix sizing
    try std.testing.expectError(error.HeaderSizeOverflow, matrixDataBytesU64(std.math.maxInt(u64) / 2, 64, .bf16));

    // Reject tampered offset in encoded header
    var tampered = raw;
    std.mem.writeInt(u64, tampered[96..104], 0xDEAD_BEEF, .little);
    try std.testing.expectError(error.InvalidPackLayout, Qwen35Header.decode(&tampered));

    // Reject negative / out-of-range partial_rotary_factor cleanly (no @intFromFloat panic)
    const alloc = std.testing.allocator;
    const bad_cfg_p = try std.fmt.allocPrint(alloc, "/tmp/janus_q35_badcfg_{d}.json", .{std.c.getpid()});
    defer alloc.free(bad_cfg_p);
    const bad_z = try alloc.dupeSentinel(u8, bad_cfg_p, 0);
    defer alloc.free(bad_z);
    defer _ = std.c.unlink(bad_z.ptr);
    {
        const bfd = std.c.open(bad_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        try std.testing.expect(bfd >= 0);
        defer _ = std.c.close(bfd);
        try pwriteExact(bfd, "{\"text_config\":{\"head_dim\":256,\"rope_parameters\":{\"rope_theta\":10000000,\"partial_rotary_factor\":-0.5}}}", 0);
    }
    try std.testing.expectError(error.InvalidConfig, Qwen35Config.loadFromConfigFile(alloc, bad_cfg_p));

    // Verify shardNeedsNormOffset edge cases:
    //   1. HF Qwen3_5ForCausalLM final shard containing ONLY model.norm.weight + lm_head.weight -> TRUE
    //   2. mlx-lm text-only shard with model.layers.* + MLX U32/scales/biases -> FALSE
    const makeMiniSf = struct {
        fn f(a: std.mem.Allocator, hdr_json: []const u8, data_len: usize) !st.SafetensorsFile {
            var blob = try a.alloc(u8, 8 + hdr_json.len + data_len);
            defer a.free(blob);
            @memset(blob, 0);
            std.mem.writeInt(u64, blob[0..8], hdr_json.len, .little);
            @memcpy(blob[8 .. 8 + hdr_json.len], hdr_json);
            return try st.SafetensorsFile.parseBuffer(a, blob);
        }
    }.f;
    {
        var sf_hf_last = try makeMiniSf(alloc, "{\"model.norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},\"lm_head.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[8,24]}}", 24);
        defer sf_hf_last.deinit();
        try std.testing.expect(shardNeedsNormOffset(&sf_hf_last));

        var sf_mlx_text = try makeMiniSf(alloc, "{\"model.layers.0.input_layernorm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},\"model.layers.0.mlp.gate_proj.weight\":{\"dtype\":\"U32\",\"shape\":[2,1],\"data_offsets\":[8,16]},\"model.layers.0.mlp.gate_proj.scales\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[16,20]},\"model.layers.0.mlp.gate_proj.biases\":{\"dtype\":\"BF16\",\"shape\":[2,1],\"data_offsets\":[20,24]}}", 24);
        defer sf_mlx_text.deinit();
        try std.testing.expect(!shardNeedsNormOffset(&sf_mlx_text));
    }
}

test "QWEN35-SPEC-VERIFY-EXACT-PARITY: tied embeddings + Zero-NVMe GDN State Replay bit-exact greedy + rollback + stochastic" {
    const alloc = std.testing.allocator;
    const t_cfg = Qwen35Config{
        .hidden_size = 128,
        .intermediate_size = 256,
        .num_layers = 8,
        .vocab_size = 64,
        .num_q_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .rotary_dim = 16,
        .gdn_num_k_heads = 2,
        .gdn_num_v_heads = 4,
        .gdn_head_k_dim = 64,
        .gdn_head_v_dim = 64,
        .gdn_conv_kernel = 4,
        .full_attn_mask = (1 << 3) | (1 << 7),
    };
    const d_cfg = Qwen35Config{
        .hidden_size = 64,
        .intermediate_size = 128,
        .num_layers = 4,
        .vocab_size = 64,
        .num_q_heads = 2,
        .num_kv_heads = 2,
        .head_dim = 64,
        .rotary_dim = 16,
        .gdn_num_k_heads = 2,
        .gdn_num_v_heads = 2,
        .gdn_head_k_dim = 64,
        .gdn_head_v_dim = 64,
        .gdn_conv_kernel = 4,
        .full_attn_mask = (1 << 3),
        .tie_word_embeddings = true,
    };

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(alloc, "/tmp/janus_q35_spec_{d}", .{pid});
    defer alloc.free(tmp_dir);
    const dir_z = try alloc.dupeSentinel(u8, tmp_dir, 0);
    defer alloc.free(dir_z);
    _ = std.c.mkdir(dir_z.ptr, 0o755);
    defer {
        const rm_files = [_][]const u8{
            "t_cfg.json", "d_cfg.json", "t.safetensors", "d.safetensors", "t.jns", "d.jns", "t_same_d.jns",
        };
        for (rm_files) |f| {
            const fp = std.fmt.allocPrint(alloc, "{s}/{s}", .{ tmp_dir, f }) catch continue;
            defer alloc.free(fp);
            const fz = alloc.dupeSentinel(u8, fp, 0) catch continue;
            defer alloc.free(fz);
            _ = std.c.unlink(fz.ptr);
        }
        _ = std.c.rmdir(dir_z.ptr);
    }

    const writeText = struct {
        fn f(a: std.mem.Allocator, p: []const u8, txt: []const u8) !void {
            const pz = try a.dupeSentinel(u8, p, 0);
            defer a.free(pz);
            const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            try std.testing.expect(fd >= 0);
            defer _ = std.c.close(fd);
            try pwriteExact(fd, txt, 0);
        }
    }.f;

    const t_cfg_p = try std.fmt.allocPrint(alloc, "{s}/t_cfg.json", .{tmp_dir});
    defer alloc.free(t_cfg_p);
    const d_cfg_p = try std.fmt.allocPrint(alloc, "{s}/d_cfg.json", .{tmp_dir});
    defer alloc.free(d_cfg_p);
    try writeText(alloc, t_cfg_p,
        \\{"eos_token_id":[248046,248044],"text_config":{"hidden_size":128,"intermediate_size":256,"num_hidden_layers":8,"vocab_size":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":64,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"full_attention_interval":4,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
    );
    try writeText(alloc, d_cfg_p,
        \\{"eos_token_id":[248046,248044],"tie_word_embeddings":true,"text_config":{"hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"vocab_size":64,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":64,"linear_value_head_dim":64,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"full_attention_interval":4,"tie_word_embeddings":true,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
    );

    const t_sf = try std.fmt.allocPrint(alloc, "{s}/t.safetensors", .{tmp_dir});
    defer alloc.free(t_sf);
    const d_sf = try std.fmt.allocPrint(alloc, "{s}/d.safetensors", .{tmp_dir});
    defer alloc.free(d_sf);
    try writeSyntheticShardSeeded(alloc, t_sf, t_cfg, true, 0x517E_3527, false);
    // Drafter intentionally omits `lm_head.weight` to verify `tie_word_embeddings = true` packing!
    try writeSyntheticShardSeeded(alloc, d_sf, d_cfg, false, 0xCAFE_080B, true);

    const t_pack = try std.fmt.allocPrint(alloc, "{s}/t.jns", .{tmp_dir});
    defer alloc.free(t_pack);
    const d_pack = try std.fmt.allocPrint(alloc, "{s}/d.jns", .{tmp_dir});
    defer alloc.free(d_pack);
    const t_same_d = try std.fmt.allocPrint(alloc, "{s}/t_same_d.jns", .{tmp_dir});
    defer alloc.free(t_same_d);

    _ = try initPackFile(alloc, t_cfg_p, t_pack, "q2_attn_q3");
    const tp = try packShardIntoPack(alloc, t_pack, t_sf, false);
    try std.testing.expect(tp.complete);

    _ = try initPackFile(alloc, t_cfg_p, t_same_d, "q4_had");
    const tsp = try packShardIntoPack(alloc, t_same_d, t_sf, false);
    try std.testing.expect(tsp.complete);

    _ = try initPackFile(alloc, d_cfg_p, d_pack, "q4_had");
    const dp = try packShardIntoPack(alloc, d_pack, d_sf, false);
    try std.testing.expect(dp.complete);
    try std.testing.expectEqual(@as(usize, 3 + 3 * 14 + 1 * 11), dp.total_packed);

    // Verify tied-embedding drafter matches CPU reference!
    {
        var d_cpu = try CpuRefModel.loadFromPack(alloc, d_pack, 64);
        defer d_cpu.deinit();
        var d_gpu = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
        defer d_gpu.deinit();
        try std.testing.expect(d_gpu.hdr.cfg.tie_word_embeddings);
        const cpu_lg = try alloc.alloc(f32, d_cfg.vocab_size);
        defer alloc.free(cpu_lg);
        try d_cpu.stepToken(7, cpu_lg);
        const gpu_lg = try d_gpu.stepToken(7);
        try std.testing.expect(cosineSim(cpu_lg, gpu_lg) > 0.99999);
        try std.testing.expect(maxAbsDiff(cpu_lg, gpu_lg) < 2.0e-3);
    }

    const prompt = [_]u32{ 5, 19, 3, 44, 12 };
    const GEN_N: usize = 18;

    // 1. Reference dense token-by-token target greedy generation + follow-up logit oracle
    var ref_eng = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
    defer ref_eng.deinit();
    var ref_lg = try ref_eng.prefillTokens(&prompt, true);
    var ref_toks: [GEN_N]u32 = undefined;
    for (0..GEN_N) |i| {
        const tk = roster.argmaxSlice(ref_lg);
        ref_toks[i] = tk;
        if (i + 1 < GEN_N) ref_lg = try ref_eng.stepToken(tk);
    }
    const ref_final_lg = try alloc.dupe(f32, try ref_eng.stepToken(ref_toks[GEN_N - 1]));
    defer alloc.free(ref_final_lg);

    // Reference drafter state after seeing prompt + ref_toks (to prove drafter rollback parity too!)
    var ref_draft = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
    defer ref_draft.deinit();
    _ = try ref_draft.prefillTokens(&prompt, false);
    for (ref_toks[0 .. GEN_N - 1]) |tk| _ = try ref_draft.stepToken(tk);
    const ref_draft_final_lg = try alloc.dupe(f32, try ref_draft.stepToken(ref_toks[GEN_N - 1]));
    defer alloc.free(ref_draft_final_lg);

    const CollectCtx = struct {
        out: []u32,
        n: usize = 0,
        fn cb(raw: ?*anyopaque, tok: u32) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            if (self.n < self.out.len) {
                self.out[self.n] = tok;
                self.n += 1;
            }
            return true;
        }
    };

    // 2. Speculative Case A: Mismatched drafter (`d_pack`, forces heavy rejections & Zero-NVMe rollbacks!)
    //    on Ping-Pong NVMe-streamed target (`max_resident = 2`)!
    {
        var target = try Qwen35MetalEngine.openWithResidentLimit(alloc, t_pack, 256, 64, 2);
        defer target.deinit();
        var draft = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
        defer draft.deinit();
        var sess = try SpeculativeSession.init(&target, &draft, 16);
        const init_lg = try sess.prefill(&prompt, true);

        var got: [GEN_N]u32 = undefined;
        var col = CollectCtx{ .out = &got };
        const gr = try sess.generateFromLogits(alloc, init_lg, GEN_N, .{ .draft_k = 5, .temp = 0.0 }, &col, CollectCtx.cb);
        try std.testing.expectEqual(GEN_N, gr.emitted);
        try std.testing.expectEqual(GEN_N, col.n);
        try std.testing.expectEqualSlices(u32, &ref_toks, &got);
        try std.testing.expectEqual(target.cur_pos, draft.cur_pos);
        try std.testing.expectEqual(prompt.len + GEN_N - 1, target.cur_pos);
        try std.testing.expectEqual(ref_toks[GEN_N - 1], gr.last_pending_tok.?);

        // Verify post-rollback recurrent GDN + KV state matches token-by-token reference on BOTH target & drafter!
        const t_after = try target.stepToken(gr.last_pending_tok.?);
        const d_after = try draft.stepToken(gr.last_pending_tok.?);
        const t_md = maxAbsDiff(ref_final_lg, t_after);
        const d_md = maxAbsDiff(ref_draft_final_lg, d_after);
        if (t_md >= 5.0e-4 or d_md >= 5.0e-4) {
            errPrint("[spec-test CaseA] t_md={e:.3} d_md={e:.3} acc={d}/{d}\n", .{ t_md, d_md, gr.stats.total_accepted, gr.stats.total_drafted });
        }
        try std.testing.expect(t_md < 5.0e-4);
        try std.testing.expect(d_md < 5.0e-4);
    }

    // 3. Speculative Case B: Exact self-drafter (`t_pack`, exercises `n_acc == K` 100% full-accept + `draft_carry` + bonus token!)
    //    PLUS Confidence-Adaptive K (`min_draft_prob = 0.01`)!
    {
        var target = try Qwen35MetalEngine.openWithResidentLimit(alloc, t_pack, 256, 64, 2);
        defer target.deinit();
        var draft = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
        defer draft.deinit();
        var sess = try SpeculativeSession.init(&target, &draft, 16);
        const init_lg = try sess.prefill(&prompt, true);

        var got: [GEN_N]u32 = undefined;
        var col = CollectCtx{ .out = &got };
        const gr = try sess.generateFromLogits(alloc, init_lg, GEN_N, .{ .draft_k = 4, .min_draft_prob = 0.01, .temp = 0.0 }, &col, CollectCtx.cb);
        try std.testing.expectEqual(GEN_N, gr.emitted);
        try std.testing.expectEqualSlices(u32, &ref_toks, &got);
        if (gr.stats.total_accepted == 0) {
            errPrint("[spec-test CaseB] acc={d}/{d} sweeps={d}\n", .{ gr.stats.total_accepted, gr.stats.total_drafted, gr.stats.sweeps });
        }
        try std.testing.expect(gr.stats.total_accepted > 0);
        try std.testing.expectEqual(target.cur_pos, draft.cur_pos);
        const t_after = try target.stepToken(gr.last_pending_tok.?);
        const t_md = maxAbsDiff(ref_final_lg, t_after);
        if (t_md >= 5.0e-4) errPrint("[spec-test CaseB] t_md={e:.3}\n", .{t_md});
        try std.testing.expect(t_md < 5.0e-4);

        // 4. Stochastic Leviathan/Chen rejection sampling (`temp = 0.7`, `rep_penalty = 1.05`) smoke + sync check
        sess.resetState();
        const st_lg = try sess.prefill(&prompt, true);
        var st_got: [12]u32 = undefined;
        var st_col = CollectCtx{ .out = &st_got };
        const st_res = try sess.generateFromLogits(alloc, st_lg, 12, .{ .draft_k = 4, .temp = 0.7, .rep_penalty = 1.05, .seed = 123 }, &st_col, CollectCtx.cb);
        try std.testing.expectEqual(@as(usize, 12), st_res.emitted);
        try std.testing.expectEqual(target.cur_pos, draft.cur_pos);
    }

    // 5. General Arbitrary-Topology Multi-Level Priority Tree Exact Parity:
    //    Verifies a 15-node multi-level irregular tree (depth 4, 4 internal fork points, `max_stack >= 2`)
    //    against independent single-path `stepToken` runs across ALL 8 leaves + arbitrary-path Zero-NVMe rollback
    //    + full end-to-end Best-First Priority Tree generation (`18/18` bit-exact greedy parity)!
    {
        var tree_eng = try Qwen35MetalEngine.openWithResidentLimit(alloc, t_pack, 256, 64, 2);
        defer tree_eng.deinit();
        try tree_eng.enableSpecVerify(24, true);
        _ = try tree_eng.prefillTokens(&prompt, false);

        // 15-node multi-level tree with nested forks at nodes 0, 1, 2, 3, and 5!
        const raw_toks = [_]u32{ 10, 11, 12, 13, 21, 22, 23, 24, 25, 31, 32, 33, 34, 41, 42 };
        const raw_parents = [_]u8{ 0xFF, 0, 0, 0, 1, 1, 2, 2, 3, 5, 5, 6, 8, 9, 11 };
        var dfs_toks: [15]u32 = undefined;
        const ts = try TreeSpec.buildFromParents(&raw_toks, &raw_parents, null, &dfs_toks);
        try std.testing.expect(ts.max_stack >= 2 and ts.max_stack <= GDN_TREE_STACK_SLOTS);

        const V: usize = t_cfg.vocab_size;
        const tree_lgs = try alloc.dupe(f32, try tree_eng.stepBatchVerifyTree(&dfs_toks, &ts));
        defer alloc.free(tree_lgs);

        // Verify EVERY node in the multi-level tree matches independent single-token reference `< 5e-4`!
        var deepest_leaf: usize = 0;
        var deepest_d: u8 = 0;
        for (0..dfs_toks.len) |ni| {
            var is_leaf = true;
            for ((ni + 1)..dfs_toks.len) |ci| {
                if (ts.parent[ci] == ni) {
                    is_leaf = false;
                    break;
                }
            }
            if (!is_leaf) continue;
            if (ts.depth[ni] >= deepest_d) {
                deepest_d = ts.depth[ni];
                deepest_leaf = ni;
            }
            var rev_path: [15]u8 = undefined;
            var plen: usize = 0;
            var cu: usize = ni;
            while (true) {
                rev_path[plen] = @intCast(cu);
                plen += 1;
                if (ts.parent[cu] == 0xFF) break;
                cu = ts.parent[cu];
            }
            var single = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
            defer single.deinit();
            _ = try single.prefillTokens(&prompt, false);
            var k: usize = plen;
            while (k > 0) {
                k -= 1;
                const node_i = rev_path[k];
                const slg = try single.stepToken(dfs_toks[node_i]);
                const tlg = tree_lgs[node_i * V .. (node_i + 1) * V];
                try std.testing.expect(maxAbsDiff(slg, tlg) < 5.0e-4);
            }
        }

        // Verify Zero-NVMe arbitrary-path rollback + KV compaction onto deepest leaf's ancestor prefix!
        var rev_p: [15]u8 = undefined;
        var full_len: usize = 0;
        var cu: usize = deepest_leaf;
        while (true) {
            rev_p[full_len] = @intCast(cu);
            full_len += 1;
            if (ts.parent[cu] == 0xFF) break;
            cu = ts.parent[cu];
        }
        var fwd_p: [15]u8 = undefined;
        for (0..full_len) |i| fwd_p[i] = rev_p[full_len - 1 - i];
        try std.testing.expect(full_len >= 4);
        try tree_eng.rollbackSpecVerifyPath(prompt.len, fwd_p[0 .. full_len - 1]);
        try std.testing.expectEqual(prompt.len + full_len - 1, tree_eng.cur_pos);
        const after_rb = try tree_eng.stepToken(dfs_toks[deepest_leaf]);
        try std.testing.expect(maxAbsDiff(tree_lgs[deepest_leaf * V .. (deepest_leaf + 1) * V], after_rb) < 5.0e-4);

            // Verify Zero-Recompute `stepTreeDraftNode` + `stepTreeDraftWave` + `rollbackGdnPathOnly` on GPU-resident drafter
            // matches fresh single-path `stepToken` across branching jumps (`< 5e-4` on GDN + Full Attn)!
            {
                var d_tree = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
                defer d_tree.deinit();
                try d_tree.enableSpecVerify(16, false);
                _ = try d_tree.prefillTokens(&prompt, false);
                try d_tree.captureBaseSnapshot();
                const base_p = d_tree.cur_pos;
                // Branch A: tok 11 (slot 0, d=0) -> tok 21 (slot 1, d=1)
                const lg_a0 = try alloc.dupe(f32, try d_tree.stepTreeDraftNode(11, base_p, 0, 0, .{ 1 << 0, 0, 0, 0 }));
                defer alloc.free(lg_a0);
                const lg_a1 = try alloc.dupe(f32, try d_tree.stepTreeDraftNode(21, base_p, 1, 1, .{ (1 << 0) | (1 << 1), 0, 0, 0 }));
                defer alloc.free(lg_a1);
                // Jump back to root -> Branch B: tok 12 (slot 2, d=0)
                try d_tree.rollbackGdnPathOnly(&.{});
                const lg_b0 = try alloc.dupe(f32, try d_tree.stepTreeDraftNode(12, base_p, 2, 0, .{ 1 << 2, 0, 0, 0 }));
                defer alloc.free(lg_b0);
                // Jump back into Branch A slot 0 -> child tok 31 (slot 3, d=1)!
                try d_tree.rollbackGdnPathOnly(&[_]u8{0});
                const lg_a2 = try alloc.dupe(f32, try d_tree.stepTreeDraftNode(31, base_p, 3, 1, .{ (1 << 0) | (1 << 3), 0, 0, 0 }));
                defer alloc.free(lg_a2);

                // Batched Wave Expansion (`W = 4` frontier nodes across 3 distinct branches in ONE CB!):
                //   slot 4: child of slot 1 (11->21->41)
                //   slot 5: child of slot 2 (12->42)
                //   slot 6: child of slot 3 (11->31->43)
                //   slot 7: new root child (13)
                const exp_p = [_]u8{ 0xFF, 0, 0xFF, 0, 1, 2, 3, 0xFF };
                const w_slots = [_]u8{ 4, 5, 6, 7 };
                const plan = try WaveGdnPlan.build(&exp_p, 8, &w_slots);
                const w_toks = [_]u32{ 41, 42, 43, 13 };
                const w_deps = [_]u8{ 2, 1, 2, 0 };
                const w_ancs = [_][4]u32{
                    .{ (1 << 0) | (1 << 1) | (1 << 4), 0, 0, 0 },
                    .{ (1 << 2) | (1 << 5), 0, 0, 0 },
                    .{ (1 << 0) | (1 << 3) | (1 << 6), 0, 0, 0 },
                    .{ (1 << 7), 0, 0, 0 },
                };
                const w_sums = try d_tree.stepTreeDraftWave(&w_toks, base_p, 4, &w_deps, &w_ancs, &plan, 1.0);

                // Compare all single-node branches AND all 4 wave nodes against clean independent `stepToken` runs!
                const checks = [_]struct { toks: []const u32, got: ?[]const f32, sum: ?NodeLogitSummary }{
                    .{ .toks = &[_]u32{ 11, 21 }, .got = lg_a1, .sum = null },
                    .{ .toks = &[_]u32{12}, .got = lg_b0, .sum = null },
                    .{ .toks = &[_]u32{ 11, 31 }, .got = lg_a2, .sum = null },
                    .{ .toks = &[_]u32{ 11, 21, 41 }, .got = null, .sum = w_sums[0] },
                    .{ .toks = &[_]u32{ 12, 42 }, .got = null, .sum = w_sums[1] },
                    .{ .toks = &[_]u32{ 11, 31, 43 }, .got = null, .sum = w_sums[2] },
                    .{ .toks = &[_]u32{13}, .got = null, .sum = w_sums[3] },
                };
                for (checks) |chk| {
                    var clean = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
                    defer clean.deinit();
                    _ = try clean.prefillTokens(&prompt, false);
                    var clg: []const f32 = &.{};
                    for (chk.toks) |tk| clg = try clean.stepToken(tk);
                    if (chk.got) |g| {
                        try std.testing.expect(maxAbsDiff(clg, g) < 5.0e-4);
                    }
                    if (chk.sum) |sm| {
                        const exp_top = roster.argmaxSlice(clg);
                        try std.testing.expectEqual(exp_top, sm.top_ids[0]);
                        try std.testing.expect(@abs(clg[exp_top] - sm.top_logits[0]) < 5.0e-4);
                        try std.testing.expect(@abs(clg[exp_top] - sm.max_logit) < 5.0e-4);
                    }
                }
            }

            // Verify `stream_lm_head = true` + `B = 40` (`k_q35_gemm_mma64_*` BM=64 MMA!) matches token-by-token reference!
            {
                var seq40: [40]u32 = undefined;
                for (0..40) |i| seq40[i] = @intCast((i * 13 + 7) % t_cfg.vocab_size);
                var ref_40 = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
                defer ref_40.deinit();
                var ref_lg40: []const f32 = &.{};
                for (seq40) |tk| ref_lg40 = try ref_40.stepToken(tk);

                var mma64_eng = try Qwen35MetalEngine.openWithOpts(alloc, t_pack, 256, 64, .{
                    .max_resident = 2,
                    .max_batch = 64,
                    .stream_lm_head = true,
                });
                defer mma64_eng.deinit();
                const got_lg40 = try mma64_eng.prefillTokens(&seq40, true);
                try std.testing.expect(maxAbsDiff(ref_lg40, got_lg40) < 5.0e-4);
            }

            // Full end-to-end Best-First Priority Tree speculative generation on Ping-Pong NVMe target (+ streamed lm_head!)
            var target = try Qwen35MetalEngine.openWithOpts(alloc, t_pack, 256, 64, .{
                .max_resident = 2,
                .max_batch = 32,
                .stream_lm_head = true,
            });
            defer target.deinit();
            var draft = try Qwen35MetalEngine.open(alloc, d_pack, 256, 64);
            defer draft.deinit();
            var sess = try SpeculativeSession.init(&target, &draft, 24);
            const init_lg = try sess.prefill(&prompt, true);

            var got: [GEN_N]u32 = undefined;
            var col = CollectCtx{ .out = &got };
            const gr = try sess.generateFromLogits(alloc, init_lg, GEN_N, .{
                .draft_k = 8,
                .tree_branches = 6,
                .fork_prob = 0.99,
                .tree_budget = 16,
                .temp = 0.0,
            }, &col, CollectCtx.cb);
            try std.testing.expectEqual(GEN_N, gr.emitted);
            try std.testing.expectEqualSlices(u32, &ref_toks, &got);
            try std.testing.expectEqual(target.cur_pos, draft.cur_pos);
            try std.testing.expectEqual(prompt.len + GEN_N - 1, target.cur_pos);
            const t_after = try target.stepToken(gr.last_pending_tok.?);
            const d_after = try draft.stepToken(gr.last_pending_tok.?);
            try std.testing.expect(maxAbsDiff(ref_final_lg, t_after) < 5.0e-4);
            try std.testing.expect(maxAbsDiff(ref_draft_final_lg, d_after) < 5.0e-4);

            // Exact Maximal-Coupling Stochastic Tree (`temp = 0.7`, `tree_branches = 6`) parity + state sync check!
            sess.resetState();
            const st_init_lg = try sess.prefill(&prompt, true);
            var st_tree_got: [12]u32 = undefined;
            var st_tree_col = CollectCtx{ .out = &st_tree_got };
            const st_tree_res = try sess.generateFromLogits(alloc, st_init_lg, 12, .{
                .draft_k = 8,
                .tree_branches = 6,
                .fork_prob = 0.99,
                .tree_budget = 16,
                .temp = 0.7,
                .seed = 777,
            }, &st_tree_col, CollectCtx.cb);
            try std.testing.expectEqual(@as(usize, 12), st_tree_res.emitted);
            try std.testing.expectEqual(target.cur_pos, draft.cur_pos);
            // Verify post-rollback state matches independent single-token replay of emitted stochastic tokens!
            var st_ref = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
            defer st_ref.deinit();
            _ = try st_ref.prefillTokens(&prompt, false);
            for (st_tree_got[0..11]) |tk| _ = try st_ref.stepToken(tk);
            const st_ref_lg = try st_ref.stepToken(st_tree_res.last_pending_tok.?);
            const st_got_lg = try target.stepToken(st_tree_res.last_pending_tok.?);
            try std.testing.expect(maxAbsDiff(st_ref_lg, st_got_lg) < 5.0e-4);

            // Regression test: `draft.max_batch` (4) < `draft_k` (8) landing cleanly on `rem_gen == 1` (`n_dp > draft.max_batch`)
            // + Opt-in Bounded-KL Mentored Greedy (`spec_tol = 0.50`) post-rollback state sync!
            {
                var small_draft = try Qwen35MetalEngine.openWithOpts(alloc, d_pack, 256, 64, .{ .max_batch = 4 });
                defer small_draft.deinit();
                var small_target = try Qwen35MetalEngine.openWithOpts(alloc, t_pack, 256, 64, .{ .max_resident = 2, .max_batch = 32 });
                defer small_target.deinit();
                var small_sess = try SpeculativeSession.init(&small_target, &small_draft, 24);
                const lg_init = try small_sess.prefill(&prompt, true);
                // `GEN_N = 10` with `draft_k = 8` on identical target/draft weights can accept 8+1=9 -> lands on `rem_gen == 1` with `n_dp = 9 > 4`!
                var chunk_got: [10]u32 = undefined;
                var chunk_col = CollectCtx{ .out = &chunk_got };
                const chunk_res = try small_sess.generateFromLogits(alloc, lg_init, 10, .{
                    .draft_k = 8,
                    .tree_branches = 4,
                    .fork_prob = 0.90,
                    .tree_budget = 16,
                    .spec_tol = 0.50,
                    .temp = 0.0,
                }, &chunk_col, CollectCtx.cb);
                try std.testing.expectEqual(@as(usize, 10), chunk_res.emitted);
                try std.testing.expectEqual(small_target.cur_pos, small_draft.cur_pos);
                var kl_ref = try Qwen35MetalEngine.open(alloc, t_pack, 256, 64);
                defer kl_ref.deinit();
                _ = try kl_ref.prefillTokens(&prompt, false);
                for (chunk_got[0..9]) |tk| _ = try kl_ref.stepToken(tk);
                const kl_ref_lg = try kl_ref.stepToken(chunk_res.last_pending_tok.?);
                const kl_got_lg = try small_target.stepToken(chunk_res.last_pending_tok.?);
                try std.testing.expect(maxAbsDiff(kl_ref_lg, kl_got_lg) < 5.0e-4);

                // Red-Team Regression #1: `enableSpecVerify(24, false)` (`logits_cap = MAX_DRAFT_WAVE`) MUST reject `B > MAX_DRAFT_WAVE`!
                var capped_eng = try Qwen35MetalEngine.openWithOpts(alloc, d_pack, 256, 64, .{ .max_batch = 24 });
                defer capped_eng.deinit();
                try capped_eng.enableSpecVerify(24, false);
                _ = try capped_eng.prefillTokens(&prompt, false);
                var over_toks: [MAX_DRAFT_WAVE + 1]u32 = undefined;
                var over_parents: [MAX_DRAFT_WAVE + 1]u8 = undefined;
                for (0..MAX_DRAFT_WAVE + 1) |oi| {
                    over_toks[oi] = @intCast(oi + 1);
                    over_parents[oi] = if (oi == 0) 0xFF else @intCast(oi - 1);
                }
                var over_dfs: [MAX_DRAFT_WAVE + 1]u32 = undefined;
                const over_ts = try TreeSpec.buildFromParents(&over_toks, &over_parents, null, &over_dfs);
                try std.testing.expectError(error.InvalidBatchSize, capped_eng.stepBatchVerifySummary(&over_toks, null, 1.0));
                try std.testing.expectError(error.InvalidBatchSize, capped_eng.stepBatchVerifyTreeSummary(&over_dfs, &over_ts, null, 1.0));
                try std.testing.expectError(error.InvalidBatchSize, capped_eng.stepBatchVerify(&over_toks));
                try std.testing.expectError(error.InvalidBatchSize, capped_eng.stepBatchVerifyTree(&over_dfs, &over_ts));

                // Red-Team Regression #3: Linear `generateFromLogits` (`tree_branches = 1`) works with `draft.max_batch == 1`!
                var b1_draft = try Qwen35MetalEngine.openWithOpts(alloc, d_pack, 256, 64, .{ .max_batch = 1 });
                defer b1_draft.deinit();
                var b1_target = try Qwen35MetalEngine.openWithOpts(alloc, t_pack, 256, 64, .{ .max_resident = 2, .max_batch = 16 });
                defer b1_target.deinit();
                var b1_sess = try SpeculativeSession.init(&b1_target, &b1_draft, 8);
                const b1_lg = try b1_sess.prefill(&prompt, true);
                var b1_got: [8]u32 = undefined;
                var b1_col = CollectCtx{ .out = &b1_got };
                const b1_res = try b1_sess.generateFromLogits(alloc, b1_lg, 8, .{
                    .draft_k = 3,
                    .tree_branches = 1,
                    .temp = 0.0,
                }, &b1_col, CollectCtx.cb);
                try std.testing.expectEqual(@as(usize, 8), b1_res.emitted);
                try std.testing.expectEqualSlices(u32, ref_toks[0..8], &b1_got);
            }
        }
}

test "MTP Apple Silicon Metal CPU-vs-GPU parity & bit-exact greedy speculation" {
    try @import("mtp.zig").runMtpMetalParityTest(std.testing.allocator);
}
