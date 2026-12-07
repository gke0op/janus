// ============================================================================
// JANUS // src/mtp.zig
//
// Native 1-Layer Full-Attention Multi-Token Prediction (MTP) self-drafter for
// Qwen3.8 / Qwen3.5 hybrid models (`mtp.*` weights, 424.7M params -> ~228 MiB
// at Q4_HAD, sharing Target's pinned `lm_head` and O(1) NVMe `embed_tokens`):
//   - Compact `JNMT0001` `.jnsm` binary format with tamper-checked canonical
//     layout and BF16 / Q8 / Q4_HAD / Q3_HAD quantization presets.
//   - Zero-duplication Metal runtime sharing Target's `MTLDevice`, shader lib,
//     activation scratch, and `lm_head` (~242 MiB total extra GPU RAM!).
//   - Batched Multi-Node Wave Priority Tree drafting (`W <= 16`) with ZERO GDN
//     recurrent state rollback and full overlap with Target NVMe prefetching.
//   - Atomic `JNMS0001` ~200 KiB MTP prefix state snapshots matching `JNKV0001`.
//   - Pure-CPU reference oracle & Apple Silicon Metal CPU-vs-GPU parity test.
// ============================================================================

const std = @import("std");
const mtl = @import("metal.zig");
const st = @import("safetensors.zig");
const roster = @import("codec.zig");
const q35 = @import("engine.zig");

pub const MTP_MAGIC: [8]u8 = "JNMT0001".*;
pub const MTP_SNAP_MAGIC: [8]u8 = "JNMS0001".*;
pub const MTP_HEADER_SIZE: usize = 4096;
pub const MTP_SNAP_HEADER_SIZE: usize = 160;
pub const MTP_NUM_TENSORS: usize = 15;
pub const MTP_COMPLETE_MASK: u32 = (@as(u32, 1) << MTP_NUM_TENSORS) - 1;
pub const MAX_MTP_WAVE: usize = 16;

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

// ============================================================================
// Codec Spec, Canonical Payload Layout & Tamper-Checked JNMT0001 Header
// ============================================================================

pub const MtpCodecSpec = struct {
    fc: roster.MatrixCodec = .q4_had,
    attn: roster.MatrixCodec = .q4_had,
    mlp: roster.MatrixCodec = .q4_had,

    pub fn fromPreset(name: []const u8) !MtpCodecSpec {
        if (std.mem.eql(u8, name, "q4_had")) return .{ .fc = .q4_had, .attn = .q4_had, .mlp = .q4_had };
        if (std.mem.eql(u8, name, "q4_fc8")) return .{ .fc = .q8, .attn = .q4_had, .mlp = .q4_had };
        if (std.mem.eql(u8, name, "q3_had")) return .{ .fc = .q4_had, .attn = .q3_had, .mlp = .q3_had };
        if (std.mem.eql(u8, name, "q8")) return .{ .fc = .q8, .attn = .q8, .mlp = .q8 };
        if (std.mem.eql(u8, name, "bf16")) return .{ .fc = .bf16, .attn = .bf16, .mlp = .bf16 };
        return error.InvalidPreset;
    }

    pub fn validate(self: MtpCodecSpec) !void {
        try q35.validateCodec(self.fc);
        try q35.validateCodec(self.attn);
        try q35.validateCodec(self.mlp);
    }
};

pub const MtpLayout = struct {
    pre_fc_norm_emb_off: u64,
    pre_fc_norm_hid_off: u64,
    in_norm_off: u64,
    post_norm_off: u64,
    q_norm_off: u64,
    k_norm_off: u64,
    final_norm_off: u64,
    fc: q35.MatSlice,
    q_proj: q35.MatSlice,
    k_proj: q35.MatSlice,
    v_proj: q35.MatSlice,
    o_proj: q35.MatSlice,
    gate_proj: q35.MatSlice,
    up_proj: q35.MatSlice,
    down_proj: q35.MatSlice,
    total_bytes: u64,

    pub fn compute(cfg: q35.Qwen35Config, codecs: MtpCodecSpec) !MtpLayout {
        try cfg.validate();
        try codecs.validate();
        const D: u64 = cfg.hidden_size;
        const F: u64 = cfg.intermediate_size;
        const Q: u64 = cfg.qDim();
        const QG: u64 = cfg.qGateDim();
        const KV: u64 = cfg.kvDim();
        const HD: u64 = cfg.head_dim;
        var cur: u64 = 0;

        const pre_fc_norm_emb_off = try q35.placeVec(&cur, D);
        const pre_fc_norm_hid_off = try q35.placeVec(&cur, D);
        const in_norm_off = try q35.placeVec(&cur, D);
        const post_norm_off = try q35.placeVec(&cur, D);
        const q_norm_off = try q35.placeVec(&cur, HD);
        const k_norm_off = try q35.placeVec(&cur, HD);
        const final_norm_off = try q35.placeVec(&cur, D);

        const fc = try q35.placeMat(&cur, D, D * 2, codecs.fc);
        const q_proj = try q35.placeMat(&cur, QG, D, codecs.attn);
        const k_proj = try q35.placeMat(&cur, KV, D, codecs.attn);
        const v_proj = try q35.placeMat(&cur, KV, D, codecs.attn);
        const o_proj = try q35.placeMat(&cur, D, Q, codecs.attn);
        const gate_proj = try q35.placeMat(&cur, F, D, codecs.mlp);
        const up_proj = try q35.placeMat(&cur, F, D, codecs.mlp);
        const down_proj = try q35.placeMat(&cur, D, F, codecs.mlp);

        const total = try q35.alignUpU64(cur, q35.ALIGN_BYTES);
        if (total > std.math.maxInt(u32)) return error.HeaderSizeOverflow;

        return .{
            .pre_fc_norm_emb_off = pre_fc_norm_emb_off,
            .pre_fc_norm_hid_off = pre_fc_norm_hid_off,
            .in_norm_off = in_norm_off,
            .post_norm_off = post_norm_off,
            .q_norm_off = q_norm_off,
            .k_norm_off = k_norm_off,
            .final_norm_off = final_norm_off,
            .fc = fc,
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

pub const MtpHeader = struct {
    version: u32 = 1,
    cfg: q35.Qwen35Config = .{},
    codecs: MtpCodecSpec = .{},
    payload_bytes: u64 = 0,
    total_file_bytes: u64 = 0,
    packed_mask: u32 = 0,

    pub fn buildLayout(cfg: q35.Qwen35Config, codecs: MtpCodecSpec) !MtpHeader {
        const lay = try MtpLayout.compute(cfg, codecs);
        const tot = std.math.add(u64, MTP_HEADER_SIZE, lay.total_bytes) catch return error.HeaderSizeOverflow;
        return .{
            .version = 1,
            .cfg = cfg,
            .codecs = codecs,
            .payload_bytes = lay.total_bytes,
            .total_file_bytes = tot,
            .packed_mask = 0,
        };
    }

    pub fn isComplete(self: *const MtpHeader) bool {
        return (self.packed_mask & MTP_COMPLETE_MASK) == MTP_COMPLETE_MASK;
    }

    pub fn packedCount(self: *const MtpHeader) usize {
        return @popCount(self.packed_mask & MTP_COMPLETE_MASK);
    }

    pub fn effectiveBpw(self: *const MtpHeader) f64 {
        const D: f64 = @floatFromInt(self.cfg.hidden_size);
        const F: f64 = @floatFromInt(self.cfg.intermediate_size);
        const Q: f64 = @floatFromInt(self.cfg.qDim());
        const QG: f64 = @floatFromInt(self.cfg.qGateDim());
        const KV: f64 = @floatFromInt(self.cfg.kvDim());
        const total_params = (2.0 * D * D) + (QG * D) + (2.0 * KV * D) + (Q * D) + (3.0 * F * D);
        if (total_params <= 0.0) return 0.0;
        return (@as(f64, @floatFromInt(self.payload_bytes)) * 8.0) / total_params;
    }

    pub fn encode(self: *const MtpHeader, out: *[MTP_HEADER_SIZE]u8) void {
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

        wBytes(out, &p, &MTP_MAGIC);
        wU32(out, &p, self.version);
        wU32(out, &p, self.cfg.hidden_size);
        wU32(out, &p, self.cfg.intermediate_size);
        wU32(out, &p, self.cfg.num_layers);
        wU32(out, &p, self.cfg.vocab_size);
        wU32(out, &p, self.cfg.num_q_heads);
        wU32(out, &p, self.cfg.num_kv_heads);
        wU32(out, &p, self.cfg.head_dim);
        wU32(out, &p, self.cfg.rotary_dim);
        wU32(out, &p, @bitCast(self.cfg.rms_norm_eps));
        wU32(out, &p, @bitCast(self.cfg.rope_theta));
        out[p + 0] = @intFromEnum(self.codecs.fc);
        out[p + 1] = @intFromEnum(self.codecs.attn);
        out[p + 2] = @intFromEnum(self.codecs.mlp);
        p += 8;
        wU64(out, &p, self.payload_bytes);
        wU64(out, &p, self.total_file_bytes);
        wU32(out, &p, self.packed_mask);
    }

    pub fn decode(raw: *const [MTP_HEADER_SIZE]u8) !MtpHeader {
        if (!std.mem.eql(u8, raw[0..8], &MTP_MAGIC)) return error.InvalidMtpMagic;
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
        if (version != 1) return error.UnsupportedMtpVersion;

        var cfg = q35.Qwen35Config{};
        cfg.hidden_size = rU32(raw, &p);
        cfg.intermediate_size = rU32(raw, &p);
        cfg.num_layers = rU32(raw, &p);
        cfg.vocab_size = rU32(raw, &p);
        cfg.num_q_heads = rU32(raw, &p);
        cfg.num_kv_heads = rU32(raw, &p);
        cfg.head_dim = rU32(raw, &p);
        cfg.rotary_dim = rU32(raw, &p);
        cfg.rms_norm_eps = @bitCast(rU32(raw, &p));
        cfg.rope_theta = @bitCast(rU32(raw, &p));

        const codecs = MtpCodecSpec{
            .fc = try q35.codecFromU8(raw[p + 0]),
            .attn = try q35.codecFromU8(raw[p + 1]),
            .mlp = try q35.codecFromU8(raw[p + 2]),
        };
        p += 8;
        const stored_pay = rU64(raw, &p);
        const stored_tot = rU64(raw, &p);
        const packed_mask = rU32(raw, &p);

        var exp = try buildLayout(cfg, codecs);
        if (stored_pay != exp.payload_bytes or stored_tot != exp.total_file_bytes) return error.InvalidMtpLayout;
        exp.packed_mask = packed_mask;
        return exp;
    }
};

// ============================================================================
// MTP Shard Packer (`janus pack-mtp`)
// ============================================================================

pub const PackMtpStats = struct {
    packed_tensors: usize,
    expected_tensors: usize,
    total_bytes: u64,
    effective_bpw: f64,
    elapsed_s: f64,
    complete: bool,
};

fn findMtpTensor(sf: *const st.SafetensorsFile, suffix: []const u8) ?st.TensorInfo {
    const prefixes = [_][]const u8{ "mtp.", "model.mtp.", "language_model.mtp.", "language_model.model.mtp." };
    var buf: [256]u8 = undefined;
    for (prefixes) |pfx| {
        const name = std.fmt.bufPrint(&buf, "{s}{s}", .{ pfx, suffix }) catch continue;
        if (sf.get(name)) |ti| return ti;
    }
    return null;
}

fn resolveMtpMatrix(sf: *const st.SafetensorsFile, base_suffix: []const u8, exp_rows: usize, exp_cols: usize) !?q35.ResolvedMatrix {
    var w_buf: [256]u8 = undefined;
    const w_sfx = try std.fmt.bufPrint(&w_buf, "{s}.weight", .{base_suffix});
    const ti = findMtpTensor(sf, w_sfx) orelse return null;

    if (ti.dtype == .u32) {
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

pub fn packMtpFromShard(
    alloc: std.mem.Allocator,
    cfg_path: []const u8,
    shard_path: []const u8,
    out_path: []const u8,
    preset_name: []const u8,
    verbose: bool,
) !PackMtpStats {
    const t0 = roster.monotonicNs();
    const cfg = try q35.Qwen35Config.loadFromConfigFile(alloc, cfg_path);
    const codecs = try MtpCodecSpec.fromPreset(preset_name);
    var hdr = try MtpHeader.buildLayout(cfg, codecs);
    const lay = try MtpLayout.compute(cfg, codecs);

    var sf = try st.SafetensorsFile.openMmap(alloc, shard_path);
    defer {
        sf.evictPages();
        sf.deinit();
    }
    const add_norm_one = q35.shardNeedsNormOffset(&sf);

    const out_z = try alloc.dupeSentinel(u8, out_path, 0);
    defer alloc.free(out_z);
    const fd = std.c.open(out_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);

    const sz_i64: i64 = std.math.cast(i64, hdr.total_file_bytes) orelse return error.OffsetOverflow;
    if (std.c.ftruncate(fd, sz_i64) != 0) return error.TruncateFailed;

    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    const Q: usize = @intCast(cfg.qDim());
    const QG: usize = @intCast(cfg.qGateDim());
    const KV: usize = @intCast(cfg.kvDim());
    const HD: usize = cfg.head_dim;
    const base_off: u64 = MTP_HEADER_SIZE;

    const vecs = [_]struct { name: []const u8, len: usize, off: u64, bit: u5 }{
        .{ .name = "pre_fc_norm_embedding.weight", .len = D, .off = lay.pre_fc_norm_emb_off, .bit = 0 },
        .{ .name = "pre_fc_norm_hidden.weight", .len = D, .off = lay.pre_fc_norm_hid_off, .bit = 1 },
        .{ .name = "layers.0.input_layernorm.weight", .len = D, .off = lay.in_norm_off, .bit = 2 },
        .{ .name = "layers.0.post_attention_layernorm.weight", .len = D, .off = lay.post_norm_off, .bit = 3 },
        .{ .name = "layers.0.self_attn.q_norm.weight", .len = HD, .off = lay.q_norm_off, .bit = 4 },
        .{ .name = "layers.0.self_attn.k_norm.weight", .len = HD, .off = lay.k_norm_off, .bit = 5 },
        .{ .name = "norm.weight", .len = D, .off = lay.final_norm_off, .bit = 6 },
    };
    for (vecs) |v| {
        if (findMtpTensor(&sf, v.name)) |ti| {
            try q35.packVectorToFd(alloc, &sf, ti, v.len, add_norm_one, fd, base_off + v.off);
            hdr.packed_mask |= (@as(u32, 1) << v.bit);
        }
    }

    const mats = [_]struct { name: []const u8, r: usize, c: usize, codec: roster.MatrixCodec, ms: q35.MatSlice, bit: u5 }{
        .{ .name = "fc", .r = D, .c = D * 2, .codec = codecs.fc, .ms = lay.fc, .bit = 7 },
        .{ .name = "layers.0.self_attn.q_proj", .r = QG, .c = D, .codec = codecs.attn, .ms = lay.q_proj, .bit = 8 },
        .{ .name = "layers.0.self_attn.k_proj", .r = KV, .c = D, .codec = codecs.attn, .ms = lay.k_proj, .bit = 9 },
        .{ .name = "layers.0.self_attn.v_proj", .r = KV, .c = D, .codec = codecs.attn, .ms = lay.v_proj, .bit = 10 },
        .{ .name = "layers.0.self_attn.o_proj", .r = D, .c = Q, .codec = codecs.attn, .ms = lay.o_proj, .bit = 11 },
        .{ .name = "layers.0.mlp.gate_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = lay.gate_proj, .bit = 12 },
        .{ .name = "layers.0.mlp.up_proj", .r = F, .c = D, .codec = codecs.mlp, .ms = lay.up_proj, .bit = 13 },
        .{ .name = "layers.0.mlp.down_proj", .r = D, .c = F, .codec = codecs.mlp, .ms = lay.down_proj, .bit = 14 },
    };
    for (mats) |m| {
        if (try resolveMtpMatrix(&sf, m.name, m.r, m.c)) |rm| {
            if (verbose) outPrint("  [pack-mtp] mtp.{s} [{d}x{d}] ({s})...\n", .{ m.name, m.r, m.c, m.codec.name() });
            try q35.packMatrixToFd(alloc, &sf, rm, m.codec, fd, base_off, m.ms);
            hdr.packed_mask |= (@as(u32, 1) << m.bit);
            sf.evictPages();
        }
    }

    var hdr_raw: [MTP_HEADER_SIZE]u8 = undefined;
    hdr.encode(&hdr_raw);
    try q35.pwriteExact(fd, &hdr_raw, 0);
    _ = std.c.fsync(fd);

    const elapsed_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9;
    return .{
        .packed_tensors = hdr.packedCount(),
        .expected_tensors = MTP_NUM_TENSORS,
        .total_bytes = hdr.total_file_bytes,
        .effective_bpw = hdr.effectiveBpw(),
        .elapsed_s = elapsed_s,
        .complete = hdr.isComplete(),
    };
}

// ============================================================================
// GPU-Resident 1-Layer Full-Attention MTP Head (Shares Target Metal Context!)
// ============================================================================

pub const MtpHead = struct {
    alloc: std.mem.Allocator,
    target: *q35.Qwen35MetalEngine,
    hdr: MtpHeader,
    lay: MtpLayout,
    model_identity_sha: [32]u8,
    max_seq: usize,
    max_b: usize,
    cur_pos: usize = 0,
    rope_pos_offset: u32 = 0,

    // GPU-resident MTP weights + 1-layer FP16 KV cache + tiny fusion scratch
    weights_buf: mtl.SharedBuffer,
    k_cache: mtl.SharedBuffer, // [max_seq, KV] f16 (4 MiB @ ctx=2048!)
    v_cache: mtl.SharedBuffer, // [max_seq, KV] f16 (4 MiB @ ctx=2048!)
    e_in: mtl.SharedBuffer, // [max_b, D] f32
    h_in: mtl.SharedBuffer, // [max_b, D] f32
    fc_in: mtl.SharedBuffer, // [max_b, 2*D] f32

    // Host/UMA MTP hidden pools (`D` f32s per slot)
    root_h: []f32, // post-mtp.norm hidden state of tree root
    prev_h: []f32, // last target post-final_norm hidden state (`h_{cur_pos}`)
    has_prev_h: bool = false,
    tree_h_pool: []f32, // [MAX_PREFILL_BATCH, D] post-mtp.norm states of expanded draft slots

    load_s: f64 = 0.0,
    gpu_mib: f64 = 0.0,

    pub fn open(
        alloc: std.mem.Allocator,
        target: *q35.Qwen35MetalEngine,
        mtp_path: []const u8,
        max_b_req: usize,
    ) !MtpHead {
        const t0 = roster.monotonicNs();
        if (target.stream_lm_head) return error.MtpRequiresPinnedLmHead;
        const max_b: usize = @max(@as(usize, 2), @min(max_b_req, target.max_batch));

        const pz = try alloc.dupeSentinel(u8, mtp_path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);

        var st_file: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_file) != 0 or (st_file.mode & std.c.S.IFMT) != std.c.S.IFREG) return error.NotRegularFile;
        if (st_file.size < MTP_HEADER_SIZE) return error.TruncatedMtpFile;
        const file_size: u64 = @intCast(st_file.size);

        var hdr_raw: [MTP_HEADER_SIZE]u8 = undefined;
        try q35.preadExact(fd, &hdr_raw, 0);
        const hdr = try MtpHeader.decode(&hdr_raw);
        if (file_size < hdr.total_file_bytes) return error.TruncatedMtpFile;
        if (!hdr.isComplete()) return error.IncompleteMtpFile;

        const tc = target.hdr.cfg;
        const mc = hdr.cfg;
        if (mc.hidden_size != tc.hidden_size or
            mc.intermediate_size != tc.intermediate_size or
            mc.vocab_size != tc.vocab_size or
            mc.num_q_heads != tc.num_q_heads or
            mc.num_kv_heads != tc.num_kv_heads or
            mc.head_dim != tc.head_dim or
            mc.rotary_dim != tc.rotary_dim)
        {
            return error.MtpConfigMismatch;
        }

        var id_h = std.crypto.hash.sha2.Sha256.init(.{});
        id_h.update(&hdr_raw);
        var sz_b: [8]u8 = undefined;
        std.mem.writeInt(u64, &sz_b, file_size, .little);
        id_h.update(&sz_b);
        var model_id_sha: [32]u8 = undefined;
        id_h.final(&model_id_sha);

        const lay = try MtpLayout.compute(mc, hdr.codecs);
        const D: usize = mc.hidden_size;
        const KV: usize = @intCast(mc.kvDim());
        const max_seq = target.max_seq;

        var weights_buf = try target.ctx.allocSharedBuffer(@intCast(lay.total_bytes));
        errdefer weights_buf.deinit();
        try q35.preadExact(fd, weights_buf.bytes, MTP_HEADER_SIZE);

        const kv_bytes = max_seq * KV * 2;
        var k_cache = try target.ctx.allocSharedBuffer(kv_bytes);
        errdefer k_cache.deinit();
        @memset(k_cache.bytes, 0);
        var v_cache = try target.ctx.allocSharedBuffer(kv_bytes);
        errdefer v_cache.deinit();
        @memset(v_cache.bytes, 0);

        var e_in = try target.ctx.allocSharedBuffer(max_b * D * 4);
        errdefer e_in.deinit();
        var h_in = try target.ctx.allocSharedBuffer(max_b * D * 4);
        errdefer h_in.deinit();
        var fc_in = try target.ctx.allocSharedBuffer(max_b * 2 * D * 4);
        errdefer fc_in.deinit();

        const root_h = try alloc.alloc(f32, D);
        errdefer alloc.free(root_h);
        @memset(root_h, 0.0);
        const prev_h = try alloc.alloc(f32, D);
        errdefer alloc.free(prev_h);
        @memset(prev_h, 0.0);
        const tree_h_pool = try alloc.alloc(f32, q35.MAX_PREFILL_BATCH * D);
        errdefer alloc.free(tree_h_pool);
        @memset(tree_h_pool, 0.0);

        const total_gpu_b: u64 = @intCast(weights_buf.bytes.len + k_cache.bytes.len + v_cache.bytes.len + e_in.bytes.len + h_in.bytes.len + fc_in.bytes.len);
        const load_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9;

        return .{
            .alloc = alloc,
            .target = target,
            .hdr = hdr,
            .lay = lay,
            .model_identity_sha = model_id_sha,
            .max_seq = max_seq,
            .max_b = max_b,
            .weights_buf = weights_buf,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .e_in = e_in,
            .h_in = h_in,
            .fc_in = fc_in,
            .root_h = root_h,
            .prev_h = prev_h,
            .tree_h_pool = tree_h_pool,
            .load_s = load_s,
            .gpu_mib = @as(f64, @floatFromInt(total_gpu_b)) / (1024.0 * 1024.0),
        };
    }

    pub fn deinit(self: *MtpHead) void {
        self.alloc.free(self.tree_h_pool);
        self.alloc.free(self.prev_h);
        self.alloc.free(self.root_h);
        self.fc_in.deinit();
        self.h_in.deinit();
        self.e_in.deinit();
        self.v_cache.deinit();
        self.k_cache.deinit();
        self.weights_buf.deinit();
    }

    pub fn resetState(self: *MtpHead) void {
        self.cur_pos = 0;
        self.has_prev_h = false;
    }

    pub fn asAnchor(self: *MtpHead) q35.MtpAnchor {
        const Callbacks = struct {
            fn extendFn(raw: *anyopaque, toks: []const u32, h_vecs: []const f32, want_top8: bool, temp: f32) anyerror!q35.SpeculativeSession.Top8 {
                const mh: *MtpHead = @ptrCast(@alignCast(raw));
                const lg = try mh.extend(toks, h_vecs, want_top8);
                if (!want_top8) return .{};
                return q35.SpeculativeSession.top8SoftmaxProbs(lg, temp);
            }
            fn waveD1Fn(raw: *anyopaque, d1_toks: []const u32, base_pos: usize, temp: f32, out_d2: *[8]q35.SpeculativeSession.Top8) anyerror!void {
                const mh: *MtpHead = @ptrCast(@alignCast(raw));
                const m = @min(d1_toks.len, 8);
                if (m == 0) return;
                var psl: [8]u8 = @splat(0xFF);
                var dep: [8]u8 = @splat(0);
                var anc: [8][4]u32 = @splat(.{ 0, 0, 0, 0 });
                for (0..m) |i| q35.setAncBit(&anc[i], i);
                const sums = try mh.stepDraftWave(d1_toks[0..m], psl[0..m], base_pos, 0, dep[0..m], anc[0..m], temp);
                for (0..m) |i| out_d2[i] = q35.SpeculativeSession.top8FromSummary(&sums[i], temp);
            }
            fn prevHFn(raw: *anyopaque) []f32 {
                const mh: *MtpHead = @ptrCast(@alignCast(raw));
                return mh.prev_h;
            }
            fn setHasPrevHFn(raw: *anyopaque, v: bool) void {
                const mh: *MtpHead = @ptrCast(@alignCast(raw));
                if (!v) {
                    mh.resetState();
                } else {
                    mh.has_prev_h = true;
                }
            }
        };
        return .{
            .ctx = self,
            .extend_fn = Callbacks.extendFn,
            .wave_d1_fn = Callbacks.waveD1Fn,
            .prev_h_fn = Callbacks.prevHFn,
            .set_has_prev_h_fn = Callbacks.setHasPrevHFn,
        };
    }

    fn encodePreFcAndLayerBody(
        self: *const MtpHead,
        enc: mtl.Id,
        B: usize,
        pos0: usize,
        tree_slot_base: ?usize,
        depth_packed: ?*const [q35.MAX_PREFILL_BATCH]u8,
        anc_arr: ?*const [q35.MAX_PREFILL_BATCH][4]u32,
    ) void {
        const tgt = self.target;
        const cfg = self.hdr.cfg;
        const codecs = self.hdr.codecs;
        const lay = self.lay;
        const wbuf = self.weights_buf.buf;

        const D: u32 = cfg.hidden_size;
        const F: u32 = cfg.intermediate_size;
        const Q: u32 = @intCast(cfg.qDim());
        const QG: u32 = @intCast(cfg.qGateDim());
        const KV: u32 = @intCast(cfg.kvDim());
        const HD: u32 = cfg.head_dim;

        const fc_had = codecs.fc.usesHadamard();
        const attn_had = codecs.attn.usesHadamard();
        const mlp_had = codecs.mlp.usesHadamard();

        // 1. Pre-FC RMSNorm + concat([embed_norm, hidden_norm]) (+ optional FWHT-64) -> fc_in[B, 2*D]
        const fuse_d = [4]u32{ D, @bitCast(cfg.rms_norm_eps), if (fc_had) 1 else 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_mtp_fuse.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.e_in.buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.h_in.buf, @as(usize, 0), @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.pre_fc_norm_emb_off)), @as(usize, 2) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.pre_fc_norm_hid_off)), @as(usize, 3) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.fc_in.buf, @as(usize, 0), @as(usize, 4) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&fuse_d)), @as(usize, 16), @as(usize, 5) });
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = 2, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });

        // 2. mtp.fc: [B, 2*D] -> tgt.x_resid[B, D]
        tgt.dispatchMatVec(enc, codecs.fc, self.fc_in.buf, wbuf, @intCast(lay.fc.data_off), wbuf, @intCast(lay.fc.sc_off), tgt.x_resid.buf, D * 2, D, B);

        // 3. mtp.layers.0 (Full Gated Attention)
        tgt.dispatchRmsNorm(enc, tgt.x_resid.buf, wbuf, @intCast(lay.in_norm_off), tgt.x_norm.buf, tgt.x_rot.buf, D, attn_had, 0, B);
        const x_attn = if (attn_had) tgt.x_rot.buf else tgt.x_norm.buf;
        tgt.dispatchMatVec(enc, codecs.attn, x_attn, wbuf, @intCast(lay.q_proj.data_off), wbuf, @intCast(lay.q_proj.sc_off), tgt.qg_raw.buf, D, QG, B);
        tgt.dispatchMatVec(enc, codecs.attn, x_attn, wbuf, @intCast(lay.k_proj.data_off), wbuf, @intCast(lay.k_proj.sc_off), tgt.k_raw.buf, D, KV, B);
        tgt.dispatchMatVec(enc, codecs.attn, x_attn, wbuf, @intCast(lay.v_proj.data_off), wbuf, @intCast(lay.v_proj.sc_off), tgt.v_raw.buf, D, KV, B);

        const qk_d0 = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, cfg.rotary_dim };
        const gqa_d = [4]u32{ cfg.num_q_heads, cfg.num_kv_heads, HD, @intCast(pos0) };

        if (tree_slot_base) |sbase| {
            const qk_d1 = [4]u32{ @intCast(pos0), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), @as(u32, @intCast(B)) | (@as(u32, @intCast(sbase)) << 8) };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_attn_qk_tree.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.k_raw.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.v_raw.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.q_norm_off)), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.k_norm_off)), @as(usize, 4) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.q_buf.buf, @as(usize, 0), @as(usize, 5) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.buf, @as(usize, 0), @as(usize, 7) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.buf, @as(usize, 0), @as(usize, 8) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(depth_packed.?)), @as(usize, q35.MAX_PREFILL_BATCH), @as(usize, 11) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = B, .d = 1 },
                mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
            });

            const tree_d = [4]u32{ @intCast(B), @intCast(sbase + B - 1), 0, 0 };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_attn_gqa_tree.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.q_buf.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.buf, @as(usize, 0), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.attn_out.buf, @as(usize, 0), @as(usize, 4) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&tree_d)), @as(usize, 16), @as(usize, 6) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(anc_arr.?)), @as(usize, @sizeOf([q35.MAX_PREFILL_BATCH][4]u32)), @as(usize, 7) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = cfg.num_q_heads, .h = B, .d = 1 },
                mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
            });
        } else {
            const qk_d1 = [4]u32{ @intCast(pos0), @bitCast(cfg.rms_norm_eps), @bitCast(cfg.rope_theta), self.rope_pos_offset };
            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_attn_qk.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.qg_raw.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.k_raw.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.v_raw.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.q_norm_off)), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ wbuf, @as(usize, @intCast(lay.k_norm_off)), @as(usize, 4) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.q_buf.buf, @as(usize, 0), @as(usize, 5) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.agate_buf.buf, @as(usize, 0), @as(usize, 6) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.buf, @as(usize, 0), @as(usize, 7) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.buf, @as(usize, 0), @as(usize, 8) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d0)), @as(usize, 16), @as(usize, 9) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&qk_d1)), @as(usize, 16), @as(usize, 10) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = @as(usize, cfg.num_q_heads) + @as(usize, cfg.num_kv_heads), .h = B, .d = 1 },
                mtl.MTLSize{ .w = HD, .h = 1, .d = 1 },
            });

            mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_attn_gqa.pso});
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.q_buf.buf, @as(usize, 0), @as(usize, 0) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.agate_buf.buf, @as(usize, 0), @as(usize, 1) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.k_cache.buf, @as(usize, 0), @as(usize, 2) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ self.v_cache.buf, @as(usize, 0), @as(usize, 3) });
            mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.attn_out.buf, @as(usize, 0), @as(usize, 4) });
            mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&gqa_d)), @as(usize, 16), @as(usize, 5) });
            mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
                mtl.MTLSize{ .w = cfg.num_q_heads, .h = B, .d = 1 },
                mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
            });
        }

        const o_in = if (attn_had) blk: {
            tgt.dispatchFwht64(enc, tgt.attn_out.buf, tgt.attn_out_rot.buf, Q, B);
            break :blk tgt.attn_out_rot.buf;
        } else tgt.attn_out.buf;
        tgt.dispatchMatVec(enc, codecs.attn, o_in, wbuf, @intCast(lay.o_proj.data_off), wbuf, @intCast(lay.o_proj.sc_off), tgt.delta_buf.buf, Q, D, B);
        tgt.dispatchResidAdd(enc, tgt.x_resid.buf, tgt.delta_buf.buf, D, B);

        // 4. Post-attention norm + SwiGLU MLP + residual add
        tgt.dispatchRmsNorm(enc, tgt.x_resid.buf, wbuf, @intCast(lay.post_norm_off), tgt.x_norm.buf, tgt.x_rot.buf, D, mlp_had, 0, B);
        const x_mlp = if (mlp_had) tgt.x_rot.buf else tgt.x_norm.buf;
        tgt.dispatchMatVec(enc, codecs.mlp, x_mlp, wbuf, @intCast(lay.gate_proj.data_off), wbuf, @intCast(lay.gate_proj.sc_off), tgt.mlp_gate.buf, D, F, B);
        tgt.dispatchMatVec(enc, codecs.mlp, x_mlp, wbuf, @intCast(lay.up_proj.data_off), wbuf, @intCast(lay.up_proj.sc_off), tgt.mlp_up.buf, D, F, B);
        const sw_dims = [4]u32{ F, if (mlp_had) 1 else 0, 0, 0 };
        mtl.msgSel(void, enc, mtl.sels.setComputePipelineState, .{tgt.p_swiglu_fwht64.pso});
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.mlp_gate.buf, @as(usize, 0), @as(usize, 0) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.mlp_up.buf, @as(usize, 0), @as(usize, 1) });
        mtl.msgSel(void, enc, mtl.sels.setBuffer, .{ tgt.mlp_act.buf, @as(usize, 0), @as(usize, 2) });
        mtl.msgSel(void, enc, mtl.sels.setBytes, .{ @as(*const anyopaque, @ptrCast(&sw_dims)), @as(usize, 16), @as(usize, 3) });
        mtl.msgSel(void, enc, mtl.sels.dispatchThreadgroups, .{
            mtl.MTLSize{ .w = (@as(usize, F) / 64 + 7) / 8, .h = B, .d = 1 },
            mtl.MTLSize{ .w = 256, .h = 1, .d = 1 },
        });
        tgt.dispatchMatVec(enc, codecs.mlp, tgt.mlp_act.buf, wbuf, @intCast(lay.down_proj.data_off), wbuf, @intCast(lay.down_proj.sc_off), tgt.delta_buf.buf, F, D, B);
        tgt.dispatchResidAdd(enc, tgt.x_resid.buf, tgt.delta_buf.buf, D, B);
    }

    /// Commits `tokens[0..N]` paired with target post-final_norm hidden states `h_vecs[0..N*D]`
    /// into the 1-layer MTP KV cache at `[cur_pos .. cur_pos + N)`.
    /// When `compute_last_logits == true`, updates `self.root_h` to the final post-`mtp.norm`
    /// hidden state and returns Target-`lm_head` logits `[V]` predicting the next token.
    pub fn extend(
        self: *MtpHead,
        tokens: []const u32,
        h_vecs: []const f32,
        compute_last_logits: bool,
    ) ![]const f32 {
        const N = tokens.len;
        const D: usize = self.hdr.cfg.hidden_size;
        if (N == 0) return error.EmptyPrompt;
        if (h_vecs.len != N * D) return error.InvalidBatchSize;
        if (self.cur_pos + N > self.max_seq) return error.ContextOverflow;

        const tgt = self.target;
        const lm_had = tgt.hdr.codecs.lm_head.usesHadamard();
        const e_ptr: [*]f32 = @ptrCast(@alignCast(self.e_in.bytes.ptr));
        const h_ptr: [*]f32 = @ptrCast(@alignCast(self.h_in.bytes.ptr));

        var off: usize = 0;
        while (off < N) {
            const B = @min(self.max_b, N - off);
            const is_last = (off + B == N);

            for (0..B) |b| {
                try tgt.loadEmbedToken(tokens[off + b], e_ptr[b * D .. (b + 1) * D]);
            }
            @memcpy(h_ptr[0 .. B * D], h_vecs[off * D .. (off + B) * D]);

            const pool = mtl.poolPush();
            defer mtl.poolPop(pool);

            const cb = mtl.msgSel(mtl.Id, tgt.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
            const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
            self.encodePreFcAndLayerBody(enc, B, self.cur_pos, null, null, null);
            if (is_last and compute_last_logits) {
                const last_off: u32 = @intCast((B - 1) * D);
                tgt.dispatchRmsNorm(enc, tgt.x_resid.buf, self.weights_buf.buf, @intCast(self.lay.final_norm_off), tgt.x_norm.buf, tgt.x_rot.buf, @intCast(D), lm_had, last_off, 1);
                tgt.encodeLmHeadRowOnCurrentNorm(enc, 0);
            }
            mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
            try tgt.submitAndWait(cb);

            if (is_last and compute_last_logits) {
                @memcpy(self.root_h, tgt.lastNormHiddenSlice(1));
            }
            self.cur_pos += B;
            off += B;
        }
        const lg: [*]const f32 = @ptrCast(@alignCast(tgt.logits_buf.bytes.ptr));
        return lg[0..self.hdr.cfg.vocab_size];
    }

    /// Runs a batched wave of `1 <= W <= max_b` tree frontier nodes through the 1-layer MTP head
    /// + shared Target `lm_head` in ONE Metal CB, writing temporary KVs into `base_pos + slot_base + w`,
    /// saving post-`mtp.norm` states into `tree_h_pool[slot_base .. slot_base + W]`, and returning
    /// exact Top-32 GPU summaries `NodeLogitSummary[W]`.
    pub fn stepDraftWave(
        self: *MtpHead,
        wave_toks: []const u32,
        wave_parent_slots: []const u8, // 0xFF => self.root_h, else self.tree_h_pool[slot]
        base_pos: usize,
        slot_base: usize,
        wave_depths: []const u8, // 0 for depth-1 children of root, 1 for depth-2, ...
        wave_anc_masks: []const [4]u32,
        temp: f32,
    ) ![]const q35.NodeLogitSummary {
        const W = wave_toks.len;
        const tgt = self.target;
        const sb = tgt.spec_bufs orelse return error.SpecVerifyNotEnabled;
        if (W == 0 or W > self.max_b or W > sb.logits_cap) return error.InvalidBatchSize;
        if (wave_parent_slots.len != W or wave_depths.len != W or wave_anc_masks.len != W) return error.InvalidBatchSize;
        if (slot_base + W > q35.MAX_PREFILL_BATCH or base_pos + slot_base + W > self.max_seq) return error.InvalidBatchSize;

        const D: usize = self.hdr.cfg.hidden_size;
        const lm_had = tgt.hdr.codecs.lm_head.usesHadamard();
        const e_ptr: [*]f32 = @ptrCast(@alignCast(self.e_in.bytes.ptr));
        const h_ptr: [*]f32 = @ptrCast(@alignCast(self.h_in.bytes.ptr));

        for (0..W) |w| {
            try tgt.loadEmbedToken(wave_toks[w], e_ptr[w * D .. (w + 1) * D]);
            const psl = wave_parent_slots[w];
            const src_h = if (psl == 0xFF)
                self.root_h
            else
                self.tree_h_pool[@as(usize, psl) * D .. (@as(usize, psl) + 1) * D];
            @memcpy(h_ptr[w * D .. (w + 1) * D], src_h);
        }

        var depth_packed: [q35.MAX_PREFILL_BATCH]u8 align(4) = @splat(0);
        var anc_arr: [q35.MAX_PREFILL_BATCH][4]u32 align(16) = @splat(.{ 0, 0, 0, 0 });
        for (0..W) |w| {
            depth_packed[w] = @intCast(@as(u32, wave_depths[w]) + self.rope_pos_offset);
            anc_arr[w] = wave_anc_masks[w];
        }

        const pool = mtl.poolPush();
        defer mtl.poolPop(pool);

        const cb = mtl.msgSel(mtl.Id, tgt.ctx.queue, mtl.sels.commandBuffer, .{}) orelse return error.MetalCommandBufferFailed;
        const enc = mtl.msgSel(mtl.Id, cb, mtl.sels.computeCommandEncoder, .{}) orelse return error.MetalEncoderFailed;
        self.encodePreFcAndLayerBody(enc, W, base_pos, slot_base, &depth_packed, &anc_arr);
        tgt.dispatchRmsNorm(enc, tgt.x_resid.buf, self.weights_buf.buf, @intCast(self.lay.final_norm_off), tgt.x_norm.buf, tgt.x_rot.buf, @intCast(D), lm_had, 0, W);
        tgt.encodeLmHeadTopKOnCurrentNorm(enc, W, temp, false);
        mtl.msgSel(void, enc, mtl.sels.endEncoding, .{});
        try tgt.submitAndWait(cb);

        @memcpy(self.tree_h_pool[slot_base * D .. (slot_base + W) * D], tgt.lastNormHiddenSlice(W));
        const sum_ptr: [*]const q35.NodeLogitSummary = @ptrCast(@alignCast(sb.verify_summary.?.bytes.ptr));
        return sum_ptr[0..W];
    }

    /// Atomically saves MTP prefix state (`k_cache[0..S-1]`, `v_cache[0..S-1]`, `prev_h = h_{S-1}`, `JNMS0001`).
    pub fn savePrefixState(self: *const MtpHead, path: []const u8, prefix_ids: []const u32) !q35.PrefixSnapResult {
        const t0 = roster.monotonicNs();
        if (prefix_ids.len == 0 or !self.has_prev_h or self.cur_pos != prefix_ids.len - 1 or prefix_ids.len > self.max_seq) {
            return error.InvalidPrefixState;
        }
        const kv_row_b: usize = @intCast(self.hdr.cfg.kvDim() * 2);
        const kv_active = self.cur_pos * kv_row_b;
        const h_bytes = self.prev_h.len * 4;
        const payload_bytes: u64 = @intCast(kv_active * 2 + h_bytes);

        var pay_h = std.crypto.hash.sha2.Sha256.init(.{});
        if (kv_active > 0) {
            pay_h.update(self.k_cache.bytes[0..kv_active]);
            pay_h.update(self.v_cache.bytes[0..kv_active]);
        }
        pay_h.update(std.mem.sliceAsBytes(self.prev_h));
        var payload_sha: [32]u8 = undefined;
        pay_h.final(&payload_sha);

        const prefix_sha = q35.Qwen35MetalEngine.hashTokenPrefix(prefix_ids);
        var hdr_b: [MTP_SNAP_HEADER_SIZE]u8 = @splat(0);
        @memcpy(hdr_b[0..8], &MTP_SNAP_MAGIC);
        std.mem.writeInt(u32, hdr_b[8..12], 1, .little);
        std.mem.writeInt(u32, hdr_b[12..16], @intCast(prefix_ids.len), .little);
        std.mem.writeInt(u64, hdr_b[16..24], payload_bytes, .little);
        @memcpy(hdr_b[24..56], &self.target.model_identity_sha);
        @memcpy(hdr_b[56..88], &self.model_identity_sha);
        @memcpy(hdr_b[88..120], &prefix_sha);
        @memcpy(hdr_b[120..152], &payload_sha);
        std.mem.writeInt(u32, hdr_b[152..156], self.rope_pos_offset, .little);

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
        try q35.pwriteExact(fd, &hdr_b, w_off);
        w_off += MTP_SNAP_HEADER_SIZE;
        if (kv_active > 0) {
            try q35.pwriteExact(fd, self.k_cache.bytes[0..kv_active], w_off);
            w_off += kv_active;
            try q35.pwriteExact(fd, self.v_cache.bytes[0..kv_active], w_off);
            w_off += kv_active;
        }
        try q35.pwriteExact(fd, std.mem.sliceAsBytes(self.prev_h), w_off);
        w_off += h_bytes;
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

    /// Strictly validates & loads a `JNMS0001` MTP prefix snapshot without mutating live state on failure.
    pub fn loadPrefixState(self: *MtpHead, path: []const u8, prefix_ids: []const u32) !q35.PrefixSnapResult {
        const t0 = roster.monotonicNs();
        if (prefix_ids.len == 0 or prefix_ids.len > self.max_seq) return .{ .hit = false };

        const pz = try self.alloc.dupeSentinel(u8, path, 0);
        defer self.alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY, .NONBLOCK = true }, @as(std.c.mode_t, 0));
        if (fd < 0) return .{ .hit = false };
        defer _ = std.c.close(fd);

        var st_f: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st_f) != 0 or (st_f.mode & std.c.S.IFMT) != std.c.S.IFREG) return .{ .hit = false };
        if (st_f.size < MTP_SNAP_HEADER_SIZE) return .{ .hit = false };
        const fsz: u64 = @intCast(st_f.size);

        var hdr_b: [MTP_SNAP_HEADER_SIZE]u8 = undefined;
        q35.preadExact(fd, &hdr_b, 0) catch return .{ .hit = false };
        if (!std.mem.eql(u8, hdr_b[0..8], &MTP_SNAP_MAGIC)) return .{ .hit = false };
        if (std.mem.readInt(u32, hdr_b[8..12], .little) != 1) return .{ .hit = false };
        if (std.mem.readInt(u32, hdr_b[12..16], .little) != prefix_ids.len) return .{ .hit = false };
        const payload_bytes = std.mem.readInt(u64, hdr_b[16..24], .little);
        if (!std.mem.eql(u8, hdr_b[24..56], &self.target.model_identity_sha)) return .{ .hit = false };
        if (!std.mem.eql(u8, hdr_b[56..88], &self.model_identity_sha)) return .{ .hit = false };
        const exp_pfx_sha = q35.Qwen35MetalEngine.hashTokenPrefix(prefix_ids);
        if (!std.mem.eql(u8, hdr_b[88..120], &exp_pfx_sha)) return .{ .hit = false };
        if (std.mem.readInt(u32, hdr_b[152..156], .little) != self.rope_pos_offset) return .{ .hit = false };

        const kv_row_b: usize = @intCast(self.hdr.cfg.kvDim() * 2);
        const kv_active = (prefix_ids.len - 1) * kv_row_b;
        const h_bytes = self.prev_h.len * 4;
        const exp_payload: u64 = @intCast(kv_active * 2 + h_bytes);
        if (payload_bytes != exp_payload or fsz != MTP_SNAP_HEADER_SIZE + exp_payload) return .{ .hit = false };

        const staging = try self.alloc.alloc(u8, @intCast(exp_payload));
        defer self.alloc.free(staging);
        q35.preadExact(fd, staging, MTP_SNAP_HEADER_SIZE) catch return .{ .hit = false };

        var got_sha: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(staging, &got_sha, .{});
        if (!std.mem.eql(u8, &got_sha, hdr_b[120..152])) return .{ .hit = false };

        var off: usize = 0;
        if (kv_active > 0) {
            @memcpy(self.k_cache.bytes[0..kv_active], staging[off .. off + kv_active]);
            off += kv_active;
            @memcpy(self.v_cache.bytes[0..kv_active], staging[off .. off + kv_active]);
            off += kv_active;
        }
        @memcpy(std.mem.sliceAsBytes(self.prev_h), staging[off .. off + h_bytes]);
        self.cur_pos = prefix_ids.len - 1;
        self.has_prev_h = true;

        return .{
            .hit = true,
            .tokens = prefix_ids.len,
            .bytes = @intCast(fsz),
            .elapsed_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9,
        };
    }
};

// ============================================================================
// Lossless Batched MTP Tree Speculative Session (Target + 1-Layer MTP Head)
// ============================================================================

pub const MtpSpeculativeSession = struct {
    target: *q35.Qwen35MetalEngine,
    mtp: *MtpHead,
    max_spec_b: usize,
    max_wave: usize,

    pub fn init(
        target: *q35.Qwen35MetalEngine,
        mtp: *MtpHead,
        max_spec_b: usize,
        max_wave: usize,
    ) !MtpSpeculativeSession {
        if (max_spec_b < 2 or max_spec_b > q35.MAX_PREFILL_BATCH) return error.InvalidBatchSize;
        try target.enableSpecVerify(max_spec_b, true);
        return .{
            .target = target,
            .mtp = mtp,
            .max_spec_b = max_spec_b,
            .max_wave = @max(@as(usize, 1), @min(max_wave, @min(MAX_MTP_WAVE, mtp.max_b))),
        };
    }

    pub fn resetState(self: *MtpSpeculativeSession) void {
        self.target.resetState();
        self.mtp.resetState();
    }

    /// Prefills `tokens` through Target (capturing all post-final_norm hidden states)
    /// and advances MTP's 1-layer KV cache to `target.cur_pos - 1` with `mtp.prev_h = h_{cur_pos - 1}`.
    pub fn prefill(self: *MtpSpeculativeSession, alloc: std.mem.Allocator, tokens: []const u32, compute_target_logits: bool) ![]const f32 {
        if (tokens.len == 0) return error.EmptyPrompt;
        const D: usize = self.target.hdr.cfg.hidden_size;
        const h_buf = try alloc.alloc(f32, tokens.len * D);
        defer alloc.free(h_buf);

        const logits = try self.target.prefillTokensCaptureHidden(tokens, h_buf, compute_target_logits);

        if (self.mtp.has_prev_h) {
            const pair_h = try alloc.alloc(f32, tokens.len * D);
            defer alloc.free(pair_h);
            @memcpy(pair_h[0..D], self.mtp.prev_h);
            if (tokens.len > 1) {
                @memcpy(pair_h[D .. tokens.len * D], h_buf[0 .. (tokens.len - 1) * D]);
            }
            _ = try self.mtp.extend(tokens, pair_h, false);
        } else if (tokens.len > 1) {
            _ = try self.mtp.extend(tokens[1..], h_buf[0 .. (tokens.len - 1) * D], false);
        }

        @memcpy(self.mtp.prev_h, h_buf[(tokens.len - 1) * D .. tokens.len * D]);
        self.mtp.has_prev_h = true;
        return logits;
    }

    /// Runs lossless speculative decoding (Bit-Exact Greedy, Exact Maximal-Coupling Stochastic,
    /// or Opt-In Bounded-KL) using Target's native 1-layer Full-Attention MTP head.
    pub fn generateFromLogits(
        self: *MtpSpeculativeSession,
        alloc: std.mem.Allocator,
        init_logits: []const f32,
        max_tokens: usize,
        cfg: q35.SpecConfig,
        on_token_ctx: ?*anyopaque,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) anyerror!bool,
    ) !q35.SpecGenResult {
        errdefer self.target.drainFirstLayerPrefetch();
        var res = q35.SpecGenResult{};
        if (max_tokens == 0) return res;
        if (!self.mtp.has_prev_h or self.target.cur_pos != self.mtp.cur_pos + 1) return error.SpecStateDesync;

        const t_cfg = self.target.hdr.cfg;
        const D: usize = t_cfg.hidden_size;
        const eff_max_seq = @min(self.target.max_seq, self.mtp.max_seq);
        const is_stoch = (cfg.temp > 1.0e-5);
        const eff_temp: f32 = if (is_stoch) cfg.temp else 1.0;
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
            q35.SpeculativeSession.argmaxWithTop1Prob(init_logits, false).id
        else
            roster.sampleFromLogits(init_logits, &.{}, s_cfg, &rng);
        res.emitted = 1;
        if (q35.isStopToken(t_cfg, tok0)) {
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

        const max_m: usize = if (cfg.tree_branches >= 2) @min(cfg.tree_branches, q35.MAX_NODE_CHILDREN) else 1;
        const budget_cap: usize = if (cfg.tree_branches >= 2)
            @max(@as(usize, 2), @min(cfg.tree_budget, self.max_spec_b - 1))
        else
            @max(@as(usize, 1), @min(cfg.draft_k, self.max_spec_b - 1));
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
                tk: q35.SpeculativeSession.Top8,
                m_lim: usize,
                fork_p: f32,
                depth_cap: usize,
            ) void {
                if (@as(usize, parent_depth) >= depth_cap or tk.count == 0) return;
                const k_lim: usize = if (m_lim >= 2 and tk.probs[0] < fork_p) @min(m_lim, tk.count) else 1;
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

        // Pending `(tok, h)` pairs queued for MTP KV extend at the start of the next sweep
        var pend_toks: [q35.MAX_PREFILL_BATCH]u32 = undefined;
        const pend_h = try alloc.alloc(f32, q35.MAX_PREFILL_BATCH * D);
        defer alloc.free(pend_h);
        pend_toks[0] = tok0;
        @memcpy(pend_h[0..D], self.mtp.prev_h);
        var n_pend: usize = 1;

        var raw_toks: [q35.MAX_PREFILL_BATCH]u32 = undefined;
        var raw_parents: [q35.MAX_PREFILL_BATCH]u8 = undefined;
        var raw_is_top1: [q35.MAX_PREFILL_BATCH]bool = undefined;
        var verify_toks: [q35.MAX_PREFILL_BATCH]u32 = undefined;
        var cur_tok: u32 = tok0;

        while (res.emitted < max_tokens and self.target.cur_pos < eff_max_seq) {
            const pos0 = self.target.cur_pos;
            const rem_gen = max_tokens - res.emitted;
            const rem_ctx = eff_max_seq - pos0 - 1;
            const budget = @min(budget_cap, rem_ctx);

            if (budget < 1 or rem_gen == 1) {
                const t_v0 = roster.monotonicNs();
                const io0 = self.target.io_ns;
                const gpu0 = self.target.gpu_ns;
                const br0 = self.target.bytes_read;
                const h_one = try alloc.alloc(f32, D);
                defer alloc.free(h_one);
                const t_lg = try self.target.prefillTokensCaptureHidden(&[_]u32{cur_tok}, h_one, true);
                res.stats.sweeps += 1;
                res.stats.verify_ns += roster.monotonicNs() -| t_v0;
                res.stats.verify_io_ns += self.target.io_ns -| io0;
                res.stats.verify_gpu_ns += self.target.gpu_ns -| gpu0;
                res.stats.verify_bytes_read += self.target.bytes_read -| br0;

                // Keep MTP synced to `target.cur_pos - 1` (`prev_h = h_one`) for multi-turn chat!
                if (n_pend > 0) {
                    const t_d0 = roster.monotonicNs();
                    _ = try self.mtp.extend(pend_toks[0..n_pend], pend_h[0 .. n_pend * D], false);
                    res.stats.draft_ns += roster.monotonicNs() -| t_d0;
                    n_pend = 0;
                }
                @memcpy(self.mtp.prev_h, h_one);
                self.mtp.has_prev_h = true;

                const next_tok: u32 = if (!is_stoch)
                    q35.SpeculativeSession.argmaxWithTop1Prob(t_lg, false).id
                else
                    roster.sampleFromLogits(t_lg, &.{}, s_cfg, &rng);
                res.emitted += 1;
                res.stats.total_emitted += 1;
                if (q35.isStopToken(t_cfg, next_tok)) {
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
                pend_toks[0] = next_tok;
                @memcpy(pend_h[0..D], self.mtp.prev_h);
                n_pend = 1;
                continue;
            }

            // 1. Overlap Target's first 2 streamed NVMe layers while extending MTP KV & drafting the tree!
            self.target.startFirstLayerPrefetch();
            const t_d0 = roster.monotonicNs();

            const root_lg = try self.mtp.extend(pend_toks[0..n_pend], pend_h[0 .. n_pend * D], true);
            n_pend = 0;

            const max_depth_cap: usize = @max(@as(usize, 1), @min(cfg.draft_k, @min(budget, rem_gen)));
            raw_toks[0] = cur_tok;
            raw_parents[0] = 0xFF;
            raw_is_top1[0] = true;
            var n_nodes: usize = 1;

            var cand_pool: [1024]TreeCand = undefined;
            var cand_len: usize = 0;
            enqueueTop8(
                &cand_pool,
                &cand_len,
                0,
                0,
                1.0,
                q35.SpeculativeSession.top8SoftmaxProbs(root_lg, draft_temp),
                max_m,
                cfg.fork_prob,
                max_depth_cap,
            );

            var exp_slot: [q35.MAX_PREFILL_BATCH]u8 = @splat(0xFF);
            var exp_anc_mask: [q35.MAX_PREFILL_BATCH][4]u32 = @splat(.{ 0, 0, 0, 0 });
            var next_exp_slot: usize = 0;

            while (n_nodes < 1 + budget and cand_len > 0) {
                var w_u: [MAX_MTP_WAVE]usize = undefined;
                var w_c: [MAX_MTP_WAVE]TreeCand = undefined;
                var w_tok: [MAX_MTP_WAVE]u32 = undefined;
                var w_psl: [MAX_MTP_WAVE]u8 = undefined;
                var w_dep: [MAX_MTP_WAVE]u8 = undefined;
                var w_anc: [MAX_MTP_WAVE][4]u32 = undefined;
                var w_cnt: usize = 0;
                const wave_lim = @min(self.max_wave, self.max_spec_b - next_exp_slot);

                const c0 = popBest(&cand_pool, &cand_len);
                const node0: usize = n_nodes;
                raw_toks[node0] = c0.tok;
                raw_parents[node0] = c0.parent;
                raw_is_top1[node0] = c0.is_top1;
                n_nodes += 1;

                const rem0 = (1 + budget) - n_nodes;
                const exp0 = (rem0 > 0) and (wave_lim > 0) and (!q35.isStopToken(t_cfg, c0.tok)) and
                    (@as(usize, c0.depth) < max_depth_cap) and
                    (cand_len < rem0 or c0.cum_prob >= expand_min_p);

                if (exp0) {
                    const sl0 = next_exp_slot;
                    next_exp_slot += 1;
                    exp_slot[node0] = @intCast(sl0);
                    var m0: [4]u32 = if (c0.parent == 0) .{ 0, 0, 0, 0 } else exp_anc_mask[c0.parent];
                    q35.setAncBit(&m0, sl0);
                    exp_anc_mask[node0] = m0;

                    w_u[0] = node0;
                    w_c[0] = c0;
                    w_tok[0] = c0.tok;
                    w_psl[0] = if (c0.parent == 0) 0xFF else exp_slot[c0.parent];
                    w_dep[0] = c0.depth - 1;
                    w_anc[0] = m0;
                    w_cnt = 1;

                    const spine_reserve = max_depth_cap -| @as(usize, c0.depth);
                    while (w_cnt < wave_lim and n_nodes < 1 + budget and cand_len > 0) {
                        const bi = peekBestIdx(&cand_pool, cand_len);
                        const cn = cand_pool[bi];
                        const rem_after = (1 + budget) - (n_nodes + 1);
                        const can_exp = (rem_after > 0) and (!q35.isStopToken(t_cfg, cn.tok)) and
                            (@as(usize, cn.depth) < max_depth_cap) and
                            (cn.cum_prob >= expand_min_p or cn.cum_prob >= c0.cum_prob * 0.25);
                        const safe_budget = (rem_after >= spine_reserve) or (cn.cum_prob >= c0.cum_prob * 0.35);
                        if (!can_exp or !safe_budget) break;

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
                        var mw: [4]u32 = if (cn.parent == 0) .{ 0, 0, 0, 0 } else exp_anc_mask[cn.parent];
                        q35.setAncBit(&mw, slw);
                        exp_anc_mask[uw] = mw;

                        w_u[w_cnt] = uw;
                        w_c[w_cnt] = cn;
                        w_tok[w_cnt] = cn.tok;
                        w_psl[w_cnt] = if (cn.parent == 0) 0xFF else exp_slot[cn.parent];
                        w_dep[w_cnt] = cn.depth - 1;
                        w_anc[w_cnt] = mw;
                        w_cnt += 1;
                    }

                    const w_sums = try self.mtp.stepDraftWave(
                        w_tok[0..w_cnt],
                        w_psl[0..w_cnt],
                        pos0,
                        sl0,
                        w_dep[0..w_cnt],
                        w_anc[0..w_cnt],
                        draft_temp,
                    );
                    res.stats.draft_waves += 1;
                    for (0..w_cnt) |wi| {
                        enqueueTop8(
                            &cand_pool,
                            &cand_len,
                            @intCast(w_u[wi]),
                            w_c[wi].depth,
                            w_c[wi].cum_prob,
                            q35.SpeculativeSession.top8FromSummary(&w_sums[wi], draft_temp),
                            max_m,
                            cfg.fork_prob,
                            max_depth_cap,
                        );
                    }
                }
            }

            const tree = try q35.TreeSpec.buildFromParents(raw_toks[0..n_nodes], raw_parents[0..n_nodes], raw_is_top1[0..n_nodes], verify_toks[0..n_nodes]);
            res.stats.draft_ns += roster.monotonicNs() -| t_d0;
            res.stats.total_drafted += (n_nodes - 1);

            var child_toks: [q35.MAX_PREFILL_BATCH][q35.MAX_NODE_CHILDREN]u32 = @splat(@splat(0xFFFF_FFFF));
            var child_nodes: [q35.MAX_PREFILL_BATCH][q35.MAX_NODE_CHILDREN]u8 = @splat(@splat(0));
            var child_cnt: [q35.MAX_PREFILL_BATCH]u8 = @splat(0);
            for (1..n_nodes) |ci| {
                const p = tree.parent[ci];
                const cnt = child_cnt[p];
                if (cnt < q35.MAX_NODE_CHILDREN) {
                    child_toks[p][cnt] = verify_toks[ci];
                    child_nodes[p][cnt] = @intCast(ci);
                    child_cnt[p] = cnt + 1;
                }
            }

            // 2. Single NVMe Sweep Verification on Target (`target.x_norm[0..n_nodes]` holds exact post-final_norm hidden states!)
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

            // 3. Tree Descent Verification (100% Bit-Exact Greedy / Exact Maximal-Coupling Stochastic / Bounded-KL)
            var win_nodes: [q35.MAX_PREFILL_BATCH]u8 = undefined;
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
                        if (q35.isStopToken(t_cfg, acc_tok)) {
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
                        if (q35.isStopToken(t_cfg, next_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, next_tok)) aborted = true;
                        }
                        break;
                    }
                } else {
                    const sd = q35.SpeculativeSession.SupportDist.fromSummary(sm, cfg.temp, cfg.top_p, cfg.min_p);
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
                        if (q35.isStopToken(t_cfg, acc_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, acc_tok)) aborted = true;
                        }
                    } else {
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
                        var sampled: u32 = sd.ids[0];
                        if (rem_z > 1.0e-12) {
                            const ur = @as(f64, @floatCast(rng.nextF32())) * rem_z;
                            var csum: f64 = 0.0;
                            for (0..sd.count) |i| {
                                if ((is_ch_mask & (@as(u32, 1) << @as(u5, @intCast(i)))) != 0) continue;
                                sampled = sd.ids[i];
                                csum += sd.probs[i];
                                if (ur <= csum) break;
                            }
                        }
                        have_next = true;
                        next_tok = sampled;
                        res.emitted += 1;
                        res.stats.total_emitted += 1;
                        if (off_greedy and n_ch == 0) res.stats.alt_branch_rescued += 1;
                        if (q35.isStopToken(t_cfg, next_tok)) {
                            stop_hit = true;
                        } else if (on_token) |cb| {
                            if (!try cb(on_token_ctx, next_tok)) aborted = true;
                        }
                        break;
                    }
                }
            }

            // 4. Snapshot exact target post-final_norm hidden states for winning path BEFORE any scratch reuse!
            const t_h_all = self.target.lastNormHiddenSlice(n_nodes);
            const last_win_nd: usize = win_nodes[win_len - 1];
            @memcpy(self.mtp.prev_h, t_h_all[last_win_nd * D .. (last_win_nd + 1) * D]);
            self.mtp.has_prev_h = true;

            const rb0 = self.target.rollback_ns;
            try self.target.rollbackSpecVerifyPath(pos0, win_nodes[0..win_len]);
            res.stats.rollback_ns += self.target.rollback_ns -| rb0;

            const done_now = stop_hit or aborted or res.emitted >= max_tokens or self.target.cur_pos >= eff_max_seq or !have_next;
            if (done_now) {
                // Keep MTP cleanly synced at `target.cur_pos - 1` (`prev_h = h_{cur_pos - 1}`) for multi-turn chat!
                if (win_len > 1) {
                    const t_d1 = roster.monotonicNs();
                    for (0..win_len - 1) |j| {
                        const src_nd: usize = win_nodes[j];
                        pend_toks[j] = verify_toks[win_nodes[j + 1]];
                        @memcpy(pend_h[j * D .. (j + 1) * D], t_h_all[src_nd * D .. (src_nd + 1) * D]);
                    }
                    _ = try self.mtp.extend(pend_toks[0 .. win_len - 1], pend_h[0 .. (win_len - 1) * D], false);
                    res.stats.draft_ns += roster.monotonicNs() -| t_d1;
                }
                if (stop_hit) res.hit_eos = true;
                if (aborted) res.aborted = true;
                if (have_next and !stop_hit) res.last_pending_tok = next_tok;
                break;
            }

            // Queue all `win_len` pairs `(t_{pos0+1..pos0+win_len}, h_{pos0..pos0+win_len-1})` for overlapped MTP extend!
            for (0..win_len - 1) |j| {
                const src_nd: usize = win_nodes[j];
                pend_toks[j] = verify_toks[win_nodes[j + 1]];
                @memcpy(pend_h[j * D .. (j + 1) * D], t_h_all[src_nd * D .. (src_nd + 1) * D]);
            }
            pend_toks[win_len - 1] = next_tok;
            @memcpy(pend_h[(win_len - 1) * D .. win_len * D], t_h_all[last_win_nd * D .. (last_win_nd + 1) * D]);
            n_pend = win_len;
            cur_tok = next_tok;
        }

        return res;
    }
};

// ============================================================================
// Pure-CPU Reference Oracle & Apple Silicon Metal CPU-vs-GPU Parity Test
// ============================================================================

fn cpuRmsNorm(x: []const f32, w: []const f32, eps: f32, out: []f32) void {
    var sq: f64 = 0.0;
    for (x) |v| sq += @as(f64, v) * @as(f64, v);
    const inv: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps)));
    for (0..x.len) |i| out[i] = x[i] * inv * w[i];
}

fn cpuApplyRope(vec: []f32, rdim: usize, pos: usize, theta: f32) void {
    const half_r = rdim / 2;
    for (0..half_r) |i| {
        const exp_f: f64 = -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rdim));
        const inv_freq: f64 = std.math.pow(f64, @as(f64, theta), exp_f);
        const ang: f64 = @as(f64, @floatFromInt(pos)) * inv_freq;
        const cs: f32 = @floatCast(@cos(ang));
        const sn: f32 = @floatCast(@sin(ang));
        const a = vec[i];
        const b = vec[i + half_r];
        vec[i] = a * cs - b * sn;
        vec[i + half_r] = b * cs + a * sn;
    }
}

fn cpuMatVecDequant(
    alloc: std.mem.Allocator,
    codec: roster.MatrixCodec,
    rows: usize,
    cols: usize,
    data: []const u8,
    scales: []const u8,
    x: []const f32,
    out: []f32,
) !void {
    const row_d: usize = @intCast(try q35.matrixDataBytesU64(1, cols, codec));
    const row_s: usize = @intCast(try q35.matrixScaleBytesU64(1, cols, codec));
    const w_row = try alloc.alloc(f32, cols);
    defer alloc.free(w_row);
    for (0..rows) |r| {
        const sc_slice = if (row_s > 0) scales[r * row_s .. (r + 1) * row_s] else scales[0..0];
        try q35.dequantRowF32(codec, cols, data[r * row_d .. (r + 1) * row_d], sc_slice, w_row);
        var acc: f64 = 0.0;
        for (0..cols) |c| acc += @as(f64, w_row[c]) * @as(f64, x[c]);
        out[r] = @floatCast(acc);
    }
}

fn cpuMtpStep(
    alloc: std.mem.Allocator,
    cfg: q35.Qwen35Config,
    codecs: MtpCodecSpec,
    lay: MtpLayout,
    wbytes: []const u8,
    e_vec: []const f32,
    h_vec: []const f32,
    pos: usize,
    k_hist: []f32, // [max_seq, KV]
    v_hist: []f32, // [max_seq, KV]
    out_h: []f32,
) !void {
    const D: usize = cfg.hidden_size;
    const F: usize = cfg.intermediate_size;
    const Q: usize = @intCast(cfg.qDim());
    const QG: usize = @intCast(cfg.qGateDim());
    const KV: usize = @intCast(cfg.kvDim());
    const HD: usize = cfg.head_dim;

    const vecAt = struct {
        fn f(b: []const u8, off: u64, n: usize) []const f32 {
            const p: [*]const f32 = @ptrCast(@alignCast(b.ptr + @as(usize, @intCast(off))));
            return p[0..n];
        }
    }.f;

    const cat = try alloc.alloc(f32, 2 * D);
    defer alloc.free(cat);
    cpuRmsNorm(e_vec, vecAt(wbytes, lay.pre_fc_norm_emb_off, D), cfg.rms_norm_eps, cat[0..D]);
    cpuRmsNorm(h_vec, vecAt(wbytes, lay.pre_fc_norm_hid_off, D), cfg.rms_norm_eps, cat[D .. 2 * D]);

    const x = try alloc.alloc(f32, D);
    defer alloc.free(x);
    const fc_d = wbytes[@intCast(lay.fc.data_off) .. @intCast(lay.fc.data_off + lay.fc.data_len)];
    const fc_s = wbytes[@intCast(lay.fc.sc_off) .. @intCast(lay.fc.sc_off + lay.fc.sc_len)];
    try cpuMatVecDequant(alloc, codecs.fc, D, 2 * D, fc_d, fc_s, cat, x);

    const xn = try alloc.alloc(f32, D);
    defer alloc.free(xn);
    cpuRmsNorm(x, vecAt(wbytes, lay.in_norm_off, D), cfg.rms_norm_eps, xn);

    const qg = try alloc.alloc(f32, QG);
    defer alloc.free(qg);
    const k = try alloc.alloc(f32, KV);
    defer alloc.free(k);
    const v = try alloc.alloc(f32, KV);
    defer alloc.free(v);
    try cpuMatVecDequant(alloc, codecs.attn, QG, D, wbytes[@intCast(lay.q_proj.data_off) .. @intCast(lay.q_proj.data_off + lay.q_proj.data_len)], wbytes[@intCast(lay.q_proj.sc_off) .. @intCast(lay.q_proj.sc_off + lay.q_proj.sc_len)], xn, qg);
    try cpuMatVecDequant(alloc, codecs.attn, KV, D, wbytes[@intCast(lay.k_proj.data_off) .. @intCast(lay.k_proj.data_off + lay.k_proj.data_len)], wbytes[@intCast(lay.k_proj.sc_off) .. @intCast(lay.k_proj.sc_off + lay.k_proj.sc_len)], xn, k);
    try cpuMatVecDequant(alloc, codecs.attn, KV, D, wbytes[@intCast(lay.v_proj.data_off) .. @intCast(lay.v_proj.data_off + lay.v_proj.data_len)], wbytes[@intCast(lay.v_proj.sc_off) .. @intCast(lay.v_proj.sc_off + lay.v_proj.sc_len)], xn, v);

    const q_arr = try alloc.alloc(f32, Q);
    defer alloc.free(q_arr);
    const gate_arr = try alloc.alloc(f32, Q);
    defer alloc.free(gate_arr);
    const qnw = vecAt(wbytes, lay.q_norm_off, HD);
    const knw = vecAt(wbytes, lay.k_norm_off, HD);

    for (0..cfg.num_q_heads) |h| {
        const src_q = qg[h * 2 * HD .. h * 2 * HD + HD];
        const src_g = qg[h * 2 * HD + HD .. (h + 1) * 2 * HD];
        @memcpy(gate_arr[h * HD .. (h + 1) * HD], src_g);
        cpuRmsNorm(src_q, qnw, cfg.rms_norm_eps, q_arr[h * HD .. (h + 1) * HD]);
        cpuApplyRope(q_arr[h * HD .. (h + 1) * HD], cfg.rotary_dim, pos, cfg.rope_theta);
    }
    for (0..cfg.num_kv_heads) |kh| {
        const k_dst = k_hist[pos * KV + kh * HD .. pos * KV + (kh + 1) * HD];
        cpuRmsNorm(k[kh * HD .. (kh + 1) * HD], knw, cfg.rms_norm_eps, k_dst);
        cpuApplyRope(k_dst, cfg.rotary_dim, pos, cfg.rope_theta);
        @memcpy(v_hist[pos * KV + kh * HD .. pos * KV + (kh + 1) * HD], v[kh * HD .. (kh + 1) * HD]);
    }

    const aout = try alloc.alloc(f32, Q);
    defer alloc.free(aout);
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(HD)));
    const group_sz = cfg.num_q_heads / cfg.num_kv_heads;
    const scores = try alloc.alloc(f64, pos + 1);
    defer alloc.free(scores);

    for (0..cfg.num_q_heads) |h| {
        const kh = h / group_sz;
        const qh = q_arr[h * HD .. (h + 1) * HD];
        var mx: f64 = -std.math.inf(f64);
        for (0..pos + 1) |t| {
            var dot_v: f64 = 0.0;
            const kt = k_hist[t * KV + kh * HD .. t * KV + (kh + 1) * HD];
            for (0..HD) |j| dot_v += @as(f64, qh[j]) * @as(f64, kt[j]);
            scores[t] = dot_v * scale;
            if (scores[t] > mx) mx = scores[t];
        }
        var sum_e: f64 = 0.0;
        for (0..pos + 1) |t| {
            scores[t] = @exp(scores[t] - mx);
            sum_e += scores[t];
        }
        for (0..HD) |j| {
            var acc: f64 = 0.0;
            for (0..pos + 1) |t| {
                acc += (scores[t] / sum_e) * @as(f64, v_hist[t * KV + kh * HD + j]);
            }
            const gv = gate_arr[h * HD + j];
            const sig = 1.0 / (1.0 + @exp(-gv));
            aout[h * HD + j] = @as(f32, @floatCast(acc)) * sig;
        }
    }

    const delta = try alloc.alloc(f32, D);
    defer alloc.free(delta);
    try cpuMatVecDequant(alloc, codecs.attn, D, Q, wbytes[@intCast(lay.o_proj.data_off) .. @intCast(lay.o_proj.data_off + lay.o_proj.data_len)], wbytes[@intCast(lay.o_proj.sc_off) .. @intCast(lay.o_proj.sc_off + lay.o_proj.sc_len)], aout, delta);
    for (0..D) |i| x[i] += delta[i];

    cpuRmsNorm(x, vecAt(wbytes, lay.post_norm_off, D), cfg.rms_norm_eps, xn);
    const gate = try alloc.alloc(f32, F);
    defer alloc.free(gate);
    const up = try alloc.alloc(f32, F);
    defer alloc.free(up);
    const act = try alloc.alloc(f32, F);
    defer alloc.free(act);
    try cpuMatVecDequant(alloc, codecs.mlp, F, D, wbytes[@intCast(lay.gate_proj.data_off) .. @intCast(lay.gate_proj.data_off + lay.gate_proj.data_len)], wbytes[@intCast(lay.gate_proj.sc_off) .. @intCast(lay.gate_proj.sc_off + lay.gate_proj.sc_len)], xn, gate);
    try cpuMatVecDequant(alloc, codecs.mlp, F, D, wbytes[@intCast(lay.up_proj.data_off) .. @intCast(lay.up_proj.data_off + lay.up_proj.data_len)], wbytes[@intCast(lay.up_proj.sc_off) .. @intCast(lay.up_proj.sc_off + lay.up_proj.sc_len)], xn, up);
    for (0..F) |i| {
        const silu = gate[i] / (1.0 + @exp(-gate[i]));
        act[i] = silu * up[i];
    }
    try cpuMatVecDequant(alloc, codecs.mlp, D, F, wbytes[@intCast(lay.down_proj.data_off) .. @intCast(lay.down_proj.data_off + lay.down_proj.data_len)], wbytes[@intCast(lay.down_proj.sc_off) .. @intCast(lay.down_proj.sc_off + lay.down_proj.sc_len)], act, delta);
    for (0..D) |i| x[i] += delta[i];

    cpuRmsNorm(x, vecAt(wbytes, lay.final_norm_off, D), cfg.rms_norm_eps, out_h);
}

fn fillRandomMat(alloc: std.mem.Allocator, codec: roster.MatrixCodec, rows: usize, cols: usize, rng: std.Random, dst: []u8, ms: q35.MatSlice) !void {
    const row_buf = try alloc.alloc(f32, cols);
    defer alloc.free(row_buf);
    const d_sl = dst[@intCast(ms.data_off) .. @intCast(ms.data_off + ms.data_len)];
    const s_sl = dst[@intCast(ms.sc_off) .. @intCast(ms.sc_off + ms.sc_len)];
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cols)));
    for (0..rows) |r| {
        for (0..cols) |c| row_buf[c] = (rng.float(f32) * 2.0 - 1.0) * scale;
        roster.uploadQuantizedRow(codec, r, cols, row_buf, d_sl, s_sl);
    }
}

/// Synthetic End-to-End Apple Silicon Metal Parity Gate for Native MTP Self-Drafting:
///   1. Verifies `MtpHead.extend` (batch B=5) matches pure-CPU reference (`max_err < 5e-3`, `cos > 0.9999`)!
///   2. Verifies `MtpHead.stepDraftWave` (multi-branch tree wave W=3) matches independent CPU linear rollouts!
///   3. Verifies `MtpSpeculativeSession` greedy generation is 100% BIT-EXACT against dense Target decode!
pub fn runMtpMetalParityTest(alloc: std.mem.Allocator) !void {
    const cfg = q35.Qwen35Config{
        .hidden_size = 128,
        .intermediate_size = 256,
        .num_layers = 4,
        .vocab_size = 256,
        .num_q_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 64,
        .rotary_dim = 32,
        .gdn_num_k_heads = 2,
        .gdn_num_v_heads = 4,
        .gdn_head_k_dim = 32,
        .gdn_head_v_dim = 32,
        .gdn_conv_kernel = 4,
        .full_attn_mask = 0b1000, // 3 GDN + 1 Full Attn
    };
    const t_codecs = q35.CodecSpec{ .embed = .q4_had, .lm_head = .q4_had, .attn = .q4_had, .gdn_ab = .q8, .mlp = .q4_had };
    const m_codecs = MtpCodecSpec{ .fc = .q4_had, .attn = .q4_had, .mlp = .q4_had };

    const pid = std.c.getpid();
    const tgt_path = try std.fmt.allocPrint(alloc, "/tmp/janus_mtp_tgt_{d}.jns", .{pid});
    defer alloc.free(tgt_path);
    const mtp_path = try std.fmt.allocPrint(alloc, "/tmp/janus_mtp_head_{d}.jnsm", .{pid});
    defer alloc.free(mtp_path);
    const snap_path = try std.fmt.allocPrint(alloc, "/tmp/janus_mtp_snap_{d}.jnms", .{pid});
    defer alloc.free(snap_path);
    defer {
        for ([_][]const u8{ tgt_path, mtp_path, snap_path }) |p| {
            const pz = alloc.dupeSentinel(u8, p, 0) catch continue;
            defer alloc.free(pz);
            _ = std.c.unlink(pz.ptr);
        }
    }

    var prng = std.Random.DefaultPrng.init(0x2026_CAFE_0027);
    const rng = prng.random();

    // 1. Write synthetic target `.jns`
    {
        var hdr = try q35.Qwen35Header.buildLayout(cfg, t_codecs);
        const gl = try q35.GdnLayerLayout.compute(cfg, t_codecs);
        const al = try q35.AttnLayerLayout.compute(cfg, t_codecs);
        const file_buf = try alloc.alloc(u8, @intCast(hdr.total_file_bytes));
        defer alloc.free(file_buf);
        @memset(file_buf, 0);

        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const V: usize = cfg.vocab_size;
        const C: usize = @intCast(cfg.gdnConvDim());
        const VAL: usize = @intCast(cfg.gdnValDim());
        const VH: usize = cfg.gdn_num_v_heads;
        const VD: usize = cfg.gdn_head_v_dim;
        const Q: usize = @intCast(cfg.qDim());
        const QG: usize = @intCast(cfg.qGateDim());
        const KV: usize = @intCast(cfg.kvDim());
        const HD: usize = cfg.head_dim;

        const fillVec = struct {
            fn f(buf: []u8, off: u64, n: usize, r: std.Random, base: f32, amp: f32) void {
                const p: [*]f32 = @ptrCast(@alignCast(buf.ptr + @as(usize, @intCast(off))));
                for (0..n) |i| p[i] = base + (r.float(f32) * 2.0 - 1.0) * amp;
            }
        }.f;

        try fillRandomMat(alloc, t_codecs.embed, V, D, rng, file_buf, hdr.embed);
        fillVec(file_buf, hdr.final_norm_off, D, rng, 1.0, 0.1);
        try fillRandomMat(alloc, t_codecs.lm_head, V, D, rng, file_buf, hdr.lm_head);
        hdr.setPackedBit(0);
        hdr.setPackedBit(1);
        hdr.setPackedBit(2);

        for (0..cfg.num_layers) |l| {
            const lb = file_buf[@intCast(hdr.layer_offsets[l]) .. @intCast(hdr.layer_offsets[l] + hdr.layerBytes(l))];
            if (cfg.isFullAttn(l)) {
                fillVec(lb, al.in_norm_off, D, rng, 1.0, 0.1);
                fillVec(lb, al.post_norm_off, D, rng, 1.0, 0.1);
                fillVec(lb, al.q_norm_off, HD, rng, 1.0, 0.1);
                fillVec(lb, al.k_norm_off, HD, rng, 1.0, 0.1);
                try fillRandomMat(alloc, t_codecs.attn, QG, D, rng, lb, al.q_proj);
                try fillRandomMat(alloc, t_codecs.attn, KV, D, rng, lb, al.k_proj);
                try fillRandomMat(alloc, t_codecs.attn, KV, D, rng, lb, al.v_proj);
                try fillRandomMat(alloc, t_codecs.attn, D, Q, rng, lb, al.o_proj);
                try fillRandomMat(alloc, t_codecs.mlp, F, D, rng, lb, al.gate_proj);
                try fillRandomMat(alloc, t_codecs.mlp, F, D, rng, lb, al.up_proj);
                try fillRandomMat(alloc, t_codecs.mlp, D, F, rng, lb, al.down_proj);
                for (0..11) |s| hdr.setPackedBit(16 + l * 14 + s);
            } else {
                fillVec(lb, gl.in_norm_off, D, rng, 1.0, 0.1);
                fillVec(lb, gl.post_norm_off, D, rng, 1.0, 0.1);
                fillVec(lb, gl.conv_w_off, C * 4, rng, 0.0, 0.2);
                fillVec(lb, gl.a_log_off, VH, rng, -2.0, 0.3);
                fillVec(lb, gl.dt_bias_off, VH, rng, 0.0, 0.2);
                fillVec(lb, gl.gdn_norm_off, VD, rng, 1.0, 0.1);
                try fillRandomMat(alloc, t_codecs.attn, C, D, rng, lb, gl.in_proj_qkv);
                try fillRandomMat(alloc, t_codecs.attn, VAL, D, rng, lb, gl.in_proj_z);
                try fillRandomMat(alloc, t_codecs.gdn_ab, VH, D, rng, lb, gl.in_proj_a);
                try fillRandomMat(alloc, t_codecs.gdn_ab, VH, D, rng, lb, gl.in_proj_b);
                try fillRandomMat(alloc, t_codecs.attn, D, VAL, rng, lb, gl.out_proj);
                try fillRandomMat(alloc, t_codecs.mlp, F, D, rng, lb, gl.gate_proj);
                try fillRandomMat(alloc, t_codecs.mlp, F, D, rng, lb, gl.up_proj);
                try fillRandomMat(alloc, t_codecs.mlp, D, F, rng, lb, gl.down_proj);
                for (0..14) |s| hdr.setPackedBit(16 + l * 14 + s);
            }
        }
        hdr.encode(file_buf[0..q35.HEADER_SIZE]);
        const pz = try alloc.dupeSentinel(u8, tgt_path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.FileCreateFailed;
        defer _ = std.c.close(fd);
        try q35.pwriteExact(fd, file_buf, 0);
    }

    // 2. Write synthetic MTP `.jnsm`
    const mtp_lay = try MtpLayout.compute(cfg, m_codecs);
    const mtp_payload = try alloc.alloc(u8, @intCast(mtp_lay.total_bytes));
    defer alloc.free(mtp_payload);
    @memset(mtp_payload, 0);
    {
        var mhdr = try MtpHeader.buildLayout(cfg, m_codecs);
        const D: usize = cfg.hidden_size;
        const F: usize = cfg.intermediate_size;
        const Q: usize = @intCast(cfg.qDim());
        const QG: usize = @intCast(cfg.qGateDim());
        const KV: usize = @intCast(cfg.kvDim());
        const HD: usize = cfg.head_dim;

        const fillVec = struct {
            fn f(buf: []u8, off: u64, n: usize, r: std.Random, base: f32, amp: f32) void {
                const p: [*]f32 = @ptrCast(@alignCast(buf.ptr + @as(usize, @intCast(off))));
                for (0..n) |i| p[i] = base + (r.float(f32) * 2.0 - 1.0) * amp;
            }
        }.f;

        fillVec(mtp_payload, mtp_lay.pre_fc_norm_emb_off, D, rng, 0.7, 0.15);
        fillVec(mtp_payload, mtp_lay.pre_fc_norm_hid_off, D, rng, 0.9, 0.15);
        fillVec(mtp_payload, mtp_lay.in_norm_off, D, rng, 1.0, 0.1);
        fillVec(mtp_payload, mtp_lay.post_norm_off, D, rng, 1.0, 0.1);
        fillVec(mtp_payload, mtp_lay.q_norm_off, HD, rng, 1.0, 0.1);
        fillVec(mtp_payload, mtp_lay.k_norm_off, HD, rng, 1.0, 0.1);
        fillVec(mtp_payload, mtp_lay.final_norm_off, D, rng, 1.1, 0.1);
        try fillRandomMat(alloc, m_codecs.fc, D, 2 * D, rng, mtp_payload, mtp_lay.fc);
        try fillRandomMat(alloc, m_codecs.attn, QG, D, rng, mtp_payload, mtp_lay.q_proj);
        try fillRandomMat(alloc, m_codecs.attn, KV, D, rng, mtp_payload, mtp_lay.k_proj);
        try fillRandomMat(alloc, m_codecs.attn, KV, D, rng, mtp_payload, mtp_lay.v_proj);
        try fillRandomMat(alloc, m_codecs.attn, D, Q, rng, mtp_payload, mtp_lay.o_proj);
        try fillRandomMat(alloc, m_codecs.mlp, F, D, rng, mtp_payload, mtp_lay.gate_proj);
        try fillRandomMat(alloc, m_codecs.mlp, F, D, rng, mtp_payload, mtp_lay.up_proj);
        try fillRandomMat(alloc, m_codecs.mlp, D, F, rng, mtp_payload, mtp_lay.down_proj);
        mhdr.packed_mask = MTP_COMPLETE_MASK;

        var hdr_raw: [MTP_HEADER_SIZE]u8 = undefined;
        mhdr.encode(&hdr_raw);
        const pz = try alloc.dupeSentinel(u8, mtp_path, 0);
        defer alloc.free(pz);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        if (fd < 0) return error.FileCreateFailed;
        defer _ = std.c.close(fd);
        try q35.pwriteExact(fd, &hdr_raw, 0);
        try q35.pwriteExact(fd, mtp_payload, MTP_HEADER_SIZE);
    }

    // 3. Open Metal Target + MTP Head and compare against CPU oracle!
    var eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, tgt_path, 256, 128, .{ .max_batch = 64 });
    defer eng.deinit();
    var mtp = try MtpHead.open(alloc, &eng, mtp_path, 32);
    defer mtp.deinit();
    var sess = try MtpSpeculativeSession.init(&eng, &mtp, 32, 8);

    const D: usize = cfg.hidden_size;
    const KV: usize = @intCast(cfg.kvDim());
    const toks = [_]u32{ 11, 27, 42, 7, 99 };
    const h_in = try alloc.alloc(f32, toks.len * D);
    defer alloc.free(h_in);
    for (h_in) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.6;

    const gpu_lg = try mtp.extend(&toks, h_in, true);
    _ = gpu_lg;

    // Pure-CPU step-by-step rollout for exact same 5 tokens
    const k_hist = try alloc.alloc(f32, 128 * KV);
    defer alloc.free(k_hist);
    const v_hist = try alloc.alloc(f32, 128 * KV);
    defer alloc.free(v_hist);
    @memset(k_hist, 0.0);
    @memset(v_hist, 0.0);
    const e_tmp = try alloc.alloc(f32, D);
    defer alloc.free(e_tmp);
    const cpu_h = try alloc.alloc(f32, D);
    defer alloc.free(cpu_h);

    for (toks, 0..) |tk, p| {
        try eng.loadEmbedToken(tk, e_tmp);
        try cpuMtpStep(alloc, cfg, m_codecs, mtp_lay, mtp_payload, e_tmp, h_in[p * D .. (p + 1) * D], p, k_hist, v_hist, cpu_h);
    }

    var max_err: f32 = 0.0;
    var dot_v: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..D) |i| {
        const err = @abs(mtp.root_h[i] - cpu_h[i]);
        if (err > max_err) max_err = err;
        dot_v += @as(f64, mtp.root_h[i]) * @as(f64, cpu_h[i]);
        na += @as(f64, mtp.root_h[i]) * @as(f64, mtp.root_h[i]);
        nb += @as(f64, cpu_h[i]) * @as(f64, cpu_h[i]);
    }
    const cos_ext = dot_v / (@sqrt(na) * @sqrt(nb));
    if (max_err > 5.0e-3 or cos_ext < 0.9999) {
        errPrint("  [FAIL] MTP extend CPU-vs-GPU parity: max_err={d:.6}, cos={d:.6}\n", .{ max_err, cos_ext });
        return error.MtpParityFailed;
    }

    // 4. Verify batched tree wave (`W = 3` branches sharing prefix `[0..5)`) matches independent CPU steps!
    const w_toks = [_]u32{ 5, 19, 88 };
    const w_psl = [_]u8{ 0xFF, 0xFF, 0xFF };
    const w_dep = [_]u8{ 0, 0, 0 };
    var w_anc: [3][4]u32 = @splat(.{ 0, 0, 0, 0 });
    for (0..3) |w| q35.setAncBit(&w_anc[w], w);
    const w_sums = try mtp.stepDraftWave(&w_toks, &w_psl, 5, 0, &w_dep, &w_anc, 1.0);
    _ = w_sums;

    var wave_max_err: f32 = 0.0;
    for (0..3) |w| {
        try eng.loadEmbedToken(w_toks[w], e_tmp);
        try cpuMtpStep(alloc, cfg, m_codecs, mtp_lay, mtp_payload, e_tmp, cpu_h, 5, k_hist, v_hist, h_in[0..D]);
        const gpu_wh = mtp.tree_h_pool[w * D .. (w + 1) * D];
        for (0..D) |i| {
            const err = @abs(gpu_wh[i] - h_in[i]);
            if (err > wave_max_err) wave_max_err = err;
        }
    }
    if (wave_max_err > 5.0e-3) {
        errPrint("  [FAIL] MTP tree wave CPU-vs-GPU parity: max_err={d:.6}\n", .{wave_max_err});
        return error.MtpParityFailed;
    }

    // 5. Verify MTP prefix snapshot save/load roundtrip + 100% bit-exact greedy parity vs Dense!
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    sess.resetState();
    _ = try sess.prefill(alloc, prompt[0..4], false);
    const sv = try mtp.savePrefixState(snap_path, prompt[0..4]);
    if (!sv.hit) return error.MtpSnapFailed;
    mtp.resetState();
    const ld = try mtp.loadPrefixState(snap_path, prompt[0..4]);
    if (!ld.hit or mtp.cur_pos != 3 or !mtp.has_prev_h) return error.MtpSnapFailed;

    const spec_lg0 = try sess.prefill(alloc, prompt[4..8], true);
    var spec_out: [24]u32 = undefined;
    var spec_len: usize = 0;
    const RecCtx = struct {
        out: *[24]u32,
        len: *usize,
        fn cb(raw: ?*anyopaque, tok: u32) anyerror!bool {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.out[self.len.*] = tok;
            self.len.* += 1;
            return true;
        }
    };
    var rctx = RecCtx{ .out = &spec_out, .len = &spec_len };
    const sr = try sess.generateFromLogits(alloc, spec_lg0, 20, .{
        .draft_k = 8,
        .tree_branches = 4,
        .fork_prob = 0.90,
        .tree_budget = 20,
        .temp = 0.0,
    }, &rctx, RecCtx.cb);

    eng.resetState();
    var dense_lg = try eng.prefillTokens(&prompt, true);
    for (0..spec_len) |i| {
        const want = roster.argmaxSlice(dense_lg);
        if (spec_out[i] != want) {
            errPrint("  [FAIL] MTP greedy parity mismatch at step {d}: spec={d} dense={d}\n", .{ i, spec_out[i], want });
            return error.MtpParityFailed;
        }
        if (i + 1 < spec_len) dense_lg = try eng.stepToken(want);
    }

    // 6. Verify Hybrid Dual-Stage (MTP depth-1/2 anchor + external drafter deep tree) 100% bit-exact greedy parity!
    var draft_eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, tgt_path, 256, 128, .{ .max_batch = 32 });
    defer draft_eng.deinit();
    var hyb = try q35.SpeculativeSession.init(&eng, &draft_eng, 32);
    hyb.attachMtpAnchor(mtp.asAnchor());
    hyb.resetState();
    const hyb_lg0 = try hyb.prefill(&prompt, true);
    var hyb_out: [24]u32 = undefined;
    var hyb_len: usize = 0;
    var hctx = RecCtx{ .out = &hyb_out, .len = &hyb_len };
    const hsr = try hyb.generateFromLogits(alloc, hyb_lg0, 20, .{
        .draft_k = 8,
        .tree_branches = 4,
        .fork_prob = 0.85,
        .tree_budget = 20,
        .temp = 0.0,
    }, &hctx, RecCtx.cb);
    if (hyb_len != spec_len or !std.mem.eql(u32, hyb_out[0..hyb_len], spec_out[0..spec_len])) {
        errPrint("  [FAIL] Hybrid MTP+Drafter greedy parity mismatch!\n", .{});
        return error.MtpParityFailed;
    }

    errPrint(
        "[PASS] MTP Metal Parity: extend max_err={d:.6} (cos={d:.6}), wave(W=3) max_err={d:.6}, snap={d}B, greedy={d}/{d} BIT-EXACT (mtp_sw={d}, hyb_sw={d})\n",
        .{ max_err, cos_ext, wave_max_err, sv.bytes, spec_len, spec_len, sr.stats.sweeps, hsr.stats.sweeps },
    );
}
