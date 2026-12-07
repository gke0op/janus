// ============================================================================
// JANUS // src/tests.zig
//
// Pure-CPU CI unit test suite covering:
//   - Quantization & unpacking (BF16, Q8, Q4_HAD, Q3_HAD, Q2_HAD, FWHT-64)
//   - Heavy-Light DFS TreeSpec (640 random + adversarial trees, <= 6 stack slots)
//     and induced-subforest WaveGdnPlan invariants
//   - Hybrid KV-cache + Gated DeltaNet recurrent state sizing & bounds
//   - Streaming .jns container layout, 8 GB memory-budget & header tamper rejection
//   - ByteLevel BPE tokenizer, Safetensors reader, HTTP/SSE parser, and telemetry
// ============================================================================

const std = @import("std");
const codec = @import("codec.zig");
const tree_spec = @import("tree_spec.zig");
const tokenizer = @import("tokenizer.zig");
const safetensors = @import("safetensors.zig");
const http_sse = @import("http_sse.zig");
const telemetry = @import("telemetry.zig");
const engine = @import("engine.zig");
const mtp = @import("mtp.zig");

test "quantization pack/unpack roundtrips and FWHT-64 involution" {
    const alloc = std.testing.allocator;
    const cols: usize = 128;
    const rows: usize = 4;

    var src: [rows * cols]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x2026_0027);
    const rng = prng.random();
    for (&src) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;

    // 1. FWHT-64 is its own exact inverse (H * H = I).
    var had_buf: [cols]f32 = undefined;
    @memcpy(&had_buf, src[0..cols]);
    codec.fwhtInPlace(64, had_buf[0..64]);
    codec.fwhtInPlace(64, had_buf[64..128]);
    codec.fwhtInPlace(64, had_buf[0..64]);
    codec.fwhtInPlace(64, had_buf[64..128]);
    for (0..cols) |i| {
        try std.testing.expectApproxEqAbs(src[i], had_buf[i], 1.0e-5);
    }

    // 2. Quantize & dequantize every supported codec and check cosine fidelity.
    const cases = [_]struct { c: codec.MatrixCodec, min_cos: f64 }{
        .{ .c = .bf16, .min_cos = 0.9999 },
        .{ .c = .q8, .min_cos = 0.9995 },
        .{ .c = .q4_had, .min_cos = 0.990 },
        .{ .c = .q3_had, .min_cos = 0.970 },
        .{ .c = .q2_had, .min_cos = 0.910 },
    };

    var row_in: [cols]f32 = undefined;
    var row_out: [cols]f32 = undefined;
    for (cases) |tc| {
        const d_bytes: usize = @intCast(try engine.matrixDataBytesU64(1, cols, tc.c));
        const s_bytes: usize = @intCast(try engine.matrixScaleBytesU64(1, cols, tc.c));
        const d_buf = try alloc.alignedAlloc(u8, .@"4", d_bytes);
        defer alloc.free(d_buf);
        const s_buf = try alloc.alignedAlloc(u8, .@"4", @max(s_bytes, 4));
        defer alloc.free(s_buf);

        for (0..rows) |r| {
            @memcpy(&row_in, src[r * cols .. (r + 1) * cols]);
            codec.uploadQuantizedRow(tc.c, 0, cols, row_in[0..], d_buf, s_buf[0..s_bytes]);
            try engine.dequantRowF32(tc.c, cols, d_buf, s_buf[0..s_bytes], row_out[0..]);

            var dot_v: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..cols) |j| {
                const a: f64 = src[r * cols + j];
                const b: f64 = row_out[j];
                dot_v += a * b;
                na += a * a;
                nb += b * b;
            }
            const cos = dot_v / (@sqrt(na) * @sqrt(nb));
            try std.testing.expect(cos >= tc.min_cos);
        }
    }
}

test "27B streaming container layout, KV/GDN state bounds, and 8 GB budget invariants" {
    const cfg = engine.Qwen35Config{}; // 64L = 48 GDN + 16 Full Attn, D=5120, F=17408, V=248320
    try cfg.validate();
    try std.testing.expectEqual(@as(usize, 48), cfg.numGdnLayers());
    try std.testing.expectEqual(@as(usize, 16), cfg.numAttnLayers());

    const codecs = try engine.CodecSpec.fromPreset("q2_attn_q3");
    const hdr = try engine.Qwen35Header.buildLayout(cfg, codecs);

    // 1. Packed 27B file size (~9.44 GiB at ~2.92 bpw) and single-layer footprint (<160 MiB).
    const file_gib = @as(f64, @floatFromInt(hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
    try std.testing.expect(file_gib > 8.5 and file_gib < 10.5);
    const bpw = hdr.effectiveBpw();
    try std.testing.expect(bpw > 2.5 and bpw < 3.2);
    try std.testing.expect(hdr.maxLayerBytes() < 160 * 1024 * 1024);

    // 2. Monotonic 4 KiB-aligned layer offsets with zero overlap.
    for (0..cfg.num_layers) |l| {
        try std.testing.expectEqual(@as(u64, 0), hdr.layer_offsets[l] % engine.ALIGN_BYTES);
        const end_l = hdr.layer_offsets[l] + hdr.layerBytes(l);
        if (l + 1 < cfg.num_layers) {
            try std.testing.expect(end_l <= hdr.layer_offsets[l + 1]);
        } else {
            try std.testing.expect(end_l <= hdr.total_file_bytes);
        }
    }

    // 3. Verify 2-slot ping-pong staging + 48L GDN recurrent state + 16L FP16 KV cache (ctx=2048)
    //    + 6-slot Heavy-Light DFS GDN stack all fit well inside a 2.8 GiB 8-GB-Mac GPU budget.
    const ping_pong_bytes: u64 = 2 * hdr.maxLayerBytes();
    const gdn_state_bytes: u64 = @as(u64, cfg.numGdnLayers()) * cfg.gdn_num_v_heads * cfg.gdn_head_k_dim * cfg.gdn_head_v_dim * 4;
    const gdn_stack_bytes: u64 = @as(u64, tree_spec.GDN_TREE_STACK_SLOTS) * cfg.gdn_num_v_heads * cfg.gdn_head_k_dim * cfg.gdn_head_v_dim * 4;
    const max_seq: u64 = 2048;
    const kv_cache_bytes: u64 = @as(u64, cfg.numAttnLayers()) * 2 * max_seq * cfg.kvDim() * 2; // FP16 K+V
    const core_bytes = ping_pong_bytes + gdn_state_bytes + gdn_stack_bytes + kv_cache_bytes;
    const core_mib = @as(f64, @floatFromInt(core_bytes)) / (1024.0 * 1024.0);
    try std.testing.expect(core_mib < 600.0); // ~430 MiB before lm_head + resident layers!

    // 4. Header encode/decode roundtrip & tamper rejection.
    var raw: [engine.HEADER_SIZE]u8 = undefined;
    hdr.encode(&raw);
    const dec = try engine.Qwen35Header.decode(&raw);
    try std.testing.expectEqual(hdr.total_file_bytes, dec.total_file_bytes);
    try std.testing.expectEqual(hdr.gdn_layer_bytes, dec.gdn_layer_bytes);
    try std.testing.expectEqual(hdr.attn_layer_bytes, dec.attn_layer_bytes);

    // Flip magic -> must fail.
    var bad_magic = raw;
    bad_magic[0] ^= 0xFF;
    try std.testing.expectError(error.InvalidPackMagic, engine.Qwen35Header.decode(&bad_magic));

    // Tamper layer offset -> must fail layout verification.
    var bad_layout = raw;
    bad_layout[168] ^= 0x10;
    try std.testing.expectError(error.InvalidPackLayout, engine.Qwen35Header.decode(&bad_layout));
}

test "JNMT0001 MTP header layout, 8 GB budget invariants, and tamper rejection" {
    const cfg = engine.Qwen35Config{}; // 27B D=5120, F=17408, Q=6144, KV=1024
    const codecs = try mtp.MtpCodecSpec.fromPreset("q4_had");
    var hdr = try mtp.MtpHeader.buildLayout(cfg, codecs);
    hdr.packed_mask = mtp.MTP_COMPLETE_MASK;
    try std.testing.expect(hdr.isComplete());
    try std.testing.expectEqual(@as(usize, 15), hdr.packedCount());

    // 424.7M MTP params at Q4_HAD -> ~228 MiB payload (~4.50 bpw), fitting easily inside 8 GB budget!
    const mib = @as(f64, @floatFromInt(hdr.total_file_bytes)) / (1024.0 * 1024.0);
    try std.testing.expect(mib > 215.0 and mib < 245.0);
    const bpw = hdr.effectiveBpw();
    try std.testing.expect(bpw > 4.35 and bpw < 4.65);

    // 1-layer FP16 KV cache (ctx=2048) is only 8.0 MiB!
    const kv_mib = @as(f64, @floatFromInt(@as(u64, 2) * 2048 * cfg.kvDim() * 2)) / (1024.0 * 1024.0);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), kv_mib, 0.01);

    // Header roundtrip & tamper rejection.
    var raw: [mtp.MTP_HEADER_SIZE]u8 = undefined;
    hdr.encode(&raw);
    const dec = try mtp.MtpHeader.decode(&raw);
    try std.testing.expectEqual(hdr.payload_bytes, dec.payload_bytes);
    try std.testing.expectEqual(hdr.total_file_bytes, dec.total_file_bytes);
    try std.testing.expectEqual(hdr.packed_mask, dec.packed_mask);

    var bad_magic = raw;
    bad_magic[0] ^= 0xFF;
    try std.testing.expectError(error.InvalidMtpMagic, mtp.MtpHeader.decode(&bad_magic));

    var bad_layout = raw;
    bad_layout[60] ^= 0x10; // tamper payload_bytes
    try std.testing.expectError(error.InvalidMtpLayout, mtp.MtpHeader.decode(&bad_layout));
}

test "import module unit tests" {
    _ = tree_spec;
    _ = codec;
    _ = tokenizer;
    _ = safetensors;
    _ = http_sse;
    _ = telemetry;
    _ = mtp;
}
