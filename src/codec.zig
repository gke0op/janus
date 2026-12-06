// ============================================================================
// JANUS // src/codec.zig
//
// Standalone quantization codecs (BF16 / Q8 / Q4_HAD / Q3_HAD / Q2_HAD +
// Block-64 Walsh-Hadamard transform), token sampler (greedy / min-p / top-p /
// repetition penalty), lossless speculative verification helper, and timer.
// ============================================================================

const std = @import("std");
const st = @import("safetensors.zig");

/// On-disk `.jns` (`JNSQ0001`) matrix codec tags (`0, 1, 5, 7, 8`).
pub const MatrixCodec = enum(u8) {
    bf16 = 0,
    q8 = 1,
    q4_had = 5,
    q3_had = 7,
    q2_had = 8,

    pub fn name(self: MatrixCodec) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .q8 => "q8",
            .q4_had => "q4_had",
            .q3_had => "q3_had",
            .q2_had => "q2_had",
        };
    }

    pub fn fromStr(s: []const u8) !MatrixCodec {
        if (std.mem.eql(u8, s, "bf16")) return .bf16;
        if (std.mem.eql(u8, s, "q8") or std.mem.eql(u8, s, "q8_0")) return .q8;
        if (std.mem.eql(u8, s, "q4_had") or std.mem.eql(u8, s, "q4")) return .q4_had;
        if (std.mem.eql(u8, s, "q3_had") or std.mem.eql(u8, s, "q3")) return .q3_had;
        if (std.mem.eql(u8, s, "q2_had") or std.mem.eql(u8, s, "q2")) return .q2_had;
        return error.InvalidCodec;
    }

    pub fn usesHadamard(self: MatrixCodec) bool {
        return self == .q4_had or self == .q3_had or self == .q2_had;
    }

    pub fn bpw(self: MatrixCodec) f64 {
        return switch (self) {
            .bf16 => 16.0,
            .q8 => 8.5,
            .q4_had => 4.5,
            .q3_had => 3.5,
            .q2_had => 2.5,
        };
    }
};

/// `N` MUST be a power of two (`32` or `64`). Self-inverse (`fwht(fwht(x)) == x`) and
/// preserves exact Euclidean norm (`||fwht(x)||_2 == ||x||_2`) while dispersing isolated
/// outlier channels uniformly across all `N` coordinates for near-Gaussian quantization.
pub fn fwhtInPlace(comptime N: usize, x: *[N]f32) void {
    comptime {
        if (N == 0 or (N & (N - 1)) != 0) @compileError("FWHT block size must be a power of 2");
    }
    var h: usize = 1;
    while (h < N) : (h <<= 1) {
        var i: usize = 0;
        while (i < N) : (i += h * 2) {
            for (0..h) |j| {
                const u = x[i + j];
                const v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    const inv_sqrt: f32 = comptime (1.0 / @sqrt(@as(f32, @floatFromInt(N))));
    for (x) |*v| v.* *= inv_sqrt;
}

/// Packs 32 unsigned 3-bit values (`u3 in [0..6]`, representing signed `[-3..3] + 3`) into 3 `u32` words.
pub fn packQ3Group(q: *const [32]u8) [3]u32 {
    var w0: u32 = 0;
    var w1: u32 = 0;
    var w2: u32 = 0;
    for (0..10) |k| {
        const sh: u5 = @intCast(k * 3);
        w0 |= (@as(u32, q[k] & 7) << sh);
        w1 |= (@as(u32, q[10 + k] & 7) << sh);
        w2 |= (@as(u32, q[20 + k] & 7) << sh);
    }
    const e30: u32 = q[30] & 7;
    const e31: u32 = q[31] & 7;
    w0 |= (e30 & 3) << 30;
    w1 |= ((e30 >> 2) & 1) << 30;
    w1 |= (e31 & 1) << 31;
    w2 |= ((e31 >> 1) & 3) << 30;
    return .{ w0, w1, w2 };
}

pub fn unpackQ3Group(w: [3]u32) [32]u8 {
    var q: [32]u8 = undefined;
    for (0..10) |k| {
        const sh: u5 = @intCast(k * 3);
        q[k] = @intCast((w[0] >> sh) & 7);
        q[10 + k] = @intCast((w[1] >> sh) & 7);
        q[20 + k] = @intCast((w[2] >> sh) & 7);
    }
    q[30] = @intCast(((w[0] >> 30) & 3) | (((w[1] >> 30) & 1) << 2));
    q[31] = @intCast(((w[1] >> 31) & 1) | (((w[2] >> 30) & 3) << 1));
    return q;
}

/// Packs 32 unsigned 2-bit values (`u2 in [0..3]`, representing half-integer `{-3, -1, +1, +3} * half_scale`) into 2 `u32` words.
pub fn packQ2Group(q: *const [32]u8) [2]u32 {
    var w0: u32 = 0;
    var w1: u32 = 0;
    for (0..16) |k| {
        const sh: u5 = @intCast(k * 2);
        w0 |= (@as(u32, q[k] & 3) << sh);
        w1 |= (@as(u32, q[16 + k] & 3) << sh);
    }
    return .{ w0, w1 };
}

pub fn unpackQ2Group(w: [2]u32) [32]u8 {
    var q: [32]u8 = undefined;
    for (0..16) |k| {
        const sh: u5 = @intCast(k * 2);
        q[k] = @intCast((w[0] >> sh) & 3);
        q[16 + k] = @intCast((w[1] >> sh) & 3);
    }
    return q;
}

fn findOptimalQ2HalfScale(vals: *const [32]f32, amax: f32) f32 {
    if (amax <= 0.0) return 0.0;
    const V8 = @Vector(8, f32);
    const v0: V8 = vals[0..8].*;
    const v1: V8 = vals[8..16].*;
    const v2: V8 = vals[16..24].*;
    const v3: V8 = vals[24..32].*;
    const z8: V8 = @splat(0.0);
    const t8: V8 = @splat(3.0);
    const two8: V8 = @splat(2.0);

    const alphas = [_]f32{ 1.00, 0.84, 0.70, 0.58, 0.48, 0.40 };
    var best_hs: f32 = amax / 3.0;
    var best_mse: f32 = std.math.inf(f32);
    inline for (alphas) |a| {
        const hs: f32 = (amax * a) / 3.0;
        if (hs > 0.0) {
            const inv_step: V8 = @splat(1.0 / (2.0 * hs));
            const hs_v: V8 = @splat(hs);
            const q0 = @min(@max(@floor(v0 * inv_step + two8), z8), t8);
            const q1 = @min(@max(@floor(v1 * inv_step + two8), z8), t8);
            const q2 = @min(@max(@floor(v2 * inv_step + two8), z8), t8);
            const q3 = @min(@max(@floor(v3 * inv_step + two8), z8), t8);
            const e0 = v0 - (two8 * q0 - t8) * hs_v;
            const e1 = v1 - (two8 * q1 - t8) * hs_v;
            const e2 = v2 - (two8 * q2 - t8) * hs_v;
            const e3 = v3 - (two8 * q3 - t8) * hs_v;
            const mse: f32 = @reduce(.Add, e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
            if (mse < best_mse) {
                best_mse = mse;
                best_hs = hs;
            }
        }
    }
    return best_hs;
}

fn findOptimalAlpha(vals: *const [32]f32, amax: f32, qmax: f32) f32 {
    if (amax <= 0.0) return 1.0;
    const V8 = @Vector(8, f32);
    const v0: V8 = vals[0..8].*;
    const v1: V8 = vals[8..16].*;
    const v2: V8 = vals[16..24].*;
    const v3: V8 = vals[24..32].*;
    const lo8: V8 = @splat(-qmax);
    const hi8: V8 = @splat(qmax);

    const alphas = [_]f32{ 1.00, 0.94, 0.88, 0.82, 0.76, 0.70 };
    var best_a: f32 = 1.0;
    var best_mse: f32 = std.math.inf(f32);
    inline for (alphas) |a| {
        const s: f32 = (amax * a) / qmax;
        if (s > 0.0) {
            const inv_s: V8 = @splat(1.0 / s);
            const sv: V8 = @splat(s);
            const q0 = @min(@max(@round(v0 * inv_s), lo8), hi8);
            const q1 = @min(@max(@round(v1 * inv_s), lo8), hi8);
            const q2 = @min(@max(@round(v2 * inv_s), lo8), hi8);
            const q3 = @min(@max(@round(v3 * inv_s), lo8), hi8);
            const e0 = v0 - q0 * sv;
            const e1 = v1 - q1 * sv;
            const e2 = v2 - q2 * sv;
            const e3 = v3 - q3 * sv;
            const mse: f32 = @reduce(.Add, e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
            if (mse < best_mse) {
                best_mse = mse;
                best_a = a;
            }
        }
    }
    return best_a;
}

pub fn uploadQuantizedRow(
    codec: MatrixCodec,
    row_idx: usize,
    cols: usize,
    row_f32: []f32,
    data_bytes: []u8,
    scale_bytes: []u8,
) void {
    const n_groups = cols / 32;
    if (codec.usesHadamard()) {
        std.debug.assert((cols % 64) == 0);
        var b: usize = 0;
        while (b < cols) : (b += 64) {
            fwhtInPlace(64, row_f32[b..][0..64]);
        }
    }

    switch (codec) {
        .bf16 => {
            const dst: [*]u16 = @ptrCast(@alignCast(data_bytes.ptr));
            const base = row_idx * cols;
            for (0..cols) |c| dst[base + c] = st.f32ToBf16Rne(row_f32[c]);
        },
        .q8 => {
            const q_dst: [*]i8 = @ptrCast(data_bytes.ptr);
            const sc_dst: [*]f16 = @ptrCast(@alignCast(scale_bytes.ptr));
            const q_base = row_idx * cols;
            const sc_base = row_idx * n_groups;
            for (0..n_groups) |g| {
                const grp = row_f32[g * 32 .. (g + 1) * 32];
                var amax: f32 = 0.0;
                for (grp) |v| amax = @max(amax, @abs(v));
                const s: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                const inv_s: f32 = if (s > 0.0) 1.0 / s else 0.0;
                sc_dst[sc_base + g] = @floatCast(s);
                for (0..32) |j| {
                    const qf = std.math.clamp(@round(grp[j] * inv_s), -127.0, 127.0);
                    q_dst[q_base + g * 32 + j] = @intFromFloat(qf);
                }
            }
        },
        .q4_had => {
            const q_dst: [*]u8 = data_bytes.ptr;
            const sc_dst: [*]f16 = @ptrCast(@alignCast(scale_bytes.ptr));
            const q_base = row_idx * (cols / 2);
            const sc_base = row_idx * n_groups;
            for (0..n_groups) |g| {
                const grp: *const [32]f32 = row_f32[g * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (grp) |v| amax = @max(amax, @abs(v));
                const alpha: f32 = if (amax > 0.0) findOptimalAlpha(grp, amax, 7.0) else 1.0;
                const s: f32 = if (amax > 0.0) (amax * alpha) / 7.0 else 0.0;
                const inv_s: f32 = if (s > 0.0) 1.0 / s else 0.0;
                sc_dst[sc_base + g] = @floatCast(s);
                for (0..16) |p| {
                    const q0_f = std.math.clamp(@round(grp[p * 2 + 0] * inv_s), -7.0, 7.0);
                    const q1_f = std.math.clamp(@round(grp[p * 2 + 1] * inv_s), -7.0, 7.0);
                    const nib0: u8 = @intCast(@as(i32, @intFromFloat(q0_f)) + 8);
                    const nib1: u8 = @intCast(@as(i32, @intFromFloat(q1_f)) + 8);
                    q_dst[q_base + g * 16 + p] = (nib0 & 0xF) | ((nib1 & 0xF) << 4);
                }
            }
        },
        .q3_had => {
            const q_dst: [*]u32 = @ptrCast(@alignCast(data_bytes.ptr));
            const sc_dst: [*]f16 = @ptrCast(@alignCast(scale_bytes.ptr));
            const q_base = row_idx * n_groups * 3;
            const sc_base = row_idx * n_groups;
            for (0..n_groups) |g| {
                const grp: *const [32]f32 = row_f32[g * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (grp) |v| amax = @max(amax, @abs(v));
                const alpha: f32 = if (amax > 0.0) findOptimalAlpha(grp, amax, 3.0) else 1.0;
                const s: f32 = if (amax > 0.0) (amax * alpha) / 3.0 else 0.0;
                const inv_s: f32 = if (s > 0.0) 1.0 / s else 0.0;
                sc_dst[sc_base + g] = @floatCast(s);
                var qvals: [32]u8 = undefined;
                for (0..32) |j| {
                    const qf = std.math.clamp(@round(grp[j] * inv_s), -3.0, 3.0);
                    qvals[j] = @intCast(@as(i32, @intFromFloat(qf)) + 3);
                }
                const pk = packQ3Group(&qvals);
                q_dst[q_base + g * 3 + 0] = pk[0];
                q_dst[q_base + g * 3 + 1] = pk[1];
                q_dst[q_base + g * 3 + 2] = pk[2];
            }
        },
        .q2_had => {
            const q_dst: [*]u32 = @ptrCast(@alignCast(data_bytes.ptr));
            const sc_dst: [*]f16 = @ptrCast(@alignCast(scale_bytes.ptr));
            const q_base = row_idx * n_groups * 2;
            const sc_base = row_idx * n_groups;
            for (0..n_groups) |g| {
                const grp: *const [32]f32 = row_f32[g * 32 ..][0..32];
                var amax: f32 = 0.0;
                for (grp) |v| amax = @max(amax, @abs(v));
                const hs: f32 = findOptimalQ2HalfScale(grp, amax);
                const hs16: f16 = @floatCast(hs);
                const hs_eff: f32 = @floatCast(hs16);
                const inv_step: f32 = if (hs_eff > 0.0) 1.0 / (2.0 * hs_eff) else 0.0;
                sc_dst[sc_base + g] = hs16;
                var qvals: [32]u8 = undefined;
                for (0..32) |j| {
                    const q_idx = std.math.clamp(@floor(grp[j] * inv_step + 2.0), 0.0, 3.0);
                    qvals[j] = @intFromFloat(q_idx);
                }
                const pk = packQ2Group(&qvals);
                q_dst[q_base + g * 2 + 0] = pk[0];
                q_dst[q_base + g * 2 + 1] = pk[1];
            }
        },
    }
}

pub fn argmaxSlice(logits: []const f32) u32 {
    var best_i: usize = 0;
    var best_v: f32 = logits[0];
    for (logits[1..], 1..) |v, idx| {
        if (v > best_v) {
            best_v = v;
            best_i = idx;
        }
    }
    return @intCast(best_i);
}

pub const SamplerConfig = struct {
    temp: f32 = 0.0,
    top_p: f32 = 0.95,
    min_p: f32 = 0.05,
    rep_penalty: f32 = 1.0,
    seed: u64 = 0x5ABA_0740_C0DE_1337,
};

pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        const s = if (seed == 0) (monotonicNs() ^ 0x9E37_79B9_7F4A_7C15) else seed;
        return .{ .state = if (s == 0) 0x5ABA_0740_C0DE_1337 else s };
    }

    pub fn nextU64(self: *Rng) u64 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        return x *% 0x2545_F491_4F6C_DD1D;
    }

    pub fn nextF32(self: *Rng) f32 {
        return @as(f32, @floatFromInt(self.nextU64() >> 40)) * (1.0 / 16777216.0);
    }
};

pub const ProbItem = struct {
    id: u32,
    p: f32,
};

pub const SparseDist = struct {
    pub const MAX_ITEMS: usize = 256;
    items: [MAX_ITEMS]ProbItem = undefined,
    count: usize = 0,

    fn applyRepPenalty(raw_l: f32, id: u32, rep_p: f32, seen: []const u32, bloom: [4]u64) f32 {
        if (rep_p == 1.0 or seen.len == 0) return raw_l;
        if (((bloom[(id >> 6) & 3] >> @as(u6, @truncate(id))) & 1) == 0) return raw_l;
        for (seen) |sid| {
            if (sid == id) {
                return if (raw_l > 0.0) raw_l / rep_p else raw_l * rep_p;
            }
        }
        return raw_l;
    }

    pub fn fromLogits(logits: []const f32, history: []const u32, cfg: SamplerConfig) SparseDist {
        var dist = SparseDist{};
        if (logits.len == 0) return dist;

        var seen_buf: [128]u32 = undefined;
        var n_seen: usize = 0;
        var bloom: [4]u64 = @splat(0);
        if (cfg.rep_penalty != 1.0 and history.len > 0) {
            const recent = history[history.len -| 128 ..];
            for (recent) |tid| {
                var dup = false;
                for (seen_buf[0..n_seen]) |s| {
                    if (s == tid) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and n_seen < 128) {
                    seen_buf[n_seen] = tid;
                    n_seen += 1;
                    bloom[(tid >> 6) & 3] |= (@as(u64, 1) << @as(u6, @truncate(tid)));
                }
            }
        }
        const seen = seen_buf[0..n_seen];

        var best_id: u32 = 0;
        var max_l: f32 = -std.math.inf(f32);
        for (logits, 0..) |raw_v, idx| {
            const v = applyRepPenalty(raw_v, @intCast(idx), cfg.rep_penalty, seen, bloom);
            if (v > max_l) {
                max_l = v;
                best_id = @intCast(idx);
            }
        }
        if (cfg.temp <= 0.0 or !std.math.isFinite(max_l)) {
            dist.items[0] = .{ .id = best_id, .p = 1.0 };
            dist.count = 1;
            return dist;
        }

        const inv_t: f32 = 1.0 / cfg.temp;
        const min_p_eff: f32 = if (cfg.min_p > 0.0) @min(cfg.min_p, 1.0) else 1e-6;
        const log_cut: f32 = max_l + cfg.temp * @log(min_p_eff);

        var cand: [MAX_ITEMS]ProbItem = undefined;
        var n_cand: usize = 0;
        var min_cand_idx: usize = 0;
        var min_cand_v: f32 = std.math.inf(f32);

        for (logits, 0..) |raw_v, idx| {
            const v = applyRepPenalty(raw_v, @intCast(idx), cfg.rep_penalty, seen, bloom);
            if (v < log_cut) continue;
            if (n_cand < MAX_ITEMS) {
                cand[n_cand] = .{ .id = @intCast(idx), .p = v };
                if (v < min_cand_v) {
                    min_cand_v = v;
                    min_cand_idx = n_cand;
                }
                n_cand += 1;
            } else if (v > min_cand_v) {
                cand[min_cand_idx] = .{ .id = @intCast(idx), .p = v };
                min_cand_v = cand[0].p;
                min_cand_idx = 0;
                for (cand[1..MAX_ITEMS], 1..) |it, ci| {
                    if (it.p < min_cand_v) {
                        min_cand_v = it.p;
                        min_cand_idx = ci;
                    }
                }
            }
        }
        if (n_cand == 0) {
            dist.items[0] = .{ .id = best_id, .p = 1.0 };
            dist.count = 1;
            return dist;
        }

        std.mem.sort(ProbItem, cand[0..n_cand], {}, struct {
            fn gt(_: void, a: ProbItem, b: ProbItem) bool {
                return a.p > b.p;
            }
        }.gt);

        var sum_e: f64 = 0.0;
        for (0..n_cand) |i| {
            const w = @exp(@as(f64, @floatCast((cand[i].p - max_l) * inv_t)));
            cand[i].p = @floatCast(w);
            sum_e += w;
        }
        const inv_s: f64 = 1.0 / @max(sum_e, 1e-30);
        const top_p_lim: f64 = std.math.clamp(@as(f64, @floatCast(cfg.top_p)), 1e-6, 1.0);
        var cum: f64 = 0.0;
        var keep: usize = 0;
        for (0..n_cand) |i| {
            const pr = @as(f64, @floatCast(cand[i].p)) * inv_s;
            dist.items[keep] = .{ .id = cand[i].id, .p = @floatCast(pr) };
            keep += 1;
            cum += pr;
            if (cum >= top_p_lim) break;
        }
        const inv_keep: f64 = 1.0 / @max(cum, 1e-30);
        for (0..keep) |i| {
            dist.items[i].p = @floatCast(@as(f64, @floatCast(dist.items[i].p)) * inv_keep);
        }
        dist.count = keep;
        return dist;
    }

    pub fn probOf(self: *const SparseDist, id: u32) f32 {
        for (self.items[0..self.count]) |it| {
            if (it.id == id) return it.p;
        }
        return 0.0;
    }

    pub fn sample(self: *const SparseDist, rng: *Rng) u32 {
        if (self.count == 0) return 0;
        if (self.count == 1) return self.items[0].id;
        const u = rng.nextF32();
        var acc: f32 = 0.0;
        for (self.items[0..self.count]) |it| {
            acc += it.p;
            if (u < acc) return it.id;
        }
        return self.items[self.count - 1].id;
    }
};

pub fn sampleFromLogits(logits: []const f32, history: []const u32, cfg: SamplerConfig, rng: *Rng) u32 {
    if (cfg.temp <= 0.0 and cfg.rep_penalty == 1.0) return argmaxSlice(logits);
    const dist = SparseDist.fromLogits(logits, history, cfg);
    return dist.sample(rng);
}

pub const SpecVerifyResult = struct {
    accepted: bool,
    token: u32,
};

pub fn speculativeVerifyStep(
    draft_tok: u32,
    draft_dist: *const SparseDist,
    target_dist: *const SparseDist,
    cfg: SamplerConfig,
    rng: *Rng,
) SpecVerifyResult {
    if (cfg.temp <= 0.0) {
        const target_top = target_dist.items[0].id;
        return .{ .accepted = (draft_tok == target_top), .token = target_top };
    }
    const p_x = target_dist.probOf(draft_tok);
    const q_x = draft_dist.probOf(draft_tok);
    if (q_x > 0.0 and (p_x >= q_x or rng.nextF32() * q_x < p_x)) {
        return .{ .accepted = true, .token = draft_tok };
    }
    var res_items: [SparseDist.MAX_ITEMS]ProbItem = undefined;
    var res_sum: f64 = 0.0;
    var res_n: usize = 0;
    for (target_dist.items[0..target_dist.count]) |it| {
        const diff = @as(f64, @floatCast(it.p)) - @as(f64, @floatCast(draft_dist.probOf(it.id)));
        if (diff > 0.0) {
            res_items[res_n] = .{ .id = it.id, .p = @floatCast(diff) };
            res_sum += diff;
            res_n += 1;
        }
    }
    if (res_n == 0 or res_sum <= 1e-12) {
        return .{ .accepted = false, .token = target_dist.sample(rng) };
    }
    const u = @as(f64, @floatCast(rng.nextF32())) * res_sum;
    var acc: f64 = 0.0;
    for (res_items[0..res_n]) |it| {
        acc += @as(f64, @floatCast(it.p));
        if (u < acc) return .{ .accepted = false, .token = it.id };
    }
    return .{ .accepted = false, .token = res_items[res_n - 1].id };
}

pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

test "CODEC-01: FWHT-64 involution, Q3/Q2 bitpack roundtrip, wire ABI & lossless speculativeVerifyStep" {
    try std.testing.expectEqual(@as(u8, 0), @intFromEnum(MatrixCodec.bf16));
    try std.testing.expectEqual(@as(u8, 1), @intFromEnum(MatrixCodec.q8));
    try std.testing.expectEqual(@as(u8, 5), @intFromEnum(MatrixCodec.q4_had));
    try std.testing.expectEqual(@as(u8, 7), @intFromEnum(MatrixCodec.q3_had));
    try std.testing.expectEqual(@as(u8, 8), @intFromEnum(MatrixCodec.q2_had));

    var x: [64]f32 = undefined;
    var orig: [64]f32 = undefined;
    for (0..64) |i| {
        x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 31)) * 0.125;
        orig[i] = x[i];
    }
    fwhtInPlace(64, &x);
    fwhtInPlace(64, &x);
    for (0..64) |i| {
        try std.testing.expect(@abs(x[i] - orig[i]) < 1e-5);
    }

    var q3_in: [32]u8 = undefined;
    var q2_in: [32]u8 = undefined;
    for (0..32) |i| {
        q3_in[i] = @intCast(i % 7);
        q2_in[i] = @intCast(i % 4);
    }
    try std.testing.expectEqualSlices(u8, &q3_in, &unpackQ3Group(packQ3Group(&q3_in)));
    try std.testing.expectEqualSlices(u8, &q2_in, &unpackQ2Group(packQ2Group(&q2_in)));

    var rng = Rng.init(42);
    const d_dist = SparseDist{ .items = blk: {
        var arr: [SparseDist.MAX_ITEMS]ProbItem = undefined;
        arr[0] = .{ .id = 10, .p = 0.7 };
        arr[1] = .{ .id = 20, .p = 0.3 };
        break :blk arr;
    }, .count = 2 };
    const t_dist = SparseDist{ .items = blk: {
        var arr: [SparseDist.MAX_ITEMS]ProbItem = undefined;
        arr[0] = .{ .id = 10, .p = 0.8 };
        arr[1] = .{ .id = 20, .p = 0.2 };
        break :blk arr;
    }, .count = 2 };
    const g_ok = speculativeVerifyStep(10, &d_dist, &t_dist, .{ .temp = 0.0 }, &rng);
    try std.testing.expect(g_ok.accepted and g_ok.token == 10);
    const g_no = speculativeVerifyStep(20, &d_dist, &t_dist, .{ .temp = 0.0 }, &rng);
    try std.testing.expect(!g_no.accepted and g_no.token == 10);
    // p(10)=0.8 >= q(10)=0.7 -> always accepted under stochastic rejection sampling.
    const s_ok = speculativeVerifyStep(10, &d_dist, &t_dist, .{ .temp = 0.6 }, &rng);
    try std.testing.expect(s_ok.accepted and s_ok.token == 10);
}
