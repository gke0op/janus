// ============================================================================
// JANUS // src/main.zig
//
// Standalone Zig 0.17 + Apple Silicon Metal CLI & OpenAI-Compatible HTTP/SSE
// Server (`janus`) for 27B Hybrid Gated DeltaNet + Full Gated Attention models
// (`Qwen3.8-27B` / `Qwen3.5-27B`) under an 8 GB unified memory budget.
//
// Subcommands:
//   init        --config <config.json> --out <file.jns> [--preset q2_attn_q3]
//   pack-shard  --pack <file.jns> --shard <shard.safetensors>
//   pack        --model <dir> --out <file.jns> [--preset q2_attn_q3]
//   pack-mtp    --config <config.json> --shard <shard.safetensors> --out <file.jnsm> [--preset q4_had]
//   bench       [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--tokenizer <tok.json>]
//   spec-bench  [--mtp <head.jnsm>] [--draft <drafter.jns>] [--pack <file.jns>] [--max-tokens 128]
//   chat        [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--tokenizer <tok.json>]
//   serve       [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--host 127.0.0.1] [--port 8081]
// ============================================================================

const std = @import("std");
const hftok = @import("tokenizer.zig");
const roster = @import("codec.zig");
const serve = @import("http_sse.zig");
const q35 = @import("engine.zig");
const mtp_mod = @import("mtp.zig");
const telemetry = @import("telemetry.zig");

const VERSION: []const u8 = "0.2.0";

const SO_NOSIGPIPE_DARWIN: c_int = 0x1022;

fn writeAllFd(fd: std.c.fd_t, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.write(fd, data[off..].ptr, data.len - off);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return;
        }
        if (rc == 0) return;
        off += @intCast(rc);
    }
}

fn outPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [8192]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeAllFd(1, s);
}

fn errPrint(comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    writeAllFd(2, s);
}

fn pathBasename(path: []const u8) []const u8 {
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| return path[idx + 1 ..];
    return path;
}

fn dirExistsZ(alloc: std.mem.Allocator, path: []const u8) bool {
    const pz = alloc.dupeSentinel(u8, path, 0) catch return false;
    defer alloc.free(pz);
    var st_buf: std.c.Stat = undefined;
    if (std.c.fstatat(std.c.AT.FDCWD, pz.ptr, &st_buf, 0) != 0) return false;
    return (st_buf.mode & std.c.S.IFMT) == std.c.S.IFDIR;
}

fn defaultModelDir(alloc: std.mem.Allocator) ![]u8 {
    if (std.c.getenv("JANUS_MODELS")) |env_p| {
        const s = std.mem.trimEnd(u8, std.mem.span(env_p), "/");
        if (s.len > 0) return alloc.dupe(u8, s);
    }
    var buf: [1024]u8 = undefined;
    if (std.c.getcwd(&buf, buf.len)) |ptr| {
        const cwd = std.mem.sliceTo(ptr[0..buf.len], 0);
        const q38 = try std.fmt.allocPrint(alloc, "{s}/models/qwen38-27b", .{cwd});
        if (dirExistsZ(alloc, q38)) return q38;
        alloc.free(q38);
        return std.fmt.allocPrint(alloc, "{s}/models/qwen35-27b", .{cwd});
    }
    return alloc.dupe(u8, "models/qwen38-27b");
}

fn isStopToken(cfg: q35.Qwen35Config, tok: u32) bool {
    return q35.isStopToken(cfg, tok);
}

const SpecCliOpts = struct {
    draft_path: ?[]const u8 = null,
    mtp_path: ?[]const u8 = null,
    mtp_wave: usize = 16,
    mtp_pos_off: u32 = 0,
    draft_k: usize = 32,
    draft_min_prob: f32 = 0.04,
    tree_branches: usize = 6,
    fork_prob: f32 = 0.80,
    tree_budget: usize = 63,
    spec_tol: f32 = 0.0,
    draft_gpu_mib: usize = 1250,
    stream_lm_head: bool = false,
    verify_exact: bool = false,
    print_outputs: bool = false,

    fn maxSpecB(self: SpecCliOpts) usize {
        const want = if (self.tree_branches >= 2) (self.tree_budget +| 1) else (self.draft_k +| 1);
        return @min(q35.MAX_PREFILL_BATCH, @max(want, 16));
    }

    fn targetEngineOpts(self: SpecCliOpts) q35.EngineOpts {
        return .{
            // Decouple prefill batch (`128`) from speculative verify scratch (`maxSpecB <= 64`)
            // so cold prompts sweep in 1 NVMe pass instead of 2 while adding only ~37 MiB!
            .max_batch = q35.MAX_PREFILL_BATCH,
            .stream_lm_head = self.stream_lm_head,
        };
    }

    fn draftEngineOpts(self: SpecCliOpts) q35.EngineOpts {
        _ = self;
        return .{
            .max_batch = 32,
            .stream_lm_head = false,
        };
    }

    fn toSpecConfig(self: SpecCliOpts, temp: f32, seed: u64) q35.SpecConfig {
        return .{
            .draft_k = self.draft_k,
            .min_draft_prob = self.draft_min_prob,
            .tree_branches = self.tree_branches,
            .fork_prob = self.fork_prob,
            .tree_budget = self.tree_budget,
            .spec_tol = self.spec_tol,
            .temp = temp,
            .seed = seed,
        };
    }
};

fn draftFileSizeBytes(alloc: std.mem.Allocator, path: []const u8) u64 {
    const pz = alloc.dupeSentinel(u8, path, 0) catch return 0;
    defer alloc.free(pz);
    var st_file: std.c.Stat = undefined;
    if (std.c.stat(pz.ptr, &st_file) != 0 or st_file.size <= 0) return 0;
    return @intCast(st_file.size);
}

fn buildSpecSystemPrompt(
    alloc: std.mem.Allocator,
    eng: *const q35.Qwen35MetalEngine,
    draft: ?*const q35.Qwen35MetalEngine,
    pack_path: []const u8,
    max_seq: usize,
) ![]u8 {
    _ = draft;
    // Keep exact same system prompt text as dense 27B so `.syskv` prefix cache & greedy parity stay 100% identical.
    return buildDefaultSystemPrompt(alloc, eng, pack_path, max_seq);
}

fn sampleLogits(logits: []const f32, temp: f32, rng: *std.Random.DefaultPrng) u32 {
    if (temp <= 1.0e-5) {
        var best: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best = i;
            }
        }
        return @intCast(best);
    }
    const TOP_K: usize = 40;
    var top_i: [TOP_K]usize = @splat(0);
    var top_v: [TOP_K]f32 = @splat(-std.math.inf(f32));
    for (logits, 0..) |v, i| {
        if (v > top_v[TOP_K - 1]) {
            var k: usize = TOP_K - 1;
            while (k > 0 and v > top_v[k - 1]) : (k -= 1) {
                top_v[k] = top_v[k - 1];
                top_i[k] = top_i[k - 1];
            }
            top_v[k] = v;
            top_i[k] = i;
        }
    }
    const mx = top_v[0];
    var probs: [TOP_K]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..TOP_K) |k| {
        probs[k] = @exp(@as(f64, (top_v[k] - mx) / temp));
        sum += probs[k];
    }
    const r = rng.random().float(f64) * sum;
    var acc: f64 = 0.0;
    for (0..TOP_K) |k| {
        acc += probs[k];
        if (r <= acc) return @intCast(top_i[k]);
    }
    return @intCast(top_i[0]);
}

fn modelLabel(cfg: q35.Qwen35Config) []const u8 {
    if (cfg.num_layers == 64) return "Qwen3-27B (27.78B hybrid Gated DeltaNet + Full Gated Attention)";
    if (cfg.num_layers == 32 and cfg.hidden_size >= 3584) return "Qwen3-9B (hybrid Gated DeltaNet + Full Gated Attention)";
    if (cfg.num_layers == 32) return "Qwen3-4B (hybrid Gated DeltaNet + Full Gated Attention)";
    if (cfg.num_layers == 24 and cfg.hidden_size >= 2048) return "Qwen3-2B (hybrid Gated DeltaNet + Full Gated Attention)";
    if (cfg.num_layers == 24 and cfg.hidden_size <= 1536) return "Qwen3-0.8B (hybrid Gated DeltaNet + Full Gated Attention)";
    return "Qwen3-Hybrid (Gated DeltaNet + Full Gated Attention)";
}

fn buildDefaultSystemPrompt(alloc: std.mem.Allocator, eng: *const q35.Qwen35MetalEngine, pack_path: []const u8, max_seq: usize) ![]u8 {
    return std.fmt.allocPrint(
        alloc,
        "You are {s} running locally on Apple Silicon via Janus ({s}, {d:.2} bpw, {d:.0} MiB GPU, ctx={d}). Be concise, accurate, and direct.",
        .{ modelLabel(eng.hdr.cfg), pathBasename(pack_path), eng.hdr.effectiveBpw(), eng.totalGpuMib(), max_seq },
    );
}

fn formatSysPrefix(alloc: std.mem.Allocator, sys_text: []const u8) ![]u8 {
    return std.fmt.allocPrint(alloc, "<|im_start|>system\n{s}<|im_end|>\n", .{sys_text});
}

fn formatQwen35Messages(alloc: std.mem.Allocator, msgs: []const serve.ChatMessage, enable_thinking: bool) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (msgs) |m| {
        try out.appendSlice(alloc, "<|im_start|>");
        try out.appendSlice(alloc, m.role);
        try out.append(alloc, '\n');
        try out.appendSlice(alloc, m.content);
        try out.appendSlice(alloc, "<|im_end|>\n");
    }
    if (enable_thinking) {
        try out.appendSlice(alloc, "<|im_start|>assistant\n<think>\n");
    } else {
        try out.appendSlice(alloc, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
    }
    return try out.toOwnedSlice(alloc);
}

fn readStdinLine(alloc: std.mem.Allocator) !?[]u8 {
    var line: std.ArrayList(u8) = .empty;
    errdefer line.deinit(alloc);
    var b: [1]u8 = undefined;
    while (true) {
        const rc = std.c.read(0, &b, 1);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.StdinReadFailed;
        }
        if (rc == 0) {
            if (line.items.len == 0) return null;
            break;
        }
        if (b[0] == '\n') break;
        try line.append(alloc, b[0]);
    }
    return try line.toOwnedSlice(alloc);
}

fn parseIpv4Host(host: []const u8) !u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F_00_00_01;
    var it = std.mem.splitScalar(u8, host, '.');
    var octs: [4]u8 = undefined;
    var idx: usize = 0;
    while (it.next()) |part| {
        if (idx >= 4) return error.InvalidHostIp;
        octs[idx] = try std.fmt.parseInt(u8, part, 10);
        idx += 1;
    }
    if (idx != 4) return error.InvalidHostIp;
    return (@as(u32, octs[0]) << 24) | (@as(u32, octs[1]) << 16) | (@as(u32, octs[2]) << 8) | @as(u32, octs[3]);
}

fn sendAllFd(fd: std.c.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = std.c.send(fd, data[off..].ptr, data.len - off, 0);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.SocketWriteFailed;
        }
        if (rc == 0) return error.SocketWriteFailed;
        off += @intCast(rc);
    }
}

fn sendJsonHttp(alloc: std.mem.Allocator, cfd: std.c.fd_t, status: []const u8, body_json: []const u8) void {
    const hdr = std.fmt.allocPrint(
        alloc,
        "HTTP/1.1 {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, body_json.len },
    ) catch |err| {
        errPrint("[janus serve] alloc err: {s}\n", .{@errorName(err)});
        return;
    };
    defer alloc.free(hdr);
    sendAllFd(cfd, hdr) catch |err| {
        errPrint("[janus serve] send hdr err: {s}\n", .{@errorName(err)});
        return;
    };
    sendAllFd(cfd, body_json) catch |err| {
        errPrint("[janus serve] send body err: {s}\n", .{@errorName(err)});
    };
}

fn readHttpReq(alloc: std.mem.Allocator, cfd: std.c.fd_t) !struct { raw: []u8, method: []const u8, path: []const u8, body: []const u8 } {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(alloc);
    var tmp: [8192]u8 = undefined;
    var hdr_end: ?usize = null;
    var content_len: usize = 0;

    while (true) {
        if (hdr_end) |he| {
            if (buf.items.len >= he + content_len) break;
        } else if (buf.items.len > 64 * 1024) {
            return error.HeaderTooLarge;
        }
        const rc = std.c.recv(cfd, &tmp, tmp.len, 0);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.SocketReadFailed;
        }
        if (rc == 0) break;
        try buf.appendSlice(alloc, tmp[0..@intCast(rc)]);
        if (hdr_end == null) {
            if (serve.parseHttpRequestHeader(buf.items)) |p| {
                hdr_end = p.header_end;
                content_len = p.content_length;
            } else |err| {
                if (err != error.IncompleteHeader) return err;
            }
        }
    }
    const he = hdr_end orelse return error.IncompleteHeader;
    if (buf.items.len < he + content_len) return error.TruncatedBody;
    const raw = try buf.toOwnedSlice(alloc);
    const p2 = try serve.parseHttpRequestHeader(raw);
    return .{ .raw = raw, .method = p2.method, .path = p2.path, .body = raw[he .. he + content_len] };
}

fn unixSec() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.REALTIME, &ts);
    return ts.sec;
}

const QwenChatReq = struct {
    model: []const u8 = "qwen3.5-27b",
    messages: []const serve.ChatMessage = &.{},
    max_tokens: ?usize = null,
    temperature: ?f32 = null,
    seed: ?u64 = null,
    stream: bool = false,
    enable_thinking: ?bool = null,
};

fn runBench(
    alloc: std.mem.Allocator,
    pack_path: []const u8,
    tok_path: []const u8,
    gpu_mib: usize,
    max_seq: usize,
    prompt: []const u8,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    enable_thinking: bool,
    system_override: ?[]const u8,
    bare: bool,
    no_snap: bool,
    spec_opts: SpecCliOpts,
) !void {
    const hw = telemetry.queryHardware();
    var tok = try hftok.HfTokenizer.loadFromFile(alloc, tok_path);
    defer tok.deinit();

    var eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, pack_path, gpu_mib, max_seq, spec_opts.targetEngineOpts());
    defer eng.deinit();

    var draft_eng: ?q35.Qwen35MetalEngine = null;
    defer if (draft_eng) |*de| de.deinit();
    var spec_sess: ?q35.SpeculativeSession = null;
    if (spec_opts.draft_path) |dp| {
        draft_eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, dp, spec_opts.draft_gpu_mib, max_seq, spec_opts.draftEngineOpts());
        spec_sess = try q35.SpeculativeSession.init(&eng, &draft_eng.?, spec_opts.maxSpecB());
    }

    var mtp_head: ?mtp_mod.MtpHead = null;
    defer if (mtp_head) |*mh| mh.deinit();
    var mtp_sess: ?mtp_mod.MtpSpeculativeSession = null;
    if (spec_opts.mtp_path) |mp| {
        mtp_head = try mtp_mod.MtpHead.open(alloc, &eng, mp, spec_opts.maxSpecB());
        mtp_head.?.rope_pos_offset = spec_opts.mtp_pos_off;
        if (spec_sess) |*ss| {
            ss.attachMtpAnchor(mtp_head.?.asAnchor());
        } else {
            mtp_sess = try mtp_mod.MtpSpeculativeSession.init(&eng, &mtp_head.?, spec_opts.maxSpecB(), spec_opts.mtp_wave);
        }
    }

    const target_disk_gib = @as(f64, @floatFromInt(eng.hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
    outPrint(
        "[janus] Hardware : {s} ({s}) | {d:.1} GiB Unified RAM | macOS {s}\n" ++
            "[janus] Target   : {s} ({d:.2} bpw, {d:.2} GiB on disk) | boot={d:.2}s | GPU={d:.1} MiB (fixed+pp={d:.1}, resident={d:.1} [{d}/{d}L], state={d:.1}) | ctx={d}\n",
        .{
            hw.chip(), hw.model(), hw.ramGiB(), hw.osVersion(),
            pathBasename(pack_path), eng.hdr.effectiveBpw(), target_disk_gib,
            eng.load_s, eng.totalGpuMib(), eng.fixed_mib, eng.resident_mib,
            eng.num_resident, eng.hdr.cfg.num_layers, eng.state_mib, max_seq,
        },
    );
    const aux_gpu_bench = (if (draft_eng) |de| de.totalGpuMib() else 0.0) + (if (mtp_head) |mh| mh.gpu_mib else 0.0);
    if (draft_eng) |*de| {
        const draft_disk_gib = @as(f64, @floatFromInt(de.hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
        outPrint(
            "[janus] Drafter  : {s} ({d:.2} bpw, {d:.2} GiB on disk) | GPU={d:.1} MiB ({d}/{d}L) | Combined GPU={d:.1} MiB | tree: branches={d}, budget={d}, K={d}\n",
            .{
                pathBasename(spec_opts.draft_path.?), de.hdr.effectiveBpw(), draft_disk_gib,
                de.totalGpuMib(), de.num_resident, de.hdr.cfg.num_layers,
                eng.totalGpuMib() + aux_gpu_bench, spec_opts.tree_branches, spec_opts.tree_budget, spec_opts.draft_k,
            },
        );
    }
    if (mtp_head) |*mh| {
        const mtp_disk_mib = @as(f64, @floatFromInt(mh.hdr.total_file_bytes)) / (1024.0 * 1024.0);
        outPrint(
            "[janus] MTP Head : {s} ({d:.2} bpw, {d:.1} MiB on disk) | GPU={d:.1} MiB ({s}) | Combined GPU={d:.1} MiB | branches={d}, budget={d}, K={d}\n",
            .{
                pathBasename(spec_opts.mtp_path.?), mh.hdr.effectiveBpw(), mtp_disk_mib,
                mh.gpu_mib, if (spec_sess != null) "Dual-Stage Anchor d1/d2 + 24L Drafter" else "1L Full-Attn, shared lm_head",
                eng.totalGpuMib() + aux_gpu_bench, spec_opts.tree_branches, spec_opts.tree_budget, spec_opts.draft_k,
            },
        );
    }

    const sys_owned: ?[]u8 = if (bare)
        null
    else if (system_override) |so|
        try alloc.dupe(u8, so)
    else
        try buildSpecSystemPrompt(alloc, &eng, if (draft_eng) |*de| de else null, pack_path, max_seq);
    defer if (sys_owned) |s| alloc.free(s);

    const formatted = if (sys_owned) |sg| blk: {
        const msgs = [_]serve.ChatMessage{
            .{ .role = "system", .content = sg },
            .{ .role = "user", .content = prompt },
        };
        break :blk try formatQwen35Messages(alloc, &msgs, enable_thinking);
    } else blk: {
        const msgs = [_]serve.ChatMessage{.{ .role = "user", .content = prompt }};
        break :blk try formatQwen35Messages(alloc, &msgs, enable_thinking);
    };
    defer alloc.free(formatted);

    const prompt_ids = try tok.encode(alloc, formatted, null);
    defer alloc.free(prompt_ids);
    if (prompt_ids.len == 0 or prompt_ids.len >= max_seq) return error.InvalidPromptLength;

    outPrint("[janus] Prompt tokens: {d} | thinking={} | generating up to {d} tokens...\n---\n", .{
        prompt_ids.len, enable_thinking, max_tokens,
    });

    const t_pf0 = roster.monotonicNs();
    var pf_start: usize = 0;
    if (sys_owned != null and !no_snap) {
        const snap_p = try std.fmt.allocPrint(alloc, "{s}.syskv", .{pack_path});
        defer alloc.free(snap_p);
        const sys_txt = try formatSysPrefix(alloc, sys_owned.?);
        defer alloc.free(sys_txt);
        const sys_ids = try tok.encode(alloc, sys_txt, null);
        defer alloc.free(sys_ids);
        if (sys_ids.len > 0 and prompt_ids.len > sys_ids.len and std.mem.eql(u32, prompt_ids[0..sys_ids.len], sys_ids)) {
            if (mtp_head) |*mh| {
                const mtp_snap_p = try std.fmt.allocPrint(alloc, "{s}.syskv", .{spec_opts.mtp_path.?});
                defer alloc.free(mtp_snap_p);
                const loaded_t = try eng.loadPrefixState(snap_p, sys_ids);
                const loaded_m = if (loaded_t.hit) try mh.loadPrefixState(mtp_snap_p, sys_ids) else q35.PrefixSnapResult{};
                if (loaded_t.hit and loaded_m.hit) {
                    pf_start = sys_ids.len;
                    outPrint("[janus] Restored JNKV0001 + JNMS0001 system state ({d} tok, {d:.1} MiB in {d:.1}ms)\n", .{
                        loaded_t.tokens, @as(f64, @floatFromInt(loaded_t.bytes + loaded_m.bytes)) / (1024.0 * 1024.0), (loaded_t.elapsed_s + loaded_m.elapsed_s) * 1000.0,
                    });
                } else {
                    if (spec_sess) |*ss| {
                        ss.resetState();
                        _ = try ss.prefill(sys_ids, false);
                    } else {
                        mtp_sess.?.resetState();
                        _ = try mtp_sess.?.prefill(alloc, sys_ids, false);
                    }
                    const sv_t = eng.savePrefixState(snap_p, sys_ids) catch |err| blk: {
                        errPrint("[janus] syskv save warn: {s}\n", .{@errorName(err)});
                        break :blk q35.PrefixSnapResult{};
                    };
                    const sv_m = mh.savePrefixState(mtp_snap_p, sys_ids) catch |err| blk: {
                        errPrint("[janus] mtp syskv save warn: {s}\n", .{@errorName(err)});
                        break :blk q35.PrefixSnapResult{};
                    };
                    if (sv_t.hit and sv_m.hit) {
                        outPrint("[janus] Saved JNKV0001 + JNMS0001 system state ({d} tok, {d:.1} MiB in {d:.1}ms)\n", .{
                            sv_t.tokens, @as(f64, @floatFromInt(sv_t.bytes + sv_m.bytes)) / (1024.0 * 1024.0), (sv_t.elapsed_s + sv_m.elapsed_s) * 1000.0,
                        });
                    }
                    pf_start = sys_ids.len;
                }
            } else {
                const loaded = try eng.loadPrefixState(snap_p, sys_ids);
                if (loaded.hit) {
                    pf_start = sys_ids.len;
                    outPrint("[janus] Restored JNKV0001 system state ({d} tok, {d:.1} MiB in {d:.1}ms)\n", .{
                        loaded.tokens, @as(f64, @floatFromInt(loaded.bytes)) / (1024.0 * 1024.0), loaded.elapsed_s * 1000.0,
                    });
                } else {
                    _ = try eng.prefillTokens(sys_ids, false);
                    const sv = eng.savePrefixState(snap_p, sys_ids) catch |err| blk: {
                        errPrint("[janus] syskv save warn: {s}\n", .{@errorName(err)});
                        break :blk q35.PrefixSnapResult{};
                    };
                    if (sv.hit) {
                        outPrint("[janus] Saved JNKV0001 system state ({d} tok, {d:.1} MiB in {d:.1}ms)\n", .{
                            sv.tokens, @as(f64, @floatFromInt(sv.bytes)) / (1024.0 * 1024.0), sv.elapsed_s * 1000.0,
                        });
                    }
                    pf_start = sys_ids.len;
                }
            }
        }
    }

    var logits = if (spec_sess) |*ss| blk: {
        if (pf_start > 0) {
            // Draft needs prefix [0..pf_start) synced (in case loaded from target snapshot), then ss.prefill handles [pf_start..]!
            if (draft_eng) |*de| {
                if (de.cur_pos != pf_start) {
                    de.resetState();
                    _ = try de.prefillTokens(prompt_ids[0..pf_start], false);
                }
            }
        }
        break :blk try ss.prefill(prompt_ids[pf_start..], true);
    } else if (mtp_sess) |*ms|
        try ms.prefill(alloc, prompt_ids[pf_start..], true)
    else
        try eng.prefillTokens(prompt_ids[pf_start..], true);
    const pf_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_pf0)) / 1.0e9;
    const ttft_ms = pf_s * 1000.0;
    const pf_toks = prompt_ids.len - pf_start;
    const pf_nvme_gib = @as(f64, @floatFromInt(eng.bytes_read)) / (1024.0 * 1024.0 * 1024.0);
    eng.resetStats();

    if (spec_sess != null or mtp_sess != null) {
        const PrintCtx = struct {
            alloc: std.mem.Allocator,
            tok: *hftok.HfTokenizer,
            in_think: bool,
            emitted_ids: std.ArrayList(u32) = .empty,
            record: bool,
            fn cb(raw: ?*anyopaque, next_tok: u32) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                if (self.record) try self.emitted_ids.append(self.alloc, next_tok);
                if (next_tok == q35.TOK_THINK_END) {
                    if (self.in_think) outPrint("\x1b[0m\n", .{});
                    self.in_think = false;
                } else if (next_tok == q35.TOK_THINK_START) {
                    self.in_think = true;
                    outPrint("\x1b[2m[thinking] ", .{});
                } else {
                    const piece = try self.tok.decodeToken(self.alloc, next_tok);
                    defer self.alloc.free(piece);
                    _ = std.c.write(1, piece.ptr, piece.len);
                }
                return true;
            }
        };
        var pctx = PrintCtx{ .alloc = alloc, .tok = &tok, .in_think = enable_thinking, .record = spec_opts.verify_exact };
        defer pctx.emitted_ids.deinit(alloc);
        if (pctx.in_think) outPrint("\x1b[2m[thinking] ", .{});

        const t_dec0 = roster.monotonicNs();
        const sr = if (mtp_sess) |*ms|
            try ms.generateFromLogits(alloc, logits, max_tokens, spec_opts.toSpecConfig(temp, seed), &pctx, PrintCtx.cb)
        else
            try spec_sess.?.generateFromLogits(alloc, logits, max_tokens, spec_opts.toSpecConfig(temp, seed), &pctx, PrintCtx.cb);
        if (pctx.in_think) outPrint("\x1b[0m", .{});

        const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_dec0)) / 1.0e9;
        const dec_tps = @as(f64, @floatFromInt(sr.emitted)) / @max(dec_s, 1.0e-6);
        const dec_io_s = @as(f64, @floatFromInt(sr.stats.verify_io_ns)) / 1.0e9;
        const ssd_gb_s = if (dec_io_s > 1.0e-6) (@as(f64, @floatFromInt(sr.stats.verify_bytes_read)) / 1.0e9) / dec_io_s else 0.0;
        const dec_gib_per_tok = if (sr.emitted > 0) (@as(f64, @floatFromInt(sr.stats.verify_bytes_read)) / (1024.0 * 1024.0 * 1024.0)) / @as(f64, @floatFromInt(sr.emitted)) else 0.0;
        const ms = telemetry.queryMemStats();
        outPrint(
            "\n---\n" ++
                "[janus] Prefill  : {d}/{d} toks in {d:.2}s ({d:.2} tok/s) | TTFT: {d:.1} ms | NVMe: {d:.2} GiB\n" ++
                "[janus] Decode   : {d} toks in {d:.2}s ({d:.2} tok/s | sweeps={d}, mean={d:.2} tok/sweep, accept={d:.1}% [{d}/{d}], waves={d}, d1_top1={d}/{d}, d1_tree={d}/{d}, draft={d:.2}s, verify={d:.2}s [io={d:.2}s, gpu={d:.2}s], rollback={d:.1}ms)\n" ++
                "[janus] Memory   : Peak RSS {d:.1} MiB | Physical Footprint {d:.1} MiB | Swaps {d}\n" ++
                "[janus] SSD I/O  : {d:.2} GB/s effective read | {d:.2} GiB/tok streamed\n",
            .{
                pf_toks, prompt_ids.len, pf_s, @as(f64, @floatFromInt(pf_toks)) / @max(pf_s, 1.0e-6), ttft_ms, pf_nvme_gib,
                sr.emitted, dec_s, dec_tps, sr.stats.sweeps, sr.stats.meanEmittedPerSweep(),
                sr.stats.acceptRate() * 100.0, sr.stats.total_accepted, sr.stats.total_drafted,
                sr.stats.draft_waves, sr.stats.depth1_top1_hits, sr.stats.sweeps, sr.stats.depth1_tree_hits, sr.stats.sweeps,
                @as(f64, @floatFromInt(sr.stats.draft_ns)) / 1.0e9,
                @as(f64, @floatFromInt(sr.stats.verify_ns)) / 1.0e9,
                dec_io_s,
                @as(f64, @floatFromInt(sr.stats.verify_gpu_ns)) / 1.0e9,
                @as(f64, @floatFromInt(sr.stats.rollback_ns)) / 1.0e6,
                ms.peakRssMiB(), ms.physFootprintMiB(), ms.rusage_swaps,
                ssd_gb_s, dec_gib_per_tok,
            },
        );

        if (spec_opts.spec_tol > 0.0) {
            outPrint("[janus] Bounded-KL Greedy: tol={d:.2} nats, tol_accepted={d}\n", .{ spec_opts.spec_tol, sr.stats.tol_accepted });
        }

        if (spec_opts.verify_exact and temp <= 1.0e-5 and spec_opts.spec_tol <= 0.0) {
            outPrint("[janus] Running dense greedy parity check ({d} tokens)...\n", .{pctx.emitted_ids.items.len});
            eng.resetState();
            var d_lg = try eng.prefillTokens(prompt_ids, true);
            var matched: usize = 0;
            var first_diff: ?usize = null;
            for (pctx.emitted_ids.items, 0..) |want, i| {
                const got = roster.argmaxSlice(d_lg);
                if (got == want) {
                    matched += 1;
                } else if (first_diff == null) {
                    first_diff = i;
                    outPrint("  [PARITY MISMATCH] pos={d}: spec={d} dense={d}\n", .{ i, want, got });
                }
                if (i + 1 < pctx.emitted_ids.items.len) d_lg = try eng.stepToken(got);
            }
            outPrint("[janus] Greedy Parity: {d}/{d} ({s})\n", .{
                matched, pctx.emitted_ids.items.len, if (matched == pctx.emitted_ids.items.len) "BIT-EXACT 100% MATCH" else "MISMATCH",
            });
            if (matched != pctx.emitted_ids.items.len) return error.SpecParityMismatch;
        }
        return;
    }

    var rng = std.Random.DefaultPrng.init(seed);
    const t_dec0 = roster.monotonicNs();
    var gen_count: usize = 0;
    var in_think = enable_thinking;
    if (in_think) outPrint("\x1b[2m[thinking] ", .{});

    for (0..max_tokens) |i| {
        if (eng.cur_pos >= max_seq) break;
        const next_tok = sampleLogits(logits, temp, &rng);
        gen_count += 1;
        if (isStopToken(eng.hdr.cfg, next_tok)) break;
        if (next_tok == q35.TOK_THINK_END) {
            if (in_think) outPrint("\x1b[0m\n", .{});
            in_think = false;
        } else if (next_tok == q35.TOK_THINK_START) {
            in_think = true;
            outPrint("\x1b[2m[thinking] ", .{});
        } else {
            const piece = try tok.decodeToken(alloc, next_tok);
            defer alloc.free(piece);
            _ = std.c.write(1, piece.ptr, piece.len);
        }
        if (i + 1 >= max_tokens or eng.cur_pos >= max_seq) break;
        logits = try eng.stepToken(next_tok);
    }
    if (in_think) outPrint("\x1b[0m", .{});

    const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_dec0)) / 1.0e9;
    const dec_tps = @as(f64, @floatFromInt(gen_count)) / @max(dec_s, 1.0e-6);
    const io_s = @as(f64, @floatFromInt(eng.io_ns)) / 1.0e9;
    const ssd_gb_s = if (io_s > 1.0e-6) (@as(f64, @floatFromInt(eng.bytes_read)) / 1.0e9) / io_s else 0.0;
    const dec_gib_per_tok = if (gen_count > 0) (@as(f64, @floatFromInt(eng.bytes_read)) / (1024.0 * 1024.0 * 1024.0)) / @as(f64, @floatFromInt(gen_count)) else 0.0;
    const ms = telemetry.queryMemStats();
    outPrint(
        "\n---\n" ++
            "[janus] Prefill  : {d}/{d} toks in {d:.2}s ({d:.2} tok/s) | TTFT: {d:.1} ms | NVMe: {d:.2} GiB\n" ++
            "[janus] Decode   : {d} toks in {d:.2}s ({d:.2} tok/s | io={d:.2}s, gpu={d:.2}s)\n" ++
            "[janus] Memory   : Peak RSS {d:.1} MiB | Physical Footprint {d:.1} MiB | Swaps {d}\n" ++
            "[janus] SSD I/O  : {d:.2} GB/s effective read | {d:.2} GiB/tok streamed\n",
        .{
            pf_toks, prompt_ids.len, pf_s, @as(f64, @floatFromInt(pf_toks)) / @max(pf_s, 1.0e-6), ttft_ms, pf_nvme_gib,
            gen_count, dec_s, dec_tps, io_s, @as(f64, @floatFromInt(eng.gpu_ns)) / 1.0e9,
            ms.peakRssMiB(), ms.physFootprintMiB(), ms.rusage_swaps,
            ssd_gb_s, dec_gib_per_tok,
        },
    );
}

fn runSpecBench(
    alloc: std.mem.Allocator,
    pack_path: []const u8,
    tok_path: []const u8,
    gpu_mib: usize,
    max_seq: usize,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    spec_opts: SpecCliOpts,
) !void {
    if (spec_opts.draft_path == null and spec_opts.mtp_path == null) {
        errPrint("spec-bench requires --mtp <head.jnsm> or --draft <drafter.jns>\n", .{});
        return error.InvalidArguments;
    }
    const hw = telemetry.queryHardware();
    var tok = try hftok.HfTokenizer.loadFromFile(alloc, tok_path);
    defer tok.deinit();

    var eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, pack_path, gpu_mib, max_seq, spec_opts.targetEngineOpts());
    defer eng.deinit();

    var draft_eng: ?q35.Qwen35MetalEngine = null;
    defer if (draft_eng) |*de| de.deinit();
    var spec_sess: ?q35.SpeculativeSession = null;
    if (spec_opts.draft_path) |dp| {
        draft_eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, dp, spec_opts.draft_gpu_mib, max_seq, spec_opts.draftEngineOpts());
        spec_sess = try q35.SpeculativeSession.init(&eng, &draft_eng.?, spec_opts.maxSpecB());
    }

    var mtp_head: ?mtp_mod.MtpHead = null;
    defer if (mtp_head) |*mh| mh.deinit();
    var mtp_sess: ?mtp_mod.MtpSpeculativeSession = null;
    if (spec_opts.mtp_path) |mp| {
        mtp_head = try mtp_mod.MtpHead.open(alloc, &eng, mp, spec_opts.maxSpecB());
        mtp_head.?.rope_pos_offset = spec_opts.mtp_pos_off;
        if (spec_sess) |*ss| {
            ss.attachMtpAnchor(mtp_head.?.asAnchor());
        } else {
            mtp_sess = try mtp_mod.MtpSpeculativeSession.init(&eng, &mtp_head.?, spec_opts.maxSpecB(), spec_opts.mtp_wave);
        }
    }

    const target_disk_gib = @as(f64, @floatFromInt(eng.hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const aux_gpu_sb = (if (draft_eng) |de| de.totalGpuMib() else 0.0) + (if (mtp_head) |mh| mh.gpu_mib else 0.0);
    outPrint(
        "\n=== JANUS 27B 4-DOMAIN SPECULATIVE BENCHMARK ===\n" ++
            "Hardware : {s} ({s}) | {d:.1} GiB Unified RAM | macOS {s}\n" ++
            "Target   : {s} ({d:.2} bpw, {d:.2} GiB disk, {d}/{d}L res, stream_lm={}, {d:.1} MiB GPU)\n",
        .{
            hw.chip(), hw.model(), hw.ramGiB(), hw.osVersion(),
            pathBasename(pack_path), eng.hdr.effectiveBpw(), target_disk_gib, eng.num_resident, eng.hdr.cfg.num_layers, eng.stream_lm_head, eng.totalGpuMib(),
        },
    );
    if (draft_eng) |*de| {
        const draft_disk_gib = @as(f64, @floatFromInt(de.hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0);
        outPrint(
            "Drafter  : {s} ({d:.2} bpw, {d:.2} GiB disk, {d}/{d}L res, {d:.1} MiB GPU) | Combined GPU={d:.1} MiB\n",
            .{
                pathBasename(spec_opts.draft_path.?), de.hdr.effectiveBpw(), draft_disk_gib, de.num_resident, de.hdr.cfg.num_layers, de.totalGpuMib(),
                eng.totalGpuMib() + aux_gpu_sb,
            },
        );
    }
    if (mtp_head) |*mh| {
        const mtp_disk_mib = @as(f64, @floatFromInt(mh.hdr.total_file_bytes)) / (1024.0 * 1024.0);
        outPrint(
            "MTP Head : {s} ({d:.2} bpw, {d:.1} MiB disk, {s}, pos_off={d}, {d:.1} MiB GPU) | Combined GPU={d:.1} MiB\n",
            .{
                pathBasename(spec_opts.mtp_path.?), mh.hdr.effectiveBpw(), mtp_disk_mib,
                if (spec_sess != null) "Dual-Stage Anchor d1/d2" else "1L Full-Attn",
                mh.rope_pos_offset, mh.gpu_mib, eng.totalGpuMib() + aux_gpu_sb,
            },
        );
    }
    outPrint(
        "Config   : K={d}, branches={d} (fork_p={d:.2}, budget={d}), min_p={d:.2}, temp={d:.2}, tol={d:.2}, max_tokens={d}\n\n",
        .{
            spec_opts.draft_k, spec_opts.tree_branches, spec_opts.fork_prob, spec_opts.tree_budget, spec_opts.draft_min_prob, temp, spec_opts.spec_tol, max_tokens,
        },
    );

    const Domain = struct { name: []const u8, think: bool, prompt: []const u8 };
    const domains = [_]Domain{
        .{
            .name = "1-Code",
            .think = false,
            .prompt = "Write a concise Zig 0.17 function `fn binarySearch(slice: []const i64, target: i64) ?usize` with zero allocations and include a short doc comment.",
        },
        .{
            .name = "2-Math",
            .think = false,
            .prompt = "Compute 37 * 43 step by step using the distributive property, then verify the result by checking modulo 9 and modulo 11.",
        },
        .{
            .name = "3-Prose",
            .think = false,
            .prompt = "In three crisp sentences, explain why unified memory on Apple Silicon paired with NVMe speculative batching turns a memory-bandwidth bottleneck into a throughput multiplier.",
        },
        .{
            .name = "4-Think",
            .think = true,
            .prompt = "A ring buffer has capacity 16 (power of two). If head=14 and tail=3 (mod 16), how many elements are in the buffer, and why does `(tail -% head) & (cap - 1)` work?",
        },
    };

    const sys_txt = try buildDefaultSystemPrompt(alloc, &eng, pack_path, max_seq);
    defer alloc.free(sys_txt);

    var tot_pf_toks: usize = 0;
    var tot_pf_s: f64 = 0.0;
    var tot_emitted: usize = 0;
    var tot_dec_s: f64 = 0.0;
    var tot_sweeps: usize = 0;
    var tot_drafted: usize = 0;
    var tot_accepted: usize = 0;
    var tot_draft_s: f64 = 0.0;
    var tot_ver_s: f64 = 0.0;
    var tot_io_s: f64 = 0.0;
    var tot_gpu_s: f64 = 0.0;
    var tot_rb_ms: f64 = 0.0;
    var tot_bytes: u64 = 0;
    var tot_alt_hits: usize = 0;
    var tot_alt_resc: usize = 0;
    var tot_tol_acc: usize = 0;
    var tot_waves: usize = 0;
    var tot_d1_top1: usize = 0;
    var tot_d1_tree: usize = 0;

    outPrint("{s:<10} | {s:>6} | {s:>8} | {s:>8} | {s:>7} | {s:>9} | {s:>7} | {s:>7} | {s:>7} | {s:>7}\n", .{
        "Domain", "Toks", "TTFT_ms", "tok/s", "Acc%", "Tok/Sweep", "Draft_s", "Ver_s", "IO_s", "GPU_s",
    });
    outPrint("-----------+--------+----------+----------+---------+-----------+---------+---------+---------+--------\n", .{});

    for (domains) |dom| {
        if (mtp_sess) |*ms| ms.resetState() else spec_sess.?.resetState();
        const msgs = [_]serve.ChatMessage{
            .{ .role = "system", .content = sys_txt },
            .{ .role = "user", .content = dom.prompt },
        };
        const formatted = try formatQwen35Messages(alloc, &msgs, dom.think);
        defer alloc.free(formatted);
        const prompt_ids = try tok.encode(alloc, formatted, null);
        defer alloc.free(prompt_ids);

        const t_pf0 = roster.monotonicNs();
        const init_lg = if (mtp_sess) |*ms|
            try ms.prefill(alloc, prompt_ids, true)
        else
            try spec_sess.?.prefill(prompt_ids, true);
        const pf_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_pf0)) / 1.0e9;
        tot_pf_toks += prompt_ids.len;
        tot_pf_s += pf_s;
        eng.resetStats();

        var sample_out: std.ArrayList(u8) = .empty;
        defer sample_out.deinit(alloc);
        const CapCtx = struct {
            a: std.mem.Allocator,
            t: *hftok.HfTokenizer,
            buf: *std.ArrayList(u8),
            cap: usize,
            fn cb(raw: ?*anyopaque, tk: u32) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(raw.?));
                if (self.buf.items.len < self.cap) {
                    const pc = try self.t.decodeToken(self.a, tk);
                    defer self.a.free(pc);
                    try self.buf.appendSlice(self.a, pc);
                }
                return true;
            }
        };
        var cctx = CapCtx{ .a = alloc, .t = &tok, .buf = &sample_out, .cap = if (spec_opts.print_outputs) 8192 else 160 };

        const t0 = roster.monotonicNs();
        const sr = if (mtp_sess) |*ms|
            try ms.generateFromLogits(alloc, init_lg, max_tokens, spec_opts.toSpecConfig(temp, seed), &cctx, CapCtx.cb)
        else
            try spec_sess.?.generateFromLogits(alloc, init_lg, max_tokens, spec_opts.toSpecConfig(temp, seed), &cctx, CapCtx.cb);
        const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t0)) / 1.0e9;
        const tps = @as(f64, @floatFromInt(sr.emitted)) / @max(dec_s, 1.0e-6);
        const d_s = @as(f64, @floatFromInt(sr.stats.draft_ns)) / 1.0e9;
        const v_s = @as(f64, @floatFromInt(sr.stats.verify_ns)) / 1.0e9;
        const io_s = @as(f64, @floatFromInt(sr.stats.verify_io_ns)) / 1.0e9;
        const g_s = @as(f64, @floatFromInt(sr.stats.verify_gpu_ns)) / 1.0e9;
        const rb_ms = @as(f64, @floatFromInt(sr.stats.rollback_ns)) / 1.0e6;

        outPrint("{s:<10} | {d:>6} | {d:>8.0} | {d:>8.2} | {d:>6.1}% | {d:>9.2} | {d:>7.2} | {d:>7.2} | {d:>7.2} | {d:>7.2}\n", .{
            dom.name, sr.emitted, pf_s * 1000.0, tps, sr.stats.acceptRate() * 100.0, sr.stats.meanEmittedPerSweep(), d_s, v_s, io_s, g_s,
        });
        if (spec_opts.print_outputs) {
            outPrint("  [OUT {s}] ", .{dom.name});
            writeAllFd(1, sample_out.items);
            writeAllFd(1, "\n");
        }

        tot_emitted += sr.emitted;
        tot_dec_s += dec_s;
        tot_sweeps += sr.stats.sweeps;
        tot_drafted += sr.stats.total_drafted;
        tot_accepted += sr.stats.total_accepted;
        tot_draft_s += d_s;
        tot_ver_s += v_s;
        tot_io_s += io_s;
        tot_gpu_s += g_s;
        tot_rb_ms += rb_ms;
        tot_bytes += sr.stats.verify_bytes_read;
        tot_alt_hits += sr.stats.alt_branch_hits;
        tot_alt_resc += sr.stats.alt_branch_rescued;
        tot_tol_acc += sr.stats.tol_accepted;
        tot_waves += sr.stats.draft_waves;
        tot_d1_top1 += sr.stats.depth1_top1_hits;
        tot_d1_tree += sr.stats.depth1_tree_hits;
    }

    const avg_pf_tps = @as(f64, @floatFromInt(tot_pf_toks)) / @max(tot_pf_s, 1.0e-6);
    const mean_ttft_ms = (tot_pf_s * 1000.0) / @as(f64, @floatFromInt(domains.len));
    const avg_tps = @as(f64, @floatFromInt(tot_emitted)) / @max(tot_dec_s, 1.0e-6);
    const avg_acc = if (tot_drafted > 0) @as(f64, @floatFromInt(tot_accepted)) * 100.0 / @as(f64, @floatFromInt(tot_drafted)) else 0.0;
    const avg_mps = if (tot_sweeps > 0) @as(f64, @floatFromInt(tot_emitted -| domains.len)) / @as(f64, @floatFromInt(tot_sweeps)) else 0.0;
    const gib_per_tok = if (tot_emitted > 0) (@as(f64, @floatFromInt(tot_bytes)) / (1024.0 * 1024.0 * 1024.0)) / @as(f64, @floatFromInt(tot_emitted)) else 0.0;
    const ssd_gb_s = if (tot_io_s > 1.0e-6) (@as(f64, @floatFromInt(tot_bytes)) / 1.0e9) / tot_io_s else 0.0;
    const ms = telemetry.queryMemStats();
    outPrint("-----------+--------+----------+----------+---------+-----------+---------+---------+---------+--------\n", .{});
    outPrint("{s:<10} | {d:>6} | {d:>8.0} | {d:>8.2} | {d:>6.1}% | {d:>9.2} | {d:>7.2} | {d:>7.2} | {d:>7.2} | {d:>7.2}\n\n", .{
        "OVERALL", tot_emitted, mean_ttft_ms, avg_tps, avg_acc, avg_mps, tot_draft_s, tot_ver_s, tot_io_s, tot_gpu_s,
    });
    outPrint("Prefill  : {d} toks in {d:.2}s ({d:.2} tok/s) | Mean TTFT: {d:.0} ms\n", .{ tot_pf_toks, tot_pf_s, avg_pf_tps, mean_ttft_ms });
    outPrint("Memory   : Peak RSS {d:.1} MiB | Physical Footprint {d:.1} MiB | Swaps {d}\n", .{ ms.peakRssMiB(), ms.physFootprintMiB(), ms.rusage_swaps });
    outPrint("SSD I/O  : {d:.2} GB/s effective read | {d:.2} GiB/tok streamed | Rollback total {d:.1} ms", .{ ssd_gb_s, gib_per_tok, tot_rb_ms });
    if (spec_opts.tree_branches >= 2) {
        outPrint(" | Fork-Tree alt hits={d} (+{d} rescued toks)", .{ tot_alt_hits, tot_alt_resc });
    }
    if (tot_sweeps > 0) {
        outPrint(" | waves={d} ({d:.1}/sw) | d1_top1={d:.1}% d1_tree={d:.1}%", .{
            tot_waves,
            @as(f64, @floatFromInt(tot_waves)) / @as(f64, @floatFromInt(tot_sweeps)),
            @as(f64, @floatFromInt(tot_d1_top1)) * 100.0 / @as(f64, @floatFromInt(tot_sweeps)),
            @as(f64, @floatFromInt(tot_d1_tree)) * 100.0 / @as(f64, @floatFromInt(tot_sweeps)),
        });
    }
    if (spec_opts.spec_tol > 0.0) {
        outPrint(" | Bounded-KL tol_acc={d} (tol={d:.2})", .{ tot_tol_acc, spec_opts.spec_tol });
    }
    outPrint("\n\n", .{});
}

fn runChat(
    alloc: std.mem.Allocator,
    pack_path: []const u8,
    tok_path: []const u8,
    gpu_mib: usize,
    max_seq: usize,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    init_think: bool,
    system_override: ?[]const u8,
    bare: bool,
    no_snap: bool,
    spec_opts: SpecCliOpts,
) !void {
    var tok = try hftok.HfTokenizer.loadFromFile(alloc, tok_path);
    defer tok.deinit();

    var eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, pack_path, gpu_mib, max_seq, spec_opts.targetEngineOpts());
    defer eng.deinit();

    var draft_eng: ?q35.Qwen35MetalEngine = null;
    defer if (draft_eng) |*de| de.deinit();
    var spec_sess: ?q35.SpeculativeSession = null;
    if (spec_opts.draft_path) |dp| {
        draft_eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, dp, spec_opts.draft_gpu_mib, max_seq, spec_opts.draftEngineOpts());
        spec_sess = try q35.SpeculativeSession.init(&eng, &draft_eng.?, spec_opts.maxSpecB());
    }

    var mtp_head: ?mtp_mod.MtpHead = null;
    defer if (mtp_head) |*mh| mh.deinit();
    var mtp_sess: ?mtp_mod.MtpSpeculativeSession = null;
    if (spec_opts.mtp_path) |mp| {
        mtp_head = try mtp_mod.MtpHead.open(alloc, &eng, mp, spec_opts.maxSpecB());
        mtp_head.?.rope_pos_offset = spec_opts.mtp_pos_off;
        if (spec_sess) |*ss| {
            ss.attachMtpAnchor(mtp_head.?.asAnchor());
        } else {
            mtp_sess = try mtp_mod.MtpSpeculativeSession.init(&eng, &mtp_head.?, spec_opts.maxSpecB(), spec_opts.mtp_wave);
        }
    }

    const sys_owned: ?[]u8 = if (bare)
        null
    else if (system_override) |so|
        try alloc.dupe(u8, so)
    else
        try buildDefaultSystemPrompt(alloc, &eng, pack_path, max_seq);
    defer if (sys_owned) |s| alloc.free(s);

    var think_on = init_think;
    var started_sys = false;
    var rng = std.Random.DefaultPrng.init(seed);

    outPrint(
        "{s} // JANUS CHAT | boot={d:.2}s | pack={s} ({d:.2} bpw)\n" ++
            "GPU={d:.1} MiB ({d}/{d} resident layers + Ping-Pong NVMe) | ctx={d} | think={} | temp={d:.2}\n",
        .{
            modelLabel(eng.hdr.cfg), eng.load_s, pathBasename(pack_path), eng.hdr.effectiveBpw(),
            eng.totalGpuMib(), eng.num_resident, eng.hdr.cfg.num_layers, max_seq, think_on, temp,
        },
    );
    if (draft_eng) |*de| {
        outPrint("Speculative Drafter: {s} ({d:.1} MiB, K={d}, branches={d}, budget={d}, min_p={d:.2}) | Combined GPU={d:.1} MiB\n", .{
            pathBasename(spec_opts.draft_path.?), de.totalGpuMib(), spec_opts.draft_k,
            spec_opts.tree_branches, spec_opts.tree_budget, spec_opts.draft_min_prob,
            eng.totalGpuMib() + de.totalGpuMib(),
        });
    }
    if (mtp_head) |*mh| {
        const aux_c = (if (draft_eng) |de| de.totalGpuMib() else 0.0) + mh.gpu_mib;
        outPrint("MTP Self-Drafter: {s} ({d:.1} MiB, {s}, K={d}, branches={d}, budget={d}) | Combined GPU={d:.1} MiB\n", .{
            pathBasename(spec_opts.mtp_path.?), mh.gpu_mib, if (spec_sess != null) "Dual-Stage Anchor" else "1L Full-Attn", spec_opts.draft_k,
            spec_opts.tree_branches, spec_opts.tree_budget, eng.totalGpuMib() + aux_c,
        });
    }
    outPrint("Commands: /think | /nothink | /clear | /stats | /quit\n\n", .{});

    while (true) {
        outPrint("you> ", .{});
        const maybe_ln = try readStdinLine(alloc);
        if (maybe_ln == null) break;
        const ln = maybe_ln.?;
        defer alloc.free(ln);
        const trimmed = std.mem.trim(u8, ln, " \t\r\n");
        if (trimmed.len == 0) continue;
        if (std.mem.eql(u8, trimmed, "/quit") or std.mem.eql(u8, trimmed, "/exit")) break;
        if (std.mem.eql(u8, trimmed, "/clear")) {
            eng.resetState();
            if (draft_eng) |*de| de.resetState();
            if (mtp_head) |*mh| mh.resetState();
            started_sys = false;
            outPrint("[{d}L GDN+KV state cleared]\n\n", .{eng.hdr.cfg.num_layers});
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/think")) {
            think_on = true;
            outPrint("[thinking ON]\n\n", .{});
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/nothink")) {
            think_on = false;
            outPrint("[thinking OFF]\n\n", .{});
            continue;
        }
        if (std.mem.eql(u8, trimmed, "/stats")) {
            outPrint("[pos={d}/{d} | GPU={d:.1} MiB ({d}/{d} resident) | think={}]\n\n", .{
                eng.cur_pos, max_seq, eng.totalGpuMib(), eng.num_resident, eng.hdr.cfg.num_layers, think_on,
            });
            continue;
        }

        const t_pf0 = roster.monotonicNs();
        if (!started_sys and sys_owned != null) {
            const sys_txt = try formatSysPrefix(alloc, sys_owned.?);
            defer alloc.free(sys_txt);
            const sys_ids = try tok.encode(alloc, sys_txt, null);
            defer alloc.free(sys_ids);
            if (mtp_head) |*mh| {
                var hit_snap = false;
                if (!no_snap) {
                    const snap_p = try std.fmt.allocPrint(alloc, "{s}.syskv", .{pack_path});
                    defer alloc.free(snap_p);
                    const mtp_snap_p = try std.fmt.allocPrint(alloc, "{s}.syskv", .{spec_opts.mtp_path.?});
                    defer alloc.free(mtp_snap_p);
                    const rt = try eng.loadPrefixState(snap_p, sys_ids);
                    const rm = if (rt.hit) try mh.loadPrefixState(mtp_snap_p, sys_ids) else q35.PrefixSnapResult{};
                    if (rt.hit and rm.hit) {
                        hit_snap = true;
                        outPrint("\x1b[2m[restored JNKV0001+JNMS0001 {d} tok in {d:.1}ms]\x1b[0m\n", .{ rt.tokens, (rt.elapsed_s + rm.elapsed_s) * 1000.0 });
                        if (draft_eng) |*de| {
                            if (de.cur_pos != sys_ids.len) {
                                de.resetState();
                                _ = try de.prefillTokens(sys_ids, false);
                            }
                        }
                    } else {
                        if (spec_sess) |*ss| {
                            ss.resetState();
                            _ = try ss.prefill(sys_ids, false);
                        } else {
                            mtp_sess.?.resetState();
                            _ = try mtp_sess.?.prefill(alloc, sys_ids, false);
                        }
                        _ = eng.savePrefixState(snap_p, sys_ids) catch |err| errPrint("[janus] syskv save warn: {s}\n", .{@errorName(err)});
                        _ = mh.savePrefixState(mtp_snap_p, sys_ids) catch |err| errPrint("[janus] mtp syskv save warn: {s}\n", .{@errorName(err)});
                        hit_snap = true;
                    }
                }
                if (!hit_snap) {
                    if (spec_sess) |*ss| {
                        _ = try ss.prefill(sys_ids, false);
                    } else {
                        _ = try mtp_sess.?.prefill(alloc, sys_ids, false);
                    }
                }
            } else {
                var hit_snap = false;
                if (!no_snap) {
                    const snap_p = try std.fmt.allocPrint(alloc, "{s}.syskv", .{pack_path});
                    defer alloc.free(snap_p);
                    const r = try eng.loadPrefixState(snap_p, sys_ids);
                    if (r.hit) {
                        hit_snap = true;
                        outPrint("\x1b[2m[restored JNKV0001 {d} tok in {d:.1}ms]\x1b[0m\n", .{ r.tokens, r.elapsed_s * 1000.0 });
                    } else {
                        _ = try eng.prefillTokens(sys_ids, false);
                        _ = eng.savePrefixState(snap_p, sys_ids) catch |err| errPrint("[janus] syskv save warn: {s}\n", .{@errorName(err)});
                        hit_snap = true;
                    }
                }
                if (!hit_snap) _ = try eng.prefillTokens(sys_ids, false);
                if (draft_eng) |*de| {
                    if (de.cur_pos != sys_ids.len) {
                        de.resetState();
                        _ = try de.prefillTokens(sys_ids, false);
                    }
                }
            }
            started_sys = true;
        }

        const turn_txt = if (think_on)
            try std.fmt.allocPrint(alloc, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n", .{trimmed})
        else
            try std.fmt.allocPrint(alloc, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{trimmed});
        defer alloc.free(turn_txt);
        const turn_ids = try tok.encode(alloc, turn_txt, null);
        defer alloc.free(turn_ids);
        if (eng.cur_pos + turn_ids.len + 4 >= max_seq) {
            outPrint("[context full; use /clear]\n\n", .{});
            continue;
        }

        var logits = if (spec_sess) |*ss|
            try ss.prefill(turn_ids, true)
        else if (mtp_sess) |*ms|
            try ms.prefill(alloc, turn_ids, true)
        else
            try eng.prefillTokens(turn_ids, true);
        const pf_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_pf0)) / 1.0e9;
        eng.resetStats();

        const t_dec0 = roster.monotonicNs();
        var gen_count: usize = 0;
        var in_think = think_on;
        if (in_think) outPrint("\x1b[2m[thinking] ", .{}) else outPrint("qwen27> ", .{});

        if (spec_sess != null or mtp_sess != null) {
            const ChatCtx = struct {
                alloc: std.mem.Allocator,
                tok: *hftok.HfTokenizer,
                in_think: bool,
                fn cb(raw: ?*anyopaque, next_tok: u32) anyerror!bool {
                    const self: *@This() = @ptrCast(@alignCast(raw.?));
                    if (next_tok == q35.TOK_THINK_END) {
                        if (self.in_think) outPrint("\x1b[0m\nqwen27> ", .{});
                        self.in_think = false;
                    } else if (next_tok == q35.TOK_THINK_START) {
                        self.in_think = true;
                        outPrint("\x1b[2m[thinking] ", .{});
                    } else {
                        const piece = try self.tok.decodeToken(self.alloc, next_tok);
                        defer self.alloc.free(piece);
                        _ = std.c.write(1, piece.ptr, piece.len);
                    }
                    return true;
                }
            };
            var cctx = ChatCtx{ .alloc = alloc, .tok = &tok, .in_think = in_think };
            const turn_seed = rng.random().int(u64);
            const sr = if (mtp_sess) |*ms|
                try ms.generateFromLogits(alloc, logits, max_tokens, spec_opts.toSpecConfig(temp, turn_seed), &cctx, ChatCtx.cb)
            else
                try spec_sess.?.generateFromLogits(alloc, logits, max_tokens, spec_opts.toSpecConfig(temp, turn_seed), &cctx, ChatCtx.cb);
            in_think = cctx.in_think;
            gen_count = sr.emitted;
            if (in_think) outPrint("\x1b[0m", .{});

            const close_ids = try tok.encode(alloc, "<|im_end|>\n", null);
            defer alloc.free(close_ids);
            var tail: std.ArrayList(u32) = .empty;
            defer tail.deinit(alloc);
            if (sr.last_pending_tok) |pt| try tail.append(alloc, pt);
            try tail.appendSlice(alloc, close_ids);
            if (eng.cur_pos + tail.items.len <= max_seq) {
                if (mtp_sess) |*ms|
                    _ = try ms.prefill(alloc, tail.items, false)
                else
                    _ = try spec_sess.?.prefill(tail.items, false);
            }

            const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_dec0)) / 1.0e9;
            const tps = @as(f64, @floatFromInt(gen_count)) / @max(dec_s, 1.0e-6);
            outPrint("\n\x1b[2m[prefill={d} tok ({d:.2}s) | gen={d} tok @ {d:.2} tok/s | accept={d:.1}% | mean={d:.2} tok/sweep | pos={d}/{d}]\x1b[0m\n\n", .{
                turn_ids.len, pf_s, gen_count, tps, sr.stats.acceptRate() * 100.0, sr.stats.meanEmittedPerSweep(), eng.cur_pos, max_seq,
            });
            continue;
        }

        for (0..max_tokens) |_| {
            if (eng.cur_pos + 2 >= max_seq) break;
            const next_tok = sampleLogits(logits, temp, &rng);
            gen_count += 1;
            if (isStopToken(eng.hdr.cfg, next_tok)) break;
            if (next_tok == q35.TOK_THINK_END) {
                if (in_think) outPrint("\x1b[0m\nqwen27> ", .{});
                in_think = false;
            } else if (next_tok == q35.TOK_THINK_START) {
                in_think = true;
                outPrint("\x1b[2m[thinking] ", .{});
            } else {
                const piece = try tok.decodeToken(alloc, next_tok);
                defer alloc.free(piece);
                _ = std.c.write(1, piece.ptr, piece.len);
            }
            logits = try eng.stepToken(next_tok);
        }
        if (in_think) outPrint("\x1b[0m", .{});
        // Close assistant turn in recurrent/KV state cleanly
        const close_ids = try tok.encode(alloc, "<|im_end|>\n", null);
        defer alloc.free(close_ids);
        if (eng.cur_pos + close_ids.len < max_seq) _ = try eng.prefillTokens(close_ids, false);

        const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_dec0)) / 1.0e9;
        const tps = @as(f64, @floatFromInt(gen_count)) / @max(dec_s, 1.0e-6);
        outPrint("\n\x1b[2m[prefill={d} tok ({d:.2}s) | gen={d} tok @ {d:.2} tok/s | pos={d}/{d}]\x1b[0m\n\n", .{
            turn_ids.len, pf_s, gen_count, tps, eng.cur_pos, max_seq,
        });
    }
}

fn runServe(
    alloc: std.mem.Allocator,
    pack_path: []const u8,
    tok_path: []const u8,
    host: []const u8,
    port: u16,
    gpu_mib: usize,
    max_seq: usize,
    default_max_tokens: usize,
    default_temp: f32,
    default_think: bool,
    system_override: ?[]const u8,
    bare: bool,
    no_snap: bool,
    spec_opts: SpecCliOpts,
) !void {
    var tok = try hftok.HfTokenizer.loadFromFile(alloc, tok_path);
    defer tok.deinit();

    var eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, pack_path, gpu_mib, max_seq, spec_opts.targetEngineOpts());
    defer eng.deinit();

    var draft_eng: ?q35.Qwen35MetalEngine = null;
    defer if (draft_eng) |*de| de.deinit();
    var spec_sess: ?q35.SpeculativeSession = null;
    if (spec_opts.draft_path) |dp| {
        draft_eng = try q35.Qwen35MetalEngine.openWithOpts(alloc, dp, spec_opts.draft_gpu_mib, max_seq, spec_opts.draftEngineOpts());
        spec_sess = try q35.SpeculativeSession.init(&eng, &draft_eng.?, spec_opts.maxSpecB());
    }

    var mtp_head: ?mtp_mod.MtpHead = null;
    defer if (mtp_head) |*mh| mh.deinit();
    var mtp_sess: ?mtp_mod.MtpSpeculativeSession = null;
    if (spec_opts.mtp_path) |mp| {
        mtp_head = try mtp_mod.MtpHead.open(alloc, &eng, mp, spec_opts.maxSpecB());
        mtp_head.?.rope_pos_offset = spec_opts.mtp_pos_off;
        if (spec_sess) |*ss| {
            ss.attachMtpAnchor(mtp_head.?.asAnchor());
        } else {
            mtp_sess = try mtp_mod.MtpSpeculativeSession.init(&eng, &mtp_head.?, spec_opts.maxSpecB(), spec_opts.mtp_wave);
        }
    }

    const default_sys: ?[]u8 = if (bare)
        null
    else if (system_override) |so|
        try alloc.dupe(u8, so)
    else
        try buildDefaultSystemPrompt(alloc, &eng, pack_path, max_seq);
    defer if (default_sys) |ds| alloc.free(ds);

    const ipv4 = try parseIpv4Host(host);
    const lfd = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
    if (lfd < 0) return error.SocketCreateFailed;
    defer _ = std.c.close(lfd);

    const one: c_int = 1;
    _ = std.c.setsockopt(lfd, std.c.SOL.SOCKET, std.c.SO.REUSEADDR, &one, @sizeOf(c_int));
    _ = std.c.setsockopt(lfd, std.c.SOL.SOCKET, SO_NOSIGPIPE_DARWIN, &one, @sizeOf(c_int));

    var addr = std.c.sockaddr.in{
        .port = std.mem.nativeToBig(u16, port),
        .addr = std.mem.nativeToBig(u32, ipv4),
    };
    if (std.c.bind(lfd, @ptrCast(&addr), @sizeOf(std.c.sockaddr.in)) != 0) return error.SocketBindFailed;
    if (std.c.listen(lfd, 16) != 0) return error.SocketListenFailed;

    const model_id = pathBasename(pack_path);
    const aux_gpu = (if (draft_eng) |de| de.totalGpuMib() else 0.0) + (if (mtp_head) |mh| mh.gpu_mib else 0.0);
    const tot_gpu = eng.totalGpuMib() + aux_gpu;
    outPrint(
        "{s} JANUS SERVE | http://{s}:{d}/v1 | model={s} ({d:.2} bpw) | boot={d:.2}s | GPU={d:.1} MiB ({d}/{d}L resident) | spec={} | mtp={} | think={}\n",
        .{ modelLabel(eng.hdr.cfg), host, port, model_id, eng.hdr.effectiveBpw(), eng.load_s, tot_gpu, eng.num_resident, eng.hdr.cfg.num_layers, spec_sess != null or mtp_sess != null, mtp_head != null, default_think },
    );

    const Conn = struct {
        fn handle(
            a: std.mem.Allocator,
            cfd: std.c.fd_t,
            eng_p: *q35.Qwen35MetalEngine,
            sess_p: ?*q35.SpeculativeSession,
            mtp_head_p: ?*mtp_mod.MtpHead,
            mtp_p: ?*mtp_mod.MtpSpeculativeSession,
            spec_o: SpecCliOpts,
            tok_p: *hftok.HfTokenizer,
            pack_p: []const u8,
            model_id_s: []const u8,
            default_sys_s: ?[]const u8,
            max_seq_u: usize,
            def_max_toks: usize,
            def_temp: f32,
            def_think: bool,
            no_snap_b: bool,
            req_seq_p: *u64,
            headers_sent_p: *bool,
        ) !void {
            const req = readHttpReq(a, cfd) catch |err| {
                errPrint("[janus serve] bad req: {s}\n", .{@errorName(err)});
                headers_sent_p.* = true;
                sendJsonHttp(a, cfd, "400 Bad Request", "{\"error\":{\"message\":\"malformed HTTP request\"}}");
                return;
            };
            defer a.free(req.raw);

            if (std.mem.eql(u8, req.method, "OPTIONS")) {
                headers_sent_p.* = true;
                const opt = "HTTP/1.1 204 No Content\r\nAllow: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n";
                sendAllFd(cfd, opt) catch |err| errPrint("[janus serve] opt err: {s}\n", .{@errorName(err)});
                return;
            }
            if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/health")) {
                const aux_m: f64 = (if (sess_p) |sp| sp.draft.totalGpuMib() else 0.0) + (if (mtp_head_p) |mh| mh.gpu_mib else 0.0);
                const has_spec = (sess_p != null or mtp_p != null);
                const hb = try std.fmt.allocPrint(
                    a,
                    "{{\"status\":\"ok\",\"harness\":\"janus\",\"model\":{f},\"arch\":\"qwen3_5_hybrid\",\"speculative\":{},\"mtp\":{},\"tree_branches\":{d},\"tree_budget\":{d},\"spec_tol\":{d:.2},\"stream_lm_head\":{},\"eff_bpw\":{d:.2},\"gpu_mib\":{d:.1},\"resident_layers\":{d},\"num_layers\":{d},\"ctx\":{d}}}",
                    .{ std.json.fmt(model_id_s, .{}), has_spec, mtp_head_p != null, if (has_spec) spec_o.tree_branches else @as(usize, 0), if (has_spec) spec_o.tree_budget else @as(usize, 0), spec_o.spec_tol, eng_p.stream_lm_head, eng_p.hdr.effectiveBpw(), eng_p.totalGpuMib() + aux_m, eng_p.num_resident, eng_p.hdr.cfg.num_layers, max_seq_u },
                );
                defer a.free(hb);
                headers_sent_p.* = true;
                sendJsonHttp(a, cfd, "200 OK", hb);
                return;
            }
            if (std.mem.eql(u8, req.method, "GET") and std.mem.eql(u8, req.path, "/v1/models")) {
                const mb = try std.fmt.allocPrint(
                    a,
                    "{{\"object\":\"list\",\"data\":[{{\"id\":{f},\"object\":\"model\",\"created\":{d},\"owned_by\":\"janus\"}}]}}",
                    .{ std.json.fmt(model_id_s, .{}), unixSec() },
                );
                defer a.free(mb);
                headers_sent_p.* = true;
                sendJsonHttp(a, cfd, "200 OK", mb);
                return;
            }
            if (std.mem.eql(u8, req.method, "POST") and std.mem.eql(u8, req.path, "/v1/chat/completions")) {
                var parsed = std.json.parseFromSlice(QwenChatReq, a, req.body, .{ .ignore_unknown_fields = true }) catch |err| {
                    errPrint("[janus serve] json err: {s}\n", .{@errorName(err)});
                    headers_sent_p.* = true;
                    sendJsonHttp(a, cfd, "400 Bad Request", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                    return;
                };
                defer parsed.deinit();
                const creq = parsed.value;
                if (creq.messages.len == 0) {
                    headers_sent_p.* = true;
                    sendJsonHttp(a, cfd, "400 Bad Request", "{\"error\":{\"message\":\"messages array is empty\"}}");
                    return;
                }
                const temp = creq.temperature orelse def_temp;
                if (!std.math.isFinite(temp) or temp < 0.0) {
                    headers_sent_p.* = true;
                    sendJsonHttp(a, cfd, "400 Bad Request", "{\"error\":{\"message\":\"temperature must be finite and >= 0\"}}");
                    return;
                }

                var has_sys = false;
                for (creq.messages) |m| {
                    if (std.mem.eql(u8, m.role, "system")) {
                        has_sys = true;
                        break;
                    }
                }
                var aug_msgs: ?[]serve.ChatMessage = null;
                defer if (aug_msgs) |am| a.free(am);
                const eff_msgs: []const serve.ChatMessage = if (!has_sys and default_sys_s != null) blk: {
                    const am = try a.alloc(serve.ChatMessage, creq.messages.len + 1);
                    am[0] = .{ .role = "system", .content = default_sys_s.? };
                    @memcpy(am[1..], creq.messages);
                    aug_msgs = am;
                    break :blk am;
                } else creq.messages;

                const think_on = creq.enable_thinking orelse def_think;
                const prompt_txt = try formatQwen35Messages(a, eff_msgs, think_on);
                defer a.free(prompt_txt);
                const prompt_ids = try tok_p.encode(a, prompt_txt, null);
                defer a.free(prompt_ids);
                if (prompt_ids.len == 0 or prompt_ids.len + 4 >= max_seq_u) {
                    headers_sent_p.* = true;
                    sendJsonHttp(a, cfd, "400 Bad Request", "{\"error\":{\"message\":\"prompt empty or exceeds max_seq\"}}");
                    return;
                }

                const t_pf0 = roster.monotonicNs();
                var pf_start: usize = 0;
                if (!has_sys and default_sys_s != null and !no_snap_b) {
                    const snap_p = try std.fmt.allocPrint(a, "{s}.syskv", .{pack_p});
                    defer a.free(snap_p);
                    const sys_txt = try formatSysPrefix(a, default_sys_s.?);
                    defer a.free(sys_txt);
                    const sys_ids = try tok_p.encode(a, sys_txt, null);
                    defer a.free(sys_ids);
                    if (sys_ids.len > 0 and prompt_ids.len > sys_ids.len and std.mem.eql(u32, prompt_ids[0..sys_ids.len], sys_ids)) {
                        if (mtp_head_p) |mh| {
                            const mtp_snap_p = try std.fmt.allocPrint(a, "{s}.syskv", .{spec_o.mtp_path.?});
                            defer a.free(mtp_snap_p);
                            const rt = try eng_p.loadPrefixState(snap_p, sys_ids);
                            const rm = if (rt.hit) try mh.loadPrefixState(mtp_snap_p, sys_ids) else q35.PrefixSnapResult{};
                            if (rt.hit and rm.hit) {
                                pf_start = sys_ids.len;
                            } else {
                                if (sess_p) |sp| {
                                    sp.resetState();
                                    _ = try sp.prefill(sys_ids, false);
                                } else {
                                    mtp_p.?.resetState();
                                    _ = try mtp_p.?.prefill(a, sys_ids, false);
                                }
                                _ = eng_p.savePrefixState(snap_p, sys_ids) catch |err| errPrint("[janus serve] syskv warn: {s}\n", .{@errorName(err)});
                                _ = mh.savePrefixState(mtp_snap_p, sys_ids) catch |err| errPrint("[janus serve] mtp syskv warn: {s}\n", .{@errorName(err)});
                                pf_start = sys_ids.len;
                            }
                        } else {
                            const r = try eng_p.loadPrefixState(snap_p, sys_ids);
                            if (r.hit) {
                                pf_start = sys_ids.len;
                            } else {
                                eng_p.resetState();
                                _ = try eng_p.prefillTokens(sys_ids, false);
                                _ = eng_p.savePrefixState(snap_p, sys_ids) catch |err| errPrint("[janus serve] syskv warn: {s}\n", .{@errorName(err)});
                                pf_start = sys_ids.len;
                            }
                        }
                    }
                }
                if (pf_start == 0) {
                    eng_p.resetState();
                    if (mtp_head_p) |mh| mh.resetState();
                    if (sess_p) |sp| sp.draft.resetState();
                }
                var logits = if (sess_p) |sp| blk: {
                    if (pf_start > 0 and sp.draft.cur_pos != pf_start) {
                        sp.draft.resetState();
                        _ = try sp.draft.prefillTokens(prompt_ids[0..pf_start], false);
                    }
                    break :blk try sp.prefill(prompt_ids[pf_start..], true);
                } else if (mtp_p) |mp|
                    try mp.prefill(a, prompt_ids[pf_start..], true)
                else
                    try eng_p.prefillTokens(prompt_ids[pf_start..], true);
                const pf_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_pf0)) / 1.0e9;
                eng_p.resetStats();

                const max_toks = creq.max_tokens orelse def_max_toks;
                var rng = std.Random.DefaultPrng.init(creq.seed orelse 42);
                const rid = req_seq_p.*;
                req_seq_p.* += 1;
                const created = unixSec();

                var think_buf: std.ArrayList(u8) = .empty;
                defer think_buf.deinit(a);
                var content_buf: std.ArrayList(u8) = .empty;
                defer content_buf.deinit(a);

                if (creq.stream) {
                    headers_sent_p.* = true;
                    const sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    sendAllFd(cfd, sse_hdr) catch |err| {
                        errPrint("[janus serve] sse hdr err: {s}\n", .{@errorName(err)});
                        return;
                    };
                }

                const t_dec0 = roster.monotonicNs();
                var gen_count: usize = 0;
                var in_think = think_on;
                var finish_reason: []const u8 = "length";
                var stream_ok = true;
                var spec_acc_pct: ?f64 = null;

                if (sess_p != null or mtp_p != null) {
                    const ServeCtx = struct {
                        a: std.mem.Allocator,
                        cfd: std.c.fd_t,
                        tok_p: *hftok.HfTokenizer,
                        model_id_s: []const u8,
                        rid: u64,
                        created: i64,
                        stream: bool,
                        in_think: bool,
                        stream_ok: bool = true,
                        think_buf: *std.ArrayList(u8),
                        content_buf: *std.ArrayList(u8),
                        fn cb(raw: ?*anyopaque, next_tok: u32) anyerror!bool {
                            const self: *@This() = @ptrCast(@alignCast(raw.?));
                            if (next_tok == q35.TOK_THINK_END) {
                                self.in_think = false;
                                return true;
                            }
                            if (next_tok == q35.TOK_THINK_START) {
                                self.in_think = true;
                                return true;
                            }
                            const piece = try self.tok_p.decodeToken(self.a, next_tok);
                            defer self.a.free(piece);
                            if (self.in_think) {
                                try self.think_buf.appendSlice(self.a, piece);
                                if (self.stream and self.stream_ok) {
                                    const rchunk = try std.fmt.allocPrint(
                                        self.a,
                                        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{f}}},\"finish_reason\":null}}]}}\n\n",
                                        .{ self.rid, self.created, std.json.fmt(self.model_id_s, .{}), std.json.fmt(piece, .{}) },
                                    );
                                    defer self.a.free(rchunk);
                                    sendAllFd(self.cfd, rchunk) catch |err| {
                                        errPrint("[janus serve] sse err: {s}\n", .{@errorName(err)});
                                        self.stream_ok = false;
                                    };
                                    if (!self.stream_ok) return false;
                                }
                            } else {
                                try self.content_buf.appendSlice(self.a, piece);
                                if (self.stream and self.stream_ok) {
                                    const chunk = try serve.formatSseDeltaChunk(self.a, self.rid, self.created, self.model_id_s, piece);
                                    defer self.a.free(chunk);
                                    sendAllFd(self.cfd, chunk) catch |err| {
                                        errPrint("[janus serve] sse err: {s}\n", .{@errorName(err)});
                                        self.stream_ok = false;
                                    };
                                    if (!self.stream_ok) return false;
                                }
                            }
                            return true;
                        }
                    };
                    var sctx = ServeCtx{
                        .a = a, .cfd = cfd, .tok_p = tok_p, .model_id_s = model_id_s,
                        .rid = rid, .created = created, .stream = creq.stream, .in_think = in_think,
                        .think_buf = &think_buf, .content_buf = &content_buf,
                    };
                    const sr = if (mtp_p) |mp|
                        try mp.generateFromLogits(a, logits, max_toks, spec_o.toSpecConfig(temp, creq.seed orelse 42), &sctx, ServeCtx.cb)
                    else
                        try sess_p.?.generateFromLogits(a, logits, max_toks, spec_o.toSpecConfig(temp, creq.seed orelse 42), &sctx, ServeCtx.cb);
                    gen_count = sr.emitted;
                    stream_ok = sctx.stream_ok;
                    if (sr.hit_eos) finish_reason = "stop";
                    spec_acc_pct = sr.stats.acceptRate() * 100.0;
                } else {
                    for (0..max_toks) |i| {
                        if (eng_p.cur_pos + 1 >= max_seq_u) break;
                        const next_tok = sampleLogits(logits, temp, &rng);
                        gen_count += 1;
                        if (isStopToken(eng_p.hdr.cfg, next_tok)) {
                            finish_reason = "stop";
                            break;
                        }
                        if (next_tok == q35.TOK_THINK_END) {
                            in_think = false;
                        } else if (next_tok == q35.TOK_THINK_START) {
                            in_think = true;
                        } else {
                            const piece = try tok_p.decodeToken(a, next_tok);
                            defer a.free(piece);
                            if (in_think) {
                                try think_buf.appendSlice(a, piece);
                                if (creq.stream and stream_ok) {
                                    const rchunk = try std.fmt.allocPrint(
                                        a,
                                        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{f}}},\"finish_reason\":null}}]}}\n\n",
                                        .{ rid, created, std.json.fmt(model_id_s, .{}), std.json.fmt(piece, .{}) },
                                    );
                                    defer a.free(rchunk);
                                    sendAllFd(cfd, rchunk) catch |err| {
                                        errPrint("[janus serve] sse err: {s}\n", .{@errorName(err)});
                                        stream_ok = false;
                                    };
                                    if (!stream_ok) break;
                                }
                            } else {
                                try content_buf.appendSlice(a, piece);
                                if (creq.stream and stream_ok) {
                                    const chunk = try serve.formatSseDeltaChunk(a, rid, created, model_id_s, piece);
                                    defer a.free(chunk);
                                    sendAllFd(cfd, chunk) catch |err| {
                                        errPrint("[janus serve] sse err: {s}\n", .{@errorName(err)});
                                        stream_ok = false;
                                    };
                                    if (!stream_ok) break;
                                }
                            }
                        }
                        if (i + 1 >= max_toks or eng_p.cur_pos + 1 >= max_seq_u) break;
                        logits = try eng_p.stepToken(next_tok);
                    }
                }

                const dec_s = @as(f64, @floatFromInt(roster.monotonicNs() -| t_dec0)) / 1.0e9;
                const tps = @as(f64, @floatFromInt(gen_count)) / @max(dec_s, 1.0e-6);

                if (creq.stream) {
                    if (stream_ok) {
                        const fin = try std.fmt.allocPrint(
                            a,
                            "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{f}}}]}}\n\ndata: [DONE]\n\n",
                            .{ rid, created, std.json.fmt(model_id_s, .{}), std.json.fmt(finish_reason, .{}) },
                        );
                        defer a.free(fin);
                        sendAllFd(cfd, fin) catch |err| errPrint("[janus serve] sse fin err: {s}\n", .{@errorName(err)});
                    }
                } else {
                    const body = try std.fmt.allocPrint(
                        a,
                        "{{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{f},\"reasoning_content\":{f}}},\"finish_reason\":{f}}}],\"usage\":{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d}}}}}",
                        .{
                            rid, created, std.json.fmt(model_id_s, .{}),
                            std.json.fmt(content_buf.items, .{}), std.json.fmt(think_buf.items, .{}),
                            std.json.fmt(finish_reason, .{}), prompt_ids.len, gen_count, prompt_ids.len + gen_count,
                        },
                    );
                    defer a.free(body);
                    headers_sent_p.* = true;
                    sendJsonHttp(a, cfd, "200 OK", body);
                }
                if (spec_acc_pct) |ap| {
                    outPrint("  [req #{d}] prompt={d} ({d:.2}s) | gen={d} @ {d:.2} tok/s (spec accept={d:.1}%)\n", .{ rid, prompt_ids.len, pf_s, gen_count, tps, ap });
                } else {
                    outPrint("  [req #{d}] prompt={d} ({d:.2}s) | gen={d} @ {d:.2} tok/s\n", .{ rid, prompt_ids.len, pf_s, gen_count, tps });
                }
                return;
            }
            headers_sent_p.* = true;
            sendJsonHttp(a, cfd, "404 Not Found", "{\"error\":{\"message\":\"endpoint not found\"}}");
        }
    };

    var req_seq: u64 = 1;
    while (true) {
        const cfd = std.c.accept(lfd, null, null);
        if (cfd < 0) continue;
        defer _ = std.c.close(cfd);
        _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, SO_NOSIGPIPE_DARWIN, &one, @sizeOf(c_int));
        var rcv_tv: std.c.timeval = .{ .sec = 15, .usec = 0 };
        var snd_tv: std.c.timeval = .{ .sec = 60, .usec = 0 };
        _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, std.c.SO.RCVTIMEO, &rcv_tv, @sizeOf(std.c.timeval));
        _ = std.c.setsockopt(cfd, std.c.SOL.SOCKET, std.c.SO.SNDTIMEO, &snd_tv, @sizeOf(std.c.timeval));

        var headers_sent = false;
        Conn.handle(
            alloc, cfd, &eng, if (spec_sess) |*sp| sp else null, if (mtp_head) |*mh| mh else null, if (mtp_sess) |*mp| mp else null, spec_opts, &tok, pack_path, model_id, default_sys,
            max_seq, default_max_tokens, default_temp, default_think, no_snap, &req_seq, &headers_sent,
        ) catch |err| {
            errPrint("[janus serve] request fault isolated: {s}\n", .{@errorName(err)});
            if (!headers_sent) {
                sendJsonHttp(alloc, cfd, "500 Internal Server Error", "{\"error\":{\"message\":\"internal inference error\"}}");
            }
        };
    }
}

fn printUsage() void {
    outPrint(
        "janus v{s} — 8 GB Apple Silicon 27B hybrid LLM streaming & tree-speculation engine\n\n" ++
            "Usage:\n" ++
            "  janus init       --config <config.json> --out <file.jns> [--preset q2_attn_q3|q2_had|q3_had|q4_had|q8|bf16]\n" ++
            "  janus pack-shard --pack <file.jns> --shard <shard.safetensors>\n" ++
            "  janus pack       --model <dir> --out <file.jns> [--preset q2_attn_q3]\n" ++
            "  janus pack-mtp   --config <config.json> --shard <shard.safetensors> --out <file.jnsm> [--preset q4_had|q4_fc8|q3_had|q8|bf16]\n" ++
            "  janus bench      [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--tokenizer <tok.json>] [--verify-exact] [--max-tokens 64] [--temp 0.0] [--prompt <text>]\n" ++
            "  janus spec-bench [--mtp <head.jnsm>] [--draft <drafter.jns>] [--pack <file.jns>] [--tokenizer <tok.json>] [--max-tokens 128] [--temp 0.0] [--print-outputs]\n" ++
            "  janus chat       [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--tokenizer <tok.json>] [--max-tokens 512] [--temp 0.0] [--think|--no-think]\n" ++
            "  janus serve      [--pack <file.jns>] [--mtp <head.jnsm>] [--draft <drafter.jns>] [--tokenizer <tok.json>] [--host 127.0.0.1] [--port 8081]\n" ++
            "  janus --version\n",
        .{VERSION},
    );
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.c_allocator;
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, alloc);
    defer args_it.deinit();
    _ = args_it.next(); // argv[0]

    const cmd = args_it.next() orelse {
        printUsage();
        return;
    };
    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h") or std.mem.eql(u8, cmd, "help")) {
        printUsage();
        return;
    }
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V") or std.mem.eql(u8, cmd, "version")) {
        outPrint("janus {s}\n", .{VERSION});
        return;
    }

    if (std.mem.eql(u8, cmd, "init")) {
        var cfg_p: ?[]const u8 = null;
        var out_p: ?[]const u8 = null;
        var preset: []const u8 = "q2_attn_q3";
        while (args_it.next()) |a| {
            if (std.mem.eql(u8, a, "--config")) cfg_p = args_it.next()
            else if (std.mem.eql(u8, a, "--out")) out_p = args_it.next()
            else if (std.mem.eql(u8, a, "--preset")) preset = args_it.next() orelse preset;
        }
        if (cfg_p == null or out_p == null) {
            errPrint("init requires --config and --out\n", .{});
            return error.InvalidArguments;
        }
        const hdr = try q35.initPackFile(alloc, cfg_p.?, out_p.?, preset);
        outPrint("[janus] Initialized {s} | preset={s} | layers={d} ({d} GDN + {d} Attn) | size={d:.2} GiB ({d:.2} bpw) | expected_tensors={d}\n", .{
            out_p.?, preset, hdr.cfg.num_layers, hdr.cfg.numGdnLayers(), hdr.cfg.numAttnLayers(),
            @as(f64, @floatFromInt(hdr.total_file_bytes)) / (1024.0 * 1024.0 * 1024.0),
            hdr.effectiveBpw(), hdr.expectedTensorCount(),
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "pack-shard")) {
        var pack_p: ?[]const u8 = null;
        var shard_p: ?[]const u8 = null;
        while (args_it.next()) |a| {
            if (std.mem.eql(u8, a, "--pack")) pack_p = args_it.next()
            else if (std.mem.eql(u8, a, "--shard")) shard_p = args_it.next();
        }
        if (pack_p == null or shard_p == null) {
            errPrint("pack-shard requires --pack and --shard\n", .{});
            return error.InvalidArguments;
        }
        const st_p = try q35.packShardIntoPack(alloc, pack_p.?, shard_p.?, true);
        outPrint("[janus] Packed shard {s} in {d:.1}s | +{d} tensors | total={d}/{d} ({s})\n", .{
            pathBasename(shard_p.?), st_p.elapsed_s, st_p.packed_in_shard, st_p.total_packed, st_p.expected_total,
            if (st_p.complete) "100% COMPLETE" else "in progress",
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "pack")) {
        var model_dir: ?[]const u8 = null;
        var out_p: ?[]const u8 = null;
        var preset: []const u8 = "q2_attn_q3";
        while (args_it.next()) |a| {
            if (std.mem.eql(u8, a, "--model")) model_dir = args_it.next()
            else if (std.mem.eql(u8, a, "--out")) out_p = args_it.next()
            else if (std.mem.eql(u8, a, "--preset")) preset = args_it.next() orelse preset;
        }
        if (model_dir == null or out_p == null) {
            errPrint("pack requires --model and --out\n", .{});
            return error.InvalidArguments;
        }
        const st_p = try q35.packDirToPack(alloc, model_dir.?, out_p.?, preset, true);
        outPrint("[janus] Packed {s} -> {s} in {d:.1}s | total={d}/{d} ({s})\n", .{
            model_dir.?, out_p.?, st_p.elapsed_s, st_p.total_packed, st_p.expected_total,
            if (st_p.complete) "100% COMPLETE" else "INCOMPLETE",
        });
        return;
    }

    if (std.mem.eql(u8, cmd, "pack-mtp")) {
        var cfg_p: ?[]const u8 = null;
        var shard_p: ?[]const u8 = null;
        var out_p: ?[]const u8 = null;
        var preset: []const u8 = "q4_had";
        while (args_it.next()) |a| {
            if (std.mem.eql(u8, a, "--config")) cfg_p = args_it.next()
            else if (std.mem.eql(u8, a, "--shard")) shard_p = args_it.next()
            else if (std.mem.eql(u8, a, "--out")) out_p = args_it.next()
            else if (std.mem.eql(u8, a, "--preset")) preset = args_it.next() orelse preset;
        }
        if (cfg_p == null or shard_p == null or out_p == null) {
            errPrint("pack-mtp requires --config, --shard, and --out\n", .{});
            return error.InvalidArguments;
        }
        const st_m = try mtp_mod.packMtpFromShard(alloc, cfg_p.?, shard_p.?, out_p.?, preset, true);
        outPrint("[janus] Packed MTP {s} -> {s} in {d:.2}s | preset={s} | {d:.1} MiB ({d:.2} bpw) | tensors={d}/{d} ({s})\n", .{
            pathBasename(shard_p.?), out_p.?, st_m.elapsed_s, preset,
            @as(f64, @floatFromInt(st_m.total_bytes)) / (1024.0 * 1024.0),
            st_m.effective_bpw, st_m.packed_tensors, st_m.expected_tensors,
            if (st_m.complete) "100% COMPLETE" else "INCOMPLETE",
        });
        if (!st_m.complete) return error.IncompleteMtpFile;
        return;
    }

    const def_dir = try defaultModelDir(alloc);
    defer alloc.free(def_dir);

    var pack_opt: ?[]const u8 = null;
    var tok_opt: ?[]const u8 = null;
    var prompt: []const u8 = "Write a concise Zig 0.17 function `fn binarySearch(slice: []const i64, target: i64) ?usize` with zero allocations and include a short doc comment.";
    var gpu_mib: usize = 3100;
    var max_seq: usize = 2048;
    var max_tokens: usize = if (std.mem.eql(u8, cmd, "bench")) 64 else if (std.mem.eql(u8, cmd, "spec-bench")) 128 else 512;
    var temp: f32 = 0.0;
    var seed: u64 = 42;
    var think_on = false;
    var bare = false;
    var no_snap = false;
    var system_override: ?[]const u8 = null;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8081;
    var spec_opts = SpecCliOpts{};
    var gpu_mib_explicit = false;
    var draft_gpu_explicit = false;

    while (args_it.next()) |a| {
        if (std.mem.eql(u8, a, "--pack")) pack_opt = args_it.next()
        else if (std.mem.eql(u8, a, "--tokenizer")) tok_opt = args_it.next()
        else if (std.mem.eql(u8, a, "--prompt")) prompt = args_it.next() orelse prompt
        else if (std.mem.eql(u8, a, "--gpu-mib")) {
            const val = args_it.next() orelse "auto";
            if (std.mem.eql(u8, val, "auto")) {
                gpu_mib_explicit = false;
            } else {
                gpu_mib = try std.fmt.parseInt(usize, val, 10);
                gpu_mib_explicit = true;
            }
        } else if (std.mem.eql(u8, a, "--max-seq") or std.mem.eql(u8, a, "--ctx")) max_seq = try std.fmt.parseInt(usize, args_it.next() orelse "2048", 10)
        else if (std.mem.eql(u8, a, "--max-tokens")) max_tokens = try std.fmt.parseInt(usize, args_it.next() orelse "64", 10)
        else if (std.mem.eql(u8, a, "--temp")) temp = try std.fmt.parseFloat(f32, args_it.next() orelse "0.0")
        else if (std.mem.eql(u8, a, "--seed")) seed = try std.fmt.parseInt(u64, args_it.next() orelse "42", 10)
        else if (std.mem.eql(u8, a, "--draft")) spec_opts.draft_path = args_it.next()
        else if (std.mem.eql(u8, a, "--mtp")) spec_opts.mtp_path = args_it.next()
        else if (std.mem.eql(u8, a, "--mtp-wave")) spec_opts.mtp_wave = try std.fmt.parseInt(usize, args_it.next() orelse "16", 10)
        else if (std.mem.eql(u8, a, "--mtp-pos-off")) spec_opts.mtp_pos_off = try std.fmt.parseInt(u32, args_it.next() orelse "0", 10)
        else if (std.mem.eql(u8, a, "--draft-k")) spec_opts.draft_k = try std.fmt.parseInt(usize, args_it.next() orelse "32", 10)
        else if (std.mem.eql(u8, a, "--draft-min-prob")) spec_opts.draft_min_prob = try std.fmt.parseFloat(f32, args_it.next() orelse "0.04")
        else if (std.mem.eql(u8, a, "--tree-branches")) spec_opts.tree_branches = try std.fmt.parseInt(usize, args_it.next() orelse "6", 10)
        else if (std.mem.eql(u8, a, "--fork-prob")) spec_opts.fork_prob = try std.fmt.parseFloat(f32, args_it.next() orelse "0.80")
        else if (std.mem.eql(u8, a, "--tree-budget")) spec_opts.tree_budget = try std.fmt.parseInt(usize, args_it.next() orelse "63", 10)
        else if (std.mem.eql(u8, a, "--spec-tol")) spec_opts.spec_tol = try std.fmt.parseFloat(f32, args_it.next() orelse "0.0")
        else if (std.mem.eql(u8, a, "--stream-lm-head")) spec_opts.stream_lm_head = true
        else if (std.mem.eql(u8, a, "--print-outputs")) spec_opts.print_outputs = true
        else if (std.mem.eql(u8, a, "--draft-gpu-mib")) {
            const val = args_it.next() orelse "auto";
            if (std.mem.eql(u8, val, "auto")) {
                draft_gpu_explicit = false;
            } else {
                spec_opts.draft_gpu_mib = try std.fmt.parseInt(usize, val, 10);
                draft_gpu_explicit = true;
            }
        } else if (std.mem.eql(u8, a, "--verify-exact")) spec_opts.verify_exact = true
        else if (std.mem.eql(u8, a, "--think")) think_on = true
        else if (std.mem.eql(u8, a, "--no-think")) think_on = false
        else if (std.mem.eql(u8, a, "--bare")) bare = true
        else if (std.mem.eql(u8, a, "--no-snap")) no_snap = true
        else if (std.mem.eql(u8, a, "--system")) system_override = args_it.next()
        else if (std.mem.eql(u8, a, "--host")) host = args_it.next() orelse host
        else if (std.mem.eql(u8, a, "--port")) port = try std.fmt.parseInt(u16, args_it.next() orelse "8081", 10)
        else {
            errPrint("Unknown argument: {s}\n", .{a});
            return error.InvalidArguments;
        }
    }
    if (!std.math.isFinite(temp) or temp < 0.0) {
        errPrint("Invalid --temp: must be finite and >= 0.0\n", .{});
        return error.InvalidArguments;
    }
    if (!std.math.isFinite(spec_opts.spec_tol) or spec_opts.spec_tol < 0.0 or spec_opts.spec_tol > 10.0) {
        errPrint("Invalid --spec-tol: must be in [0.0, 10.0]\n", .{});
        return error.InvalidArguments;
    }
    if (!std.math.isFinite(spec_opts.fork_prob) or spec_opts.fork_prob < 0.0 or spec_opts.fork_prob > 1.0) {
        errPrint("Invalid --fork-prob: must be in [0.0, 1.0]\n", .{});
        return error.InvalidArguments;
    }
    if (!std.math.isFinite(spec_opts.draft_min_prob) or spec_opts.draft_min_prob < 0.0 or spec_opts.draft_min_prob > 1.0) {
        errPrint("Invalid --draft-min-prob: must be in [0.0, 1.0]\n", .{});
        return error.InvalidArguments;
    }
    if (spec_opts.draft_k == 0 or spec_opts.tree_branches == 0 or (spec_opts.tree_branches >= 2 and spec_opts.tree_budget < 2)) {
        errPrint("Invalid speculative args: require --draft-k >= 1, --tree-branches >= 1, and --tree-budget >= 2 when tree_branches >= 2\n", .{});
        return error.InvalidArguments;
    }
    if (spec_opts.draft_path != null and spec_opts.mtp_path != null) {
        const dsz_mib: usize = @intCast(draftFileSizeBytes(alloc, spec_opts.draft_path.?) / (1024 * 1024));
        const msz_mib: usize = @intCast(draftFileSizeBytes(alloc, spec_opts.mtp_path.?) / (1024 * 1024));
        if (!draft_gpu_explicit) spec_opts.draft_gpu_mib = @max(@as(usize, 900), dsz_mib + 160);
        if (!gpu_mib_explicit) {
            const aux = (dsz_mib * 85 / 100) + msz_mib;
            gpu_mib = if (aux < 1100) @max(@as(usize, 1200), 2260 - aux) else 1200;
        }
    } else if (spec_opts.draft_path) |dp| {
        const dsz = draftFileSizeBytes(alloc, dp);
        const dsz_mib: usize = @intCast(dsz / (1024 * 1024));
        const is_4b_draft = (dsz > 1500 * 1024 * 1024);
        const is_large_draft = (dsz > 1100 * 1024 * 1024);
        if (is_4b_draft) {
            spec_opts.stream_lm_head = true;
            if (!draft_gpu_explicit) spec_opts.draft_gpu_mib = 2050;
            if (!gpu_mib_explicit) gpu_mib = 500; // 0/64 resident on 27B -> ~890 MiB target so combined stays <= 2.75 GiB!
        } else if (is_large_draft) {
            if (!draft_gpu_explicit) spec_opts.draft_gpu_mib = 1350;
            if (!gpu_mib_explicit) gpu_mib = 1200; // resident lm_head + 0/64L res -> ~2.57 GiB combined zero-swap
        } else {
            // Compact 2B (`q2_attn_q3` ~950 MiB disk / ~750 MiB GPU, or `q3_had` ~1065 MiB disk / ~865 MiB GPU) or 0.8B!
            if (!draft_gpu_explicit) spec_opts.draft_gpu_mib = @max(@as(usize, 900), dsz_mib + 160);
            if (!gpu_mib_explicit) {
                const draft_gpu_est = dsz_mib * 82 / 100;
                gpu_mib = if (draft_gpu_est < 1100) @max(@as(usize, 1200), 2260 - draft_gpu_est) else 1200;
            }
        }
    } else if (spec_opts.mtp_path) |mp| {
        const msz_mib: usize = @intCast(draftFileSizeBytes(alloc, mp) / (1024 * 1024));
        if (!gpu_mib_explicit) {
            // Keep Target + SpecVerifyBufs (~315 MiB) + MTP Head (~242 MiB at Q4_HAD) right at ~2.50 GiB zero-swap,
            // pinning ~6/64 Target layers resident in the ~880 MiB freed by replacing the 2B drafter!
            gpu_mib = if (msz_mib < 1040) @max(@as(usize, 1200), 2240 - msz_mib) else 1200;
        }
    }

    const pack_owned = if (pack_opt) |s| try alloc.dupe(u8, s) else try std.fmt.allocPrint(alloc, "{s}/q2_attn_q3.jns", .{def_dir});
    defer alloc.free(pack_owned);
    const tok_owned = if (tok_opt) |t| try alloc.dupe(u8, t) else try std.fmt.allocPrint(alloc, "{s}/tokenizer.json", .{def_dir});
    defer alloc.free(tok_owned);

    if (std.mem.eql(u8, cmd, "bench")) {
        try runBench(alloc, pack_owned, tok_owned, gpu_mib, max_seq, prompt, max_tokens, temp, seed, think_on, system_override, bare, no_snap, spec_opts);
        return;
    }
    if (std.mem.eql(u8, cmd, "spec-bench")) {
        try runSpecBench(alloc, pack_owned, tok_owned, gpu_mib, max_seq, max_tokens, temp, seed, spec_opts);
        return;
    }
    if (std.mem.eql(u8, cmd, "chat")) {
        try runChat(alloc, pack_owned, tok_owned, gpu_mib, max_seq, max_tokens, temp, seed, think_on, system_override, bare, no_snap, spec_opts);
        return;
    }
    if (std.mem.eql(u8, cmd, "serve")) {
        try runServe(alloc, pack_owned, tok_owned, host, port, gpu_mib, max_seq, max_tokens, temp, think_on, system_override, bare, no_snap, spec_opts);
        return;
    }
    errPrint("Unknown subcommand: {s}\n", .{cmd});
    return error.InvalidArguments;
}

test {
    _ = hftok;
    _ = roster;
    _ = serve;
    _ = q35;
    _ = mtp_mod;
    _ = q35.tree_spec;
}
