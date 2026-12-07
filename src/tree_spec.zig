// ============================================================================
// JANUS // src/tree_spec.zig
//
// Zero-dependency, std-only Heavy-Light DFS State-Stack Speculative Tree
// Compiler (`TreeSpec`) and Induced-Subforest Wave Compiler (`WaveGdnPlan`)
// for Hybrid Recurrent SSM + Full Attention Models (`B <= 128`, `W <= 8`).
//
// Core Theorem (Tight Stack Bound):
//   Sorting every node's children by ascending subtree size (lightest first,
//   heaviest last) and popping the parent's save slot before descending into
//   the heaviest child guarantees that every live pushed edge has subtree size
//   <= (parent - 1) / 2. Thus `k` live stack slots require root size
//   `N >= 2^(k + 1) - 1`, giving the exact tight upper bound:
//
//       max_stack <= floor(log2(B + 1)) - 1 <= 6   for ALL B <= 128
//
//   (achieved with equality on the 127-node complete binary tree).
//   Every node compiles to a single 1-byte recurrent VM opcode:
//       gdn_ops[id] = (save_slot << 4) | restore_slot
//   where `0xF` = no-op and `0xE` = restore read-only base state snapshot.
//
// Standalone verification:
//   zig test src/tree_spec.zig
// ============================================================================

const std = @import("std");

pub const MAX_PREFILL_BATCH: usize = 128;
pub const MAX_DRAFT_WAVE: usize = 16;
pub const LOGITS_TOPK: usize = 32;
pub const MAX_NODE_CHILDREN: usize = 8;

/// Exact tight heavy-light DFS stack depth upper bound for `B <= 128` (`floor(log2(B + 1)) - 1 <= 6`,
/// achieved with equality on the 127-node complete binary tree).
pub const GDN_TREE_STACK_SLOTS: usize = 6;

pub const NodeLogitSummary = extern struct {
    top_ids: [LOGITS_TOPK]u32,
    top_logits: [LOGITS_TOPK]f32,
    child_logits: [MAX_NODE_CHILDREN]f32,
    max_logit: f32,
    sum_exp_t1: f32,
    sum_exp_temp: f32,
    _pad: u32,
};

pub fn setAncBit(m: *[4]u32, idx: usize) void {
    m[idx >> 5] |= (@as(u32, 1) << @as(u5, @intCast(idx & 31)));
}

pub fn orAncMask(a: [4]u32, b: [4]u32) [4]u32 {
    return .{ a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3] };
}

/// General Arbitrary-Topology Speculative Tree (`B <= 128`) in heavy-light DFS preorder.
/// Heavy-light child ordering (smallest subtrees first, largest child last) mathematically
/// guarantees `max_stack <= floor(log2(B + 1)) - 1 <= 6` for EVERY possible tree of `B <= 128` nodes
/// (tight on the 127-node complete binary tree).
pub const TreeSpec = struct {
    num_nodes: u32 = 1,
    max_stack: u32 = 0,
    parent: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0xFF),
    depth: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0),
    gdn_ops: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0xFF),
    anc_mask: [MAX_PREFILL_BATCH][4]u32 align(16) = @splat(.{ 0, 0, 0, 0 }),
    is_top1: [MAX_PREFILL_BATCH]bool = @splat(true),

    pub fn buildFromParents(
        raw_toks: []const u32,
        raw_parents: []const u8,
        raw_is_top1: ?[]const bool,
        out_toks: []u32,
    ) !TreeSpec {
        const N = raw_toks.len;
        if (N == 0 or N > MAX_PREFILL_BATCH or raw_parents.len != N or out_toks.len < N) return error.InvalidBatchSize;
        if (raw_parents[0] != 0xFF) return error.InvalidBatchSize;
        for (1..N) |i| {
            if (raw_parents[i] >= i) return error.InvalidBatchSize;
        }

        // 1. Compute subtree sizes bottom-up and build per-node child lists
        var sub_sz: [MAX_PREFILL_BATCH]u8 = @splat(1);
        var child_cnt: [MAX_PREFILL_BATCH]u8 = @splat(0);
        var children: [MAX_PREFILL_BATCH][MAX_PREFILL_BATCH]u8 = undefined;
        for (1..N) |i| {
            const p = raw_parents[i];
            children[p][child_cnt[p]] = @intCast(i);
            child_cnt[p] += 1;
        }
        var ri: usize = N;
        while (ri > 1) {
            ri -= 1;
            sub_sz[raw_parents[ri]] += sub_sz[ri];
        }

        // 2. Sort each node's children by ASCENDING subtree size (heavy-light DFS -> max_stack <= 6!)
        for (0..N) |u| {
            const cnt: usize = child_cnt[u];
            if (cnt <= 1) continue;
            for (1..cnt) |j| {
                const key = children[u][j];
                const key_sz = sub_sz[key];
                var k: usize = j;
                while (k > 0 and sub_sz[children[u][k - 1]] > key_sz) : (k -= 1) {
                    children[u][k] = children[u][k - 1];
                }
                children[u][k] = key;
            }
        }

        // 3. Emit DFS preorder with exact GDN stack bytecode (`restore_slot` low nibble, `save_slot` high nibble)
        var ts = TreeSpec{ .num_nodes = @intCast(N) };
        const DfsWalk = struct {
            ts: *TreeSpec,
            raw_toks: []const u32,
            raw_is_top1: ?[]const bool,
            out_toks: []u32,
            child_cnt: *const [MAX_PREFILL_BATCH]u8,
            children: *const [MAX_PREFILL_BATCH][MAX_PREFILL_BATCH]u8,
            next_id: usize = 0,
            sp: usize = 0,
            max_sp: usize = 0,

            fn visit(self: *@This(), orig_u: usize, new_p: u8, depth: u8, rst_slot: u8) !void {
                const id = self.next_id;
                self.next_id += 1;
                self.out_toks[id] = self.raw_toks[orig_u];
                self.ts.parent[id] = new_p;
                self.ts.depth[id] = depth;
                var m: [4]u32 = if (new_p == 0xFF) .{ 0, 0, 0, 0 } else self.ts.anc_mask[new_p];
                setAncBit(&m, id);
                self.ts.anc_mask[id] = m;
                self.ts.is_top1[id] = if (self.raw_is_top1) |t1| t1[orig_u] else true;

                const cnt: usize = self.child_cnt[orig_u];
                var sv_slot: u8 = 0xF;
                if (cnt >= 2) {
                    if (self.sp >= GDN_TREE_STACK_SLOTS) return error.InvalidBatchSize;
                    sv_slot = @intCast(self.sp);
                    self.sp += 1;
                    if (self.sp > self.max_sp) self.max_sp = self.sp;
                }
                self.ts.gdn_ops[id] = (sv_slot << 4) | (rst_slot & 0x0F);

                for (0..cnt) |ci| {
                    const orig_c = self.children[orig_u][ci];
                    var child_rst: u8 = 0xF;
                    if (cnt >= 2 and ci > 0) {
                        child_rst = sv_slot;
                        if (ci + 1 == cnt) self.sp -= 1;
                    }
                    try self.visit(orig_c, @intCast(id), depth + 1, child_rst);
                }
            }
        };

        var walk = DfsWalk{
            .ts = &ts,
            .raw_toks = raw_toks,
            .raw_is_top1 = raw_is_top1,
            .out_toks = out_toks,
            .child_cnt = &child_cnt,
            .children = &children,
        };
        try walk.visit(0, 0xFF, 0, 0xF);
        if (walk.next_id != N or walk.sp != 0) return error.InvalidBatchSize;
        ts.max_stack = @intCast(walk.max_sp);
        return ts;
    }
};

/// Minimal induced heavy-light DFS forest for Batched Multi-Node Wave Drafting (`1 <= W <= 8`).
/// Every root child of `base_pos` starts with `rst = 0xE` (restoring from read-only `gdn_states_bak`),
/// replay-only ancestors have `wave_out_idx = 0xFF`, and wave nodes write `gdn_out[wave_out_idx]`.
pub const WaveGdnPlan = struct {
    num_nodes: u32 = 0,
    max_stack: u32 = 0,
    dfs_parent: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0xFF),
    orig_slot: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0),
    wave_out_idx: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0xFF),
    gdn_ops: [MAX_PREFILL_BATCH]u8 align(4) = @splat(0xFF),

    pub fn build(
        exp_parent_slot: []const u8,
        total_slots: usize,
        wave_slots: []const u8,
    ) !WaveGdnPlan {
        const W = wave_slots.len;
        if (W == 0 or W > MAX_DRAFT_WAVE or total_slots == 0 or total_slots > MAX_PREFILL_BATCH or exp_parent_slot.len < total_slots) {
            return error.InvalidBatchSize;
        }
        var active: [MAX_PREFILL_BATCH]bool = @splat(false);
        var wave_map: [MAX_PREFILL_BATCH]u8 = @splat(0xFF);
        for (wave_slots, 0..) |sl, wi| {
            if (sl >= total_slots or wave_map[sl] != 0xFF) return error.InvalidBatchSize;
            wave_map[sl] = @intCast(wi);
            var cur: usize = sl;
            var hops: usize = 0;
            while (true) {
                active[cur] = true;
                const p = exp_parent_slot[cur];
                if (p == 0xFF) break;
                if (p >= cur or hops >= MAX_PREFILL_BATCH) return error.InvalidBatchSize;
                cur = p;
                hops += 1;
            }
        }

        var root_cnt: usize = 0;
        var root_children: [MAX_PREFILL_BATCH]u8 = undefined;
        var child_cnt: [MAX_PREFILL_BATCH]u8 = @splat(0);
        var children: [MAX_PREFILL_BATCH][MAX_PREFILL_BATCH]u8 = undefined;
        var sub_sz: [MAX_PREFILL_BATCH]u8 = @splat(0);
        var active_total: usize = 0;

        for (0..total_slots) |s| {
            if (!active[s]) continue;
            active_total += 1;
            sub_sz[s] = 1;
            const p = exp_parent_slot[s];
            if (p == 0xFF) {
                root_children[root_cnt] = @intCast(s);
                root_cnt += 1;
            } else {
                children[p][child_cnt[p]] = @intCast(s);
                child_cnt[p] += 1;
            }
        }
        var ri: usize = total_slots;
        while (ri > 0) {
            ri -= 1;
            if (!active[ri]) continue;
            const p = exp_parent_slot[ri];
            if (p != 0xFF) sub_sz[p] += sub_sz[ri];
        }

        for (0..total_slots) |s| {
            const cnt: usize = child_cnt[s];
            if (cnt <= 1) continue;
            for (1..cnt) |j| {
                const key = children[s][j];
                const key_sz = sub_sz[key];
                var k: usize = j;
                while (k > 0 and sub_sz[children[s][k - 1]] > key_sz) : (k -= 1) {
                    children[s][k] = children[s][k - 1];
                }
                children[s][k] = key;
            }
        }

        var plan = WaveGdnPlan{ .num_nodes = @intCast(active_total) };
        const DfsWalk = struct {
            plan: *WaveGdnPlan,
            wave_map: *const [MAX_PREFILL_BATCH]u8,
            child_cnt: *const [MAX_PREFILL_BATCH]u8,
            children: *const [MAX_PREFILL_BATCH][MAX_PREFILL_BATCH]u8,
            next_id: usize = 0,
            sp: usize = 0,
            max_sp: usize = 0,

            fn visit(self: *@This(), sl: usize, new_p: u8, rst_slot: u8) !void {
                const id = self.next_id;
                self.next_id += 1;
                self.plan.dfs_parent[id] = new_p;
                self.plan.orig_slot[id] = @intCast(sl);
                self.plan.wave_out_idx[id] = self.wave_map[sl];

                const cnt: usize = self.child_cnt[sl];
                var sv_slot: u8 = 0xF;
                if (cnt >= 2) {
                    if (self.sp >= GDN_TREE_STACK_SLOTS) return error.InvalidBatchSize;
                    sv_slot = @intCast(self.sp);
                    self.sp += 1;
                    if (self.sp > self.max_sp) self.max_sp = self.sp;
                }
                self.plan.gdn_ops[id] = (sv_slot << 4) | (rst_slot & 0x0F);

                for (0..cnt) |ci| {
                    const c_sl = self.children[sl][ci];
                    var child_rst: u8 = 0xF;
                    if (cnt >= 2 and ci > 0) {
                        child_rst = sv_slot;
                        if (ci + 1 == cnt) self.sp -= 1;
                    }
                    try self.visit(c_sl, @intCast(id), child_rst);
                }
            }
        };

        var walk = DfsWalk{
            .plan = &plan,
            .wave_map = &wave_map,
            .child_cnt = &child_cnt,
            .children = &children,
        };
        for (0..root_cnt) |r| {
            try walk.visit(root_children[r], 0xFF, 0xE);
        }
        if (walk.next_id != active_total or walk.sp != 0) return error.InvalidBatchSize;
        plan.max_stack = @intCast(walk.max_sp);
        return plan;
    }
};

test "QWEN35-TREESPEC-PROPERTY: tight <= 6 heavy-light stack bound + bytecode state-machine across 640 random trees & adversarial binary splits" {
    const BASE_STATE: u32 = 0xFFFF_FFFF;

    const verifyTreeSpec = struct {
        fn check(raw_toks: []const u32, raw_parents: []const u8, expected_exact_stack: ?u32) !void {
            const N = raw_toks.len;
            var dfs_toks: [MAX_PREFILL_BATCH]u32 = undefined;
            const ts = try TreeSpec.buildFromParents(raw_toks, raw_parents, null, dfs_toks[0..N]);
            try std.testing.expectEqual(@as(u32, @intCast(N)), ts.num_nodes);
            try std.testing.expect(ts.max_stack <= GDN_TREE_STACK_SLOTS);
            if (expected_exact_stack) |want| {
                try std.testing.expectEqual(want, ts.max_stack);
            }

            // Simulate exact GPU restore-before-step / save-after-step stack machine on `gdn_ops`.
            var cur_state: u32 = BASE_STATE;
            var stack_slots: [GDN_TREE_STACK_SLOTS]u32 = @splat(0xDEAD_BEEF);
            for (0..N) |id| {
                const op = ts.gdn_ops[id];
                const rst = op & 0x0F;
                const sv = (op >> 4) & 0x0F;
                if (rst != 0xF) {
                    try std.testing.expect(rst < GDN_TREE_STACK_SLOTS);
                    cur_state = stack_slots[rst];
                }
                const expected_parent: u32 = if (ts.parent[id] == 0xFF) BASE_STATE else ts.parent[id];
                try std.testing.expectEqual(expected_parent, cur_state);

                // Step recurrent state for node `id`, then save if `sv != 0xF`.
                cur_state = @intCast(id);
                if (sv != 0xF) {
                    try std.testing.expect(sv < GDN_TREE_STACK_SLOTS);
                    stack_slots[sv] = cur_state;
                }

                // Verify ancestor bitmask matches exact parent chain.
                var exp_mask: [4]u32 = .{ 0, 0, 0, 0 };
                var anc: usize = id;
                while (true) {
                    setAncBit(&exp_mask, anc);
                    if (ts.parent[anc] == 0xFF) break;
                    try std.testing.expect(ts.parent[anc] < anc);
                    anc = ts.parent[anc];
                }
                try std.testing.expectEqual(exp_mask, ts.anc_mask[id]);
            }
        }
    };

    // 1. Adversarial complete binary trees (exact tightness proof: N = 2^(k+1) - 1 forces max_stack == k!).
    const tight_cases = [_]struct { n: usize, want: u32 }{
        .{ .n = 1, .want = 0 },
        .{ .n = 3, .want = 1 },
        .{ .n = 7, .want = 2 },
        .{ .n = 15, .want = 3 },
        .{ .n = 31, .want = 4 },
        .{ .n = 63, .want = 5 },
        .{ .n = 127, .want = 6 },
        .{ .n = 128, .want = 6 },
    };
    var toks_buf: [MAX_PREFILL_BATCH]u32 = undefined;
    var par_buf: [MAX_PREFILL_BATCH]u8 = undefined;
    for (0..MAX_PREFILL_BATCH) |i| toks_buf[i] = @intCast(1000 + i);

    for (tight_cases) |tc| {
        par_buf[0] = 0xFF;
        for (1..tc.n) |i| par_buf[i] = @intCast((i - 1) / 2);
        try verifyTreeSpec.check(toks_buf[0..tc.n], par_buf[0..tc.n], tc.want);
    }

    // 1b. Exhaustive 128th-node attachment: hanging node 127 off EVERY node 0..126 of the perfect 127-node binary tree must still fit in 6!
    par_buf[0] = 0xFF;
    for (1..127) |i| par_buf[i] = @intCast((i - 1) / 2);
    for (0..127) |p| {
        par_buf[127] = @intCast(p);
        try verifyTreeSpec.check(toks_buf[0..128], par_buf[0..128], 6);
    }

    // 2. Randomized property test across ALL N in 1..128 (5 distinct tree shapes per N = 640 trees).
    var rng = std.Random.DefaultPrng.init(0x5A8A_0741_7265_6536);
    const rand = rng.random();
    for (1..MAX_PREFILL_BATCH + 1) |n| {
        for (0..5) |shape| {
            par_buf[0] = 0xFF;
            for (1..n) |i| {
                par_buf[i] = switch (shape) {
                    0 => @intCast(rand.uintLessThan(usize, i)),
                    1 => @intCast((i - 1) / 2),
                    2 => if (rand.uintLessThan(u8, 4) == 0) @intCast(rand.uintLessThan(usize, i)) else 0,
                    3 => if (rand.uintLessThan(u8, 3) == 0) @intCast(rand.uintLessThan(usize, i)) else @intCast(i - 1),
                    else => blk: {
                        const lo = i -| 6;
                        break :blk @intCast(lo + rand.uintLessThan(usize, i - lo));
                    },
                };
            }
            try verifyTreeSpec.check(toks_buf[0..n], par_buf[0..n], null);
        }
    }

    // 3. Induced-subforest `WaveGdnPlan.build` property test (128 random waves across `1..8` frontier nodes).
    for (0..128) |_| {
        const total: usize = 8 + rand.uintLessThan(usize, MAX_PREFILL_BATCH - 7);
        for (0..total) |s| {
            if (s == 0 or rand.uintLessThan(u8, 6) == 0) {
                par_buf[s] = 0xFF;
            } else {
                par_buf[s] = @intCast(rand.uintLessThan(usize, s));
            }
        }
        const W: usize = 1 + rand.uintLessThan(usize, @min(MAX_DRAFT_WAVE, total));
        var wave_slots: [MAX_DRAFT_WAVE]u8 = undefined;
        var used: [MAX_PREFILL_BATCH]bool = @splat(false);
        var wi: usize = 0;
        while (wi < W) {
            const pick = rand.uintLessThan(usize, total);
            if (!used[pick]) {
                used[pick] = true;
                wave_slots[wi] = @intCast(pick);
                wi += 1;
            }
        }
        const plan = try WaveGdnPlan.build(par_buf[0..total], total, wave_slots[0..W]);
        try std.testing.expect(plan.max_stack <= GDN_TREE_STACK_SLOTS);

        // Simulate `k_q35_gdn_recur_wave` stack machine (`0xE` restores `BASE_STATE`, `0..5` restores stack).
        var cur_state: u32 = BASE_STATE;
        var stack_slots: [GDN_TREE_STACK_SLOTS]u32 = @splat(0xDEAD_BEEF);
        var seen_wave: [MAX_DRAFT_WAVE]bool = @splat(false);
        for (0..plan.num_nodes) |id| {
            const op = plan.gdn_ops[id];
            const rst = op & 0x0F;
            const sv = (op >> 4) & 0x0F;
            if (rst == 0xE) {
                cur_state = BASE_STATE;
            } else if (rst != 0xF) {
                try std.testing.expect(rst < GDN_TREE_STACK_SLOTS);
                cur_state = stack_slots[rst];
            }
            const exp_p: u32 = if (plan.dfs_parent[id] == 0xFF) BASE_STATE else plan.dfs_parent[id];
            try std.testing.expectEqual(exp_p, cur_state);

            cur_state = @intCast(id);
            if (sv != 0xF) {
                try std.testing.expect(sv < GDN_TREE_STACK_SLOTS);
                stack_slots[sv] = cur_state;
            }
            const w_out = plan.wave_out_idx[id];
            if (w_out != 0xFF) {
                try std.testing.expect(w_out < W);
                try std.testing.expect(!seen_wave[w_out]);
                seen_wave[w_out] = true;
            }
        }
        for (0..W) |k| try std.testing.expect(seen_wave[k]);
    }
}
