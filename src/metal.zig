// ============================================================================
// JANUS // src/metal.zig
//
// Zero-header, zero-Swift Apple Metal + Objective-C runtime FFI over
// `dlopen` and `objc_msgSend` for Zig 0.17 (`aarch64-macos`).
// ============================================================================

const std = @import("std");

pub const Id = ?*anyopaque;
pub const MTLSize = extern struct { w: usize, h: usize, d: usize };

// MTLResourceOptions
pub const STORAGE_SHARED: usize = 0; // MTLResourceStorageModeShared | MTLResourceCPUCacheModeDefaultCache
pub const HAZARD_UNTRACKED: usize = 1 << 8; // MTLResourceHazardTrackingModeUntracked

// MTLMutability (MTLPipeline.h: Default = 0, Mutable = 1, Immutable = 2)
pub const MUTABILITY_DEFAULT: usize = 0;
pub const MUTABILITY_MUTABLE: usize = 1;
pub const MUTABILITY_IMMUTABLE: usize = 2;

pub const PsoConfig = struct {
    max_threads_per_tg: usize = 256,
    multiple_of_simd: bool = true,
    immutable_buf_mask: u32 = 0,
};

// MTLLanguageVersion constants: (major << 16) | minor
pub const MSL_3_0: usize = (3 << 16) | 0;
pub const MSL_3_1: usize = (3 << 16) | 1;
pub const MSL_3_2: usize = (3 << 16) | 2;
pub const MSL_4_0: usize = (4 << 16) | 0;

pub const HotSels = struct {
    commandBuffer: Id,
    computeCommandEncoder: Id,
    setComputePipelineState: Id,
    setBuffer: Id,
    setBytes: Id,
    dispatchThreadgroups: Id,
    endEncoding: Id,
    commit: Id,
    waitUntilCompleted: Id,
    status: Id,
    retain: Id,
    release: Id,
};

var rt: struct {
    msgSend: *const anyopaque,
    getClass: *const fn ([*:0]const u8) callconv(.c) Id,
    selReg: *const fn ([*:0]const u8) callconv(.c) Id,
    poolPush: *const fn () callconv(.c) ?*anyopaque,
    poolPop: *const fn (?*anyopaque) callconv(.c) void,
    createDevice: *const fn () callconv(.c) Id,
} = undefined;
pub var sels: HotSels = undefined;
var is_loaded: bool = false;

fn resolveSym(comptime T: type, handle: *anyopaque, symbol: [*:0]const u8) !T {
    const raw = std.c.dlsym(handle, symbol) orelse return error.SymbolMissing;
    return @ptrCast(@alignCast(raw));
}

pub fn loadRuntime() !void {
    if (is_loaded) return;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return error.ObjcLoadFailed;
    const metal = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return error.MetalLoadFailed;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true });
    rt = .{
        .msgSend = try resolveSym(*const anyopaque, objc, "objc_msgSend"),
        .getClass = try resolveSym(*const fn ([*:0]const u8) callconv(.c) Id, objc, "objc_getClass"),
        .selReg = try resolveSym(*const fn ([*:0]const u8) callconv(.c) Id, objc, "sel_registerName"),
        .poolPush = try resolveSym(*const fn () callconv(.c) ?*anyopaque, objc, "objc_autoreleasePoolPush"),
        .poolPop = try resolveSym(*const fn (?*anyopaque) callconv(.c) void, objc, "objc_autoreleasePoolPop"),
        .createDevice = try resolveSym(*const fn () callconv(.c) Id, metal, "MTLCreateSystemDefaultDevice"),
    };
    sels = .{
        .commandBuffer = rt.selReg("commandBuffer"),
        .computeCommandEncoder = rt.selReg("computeCommandEncoder"),
        .setComputePipelineState = rt.selReg("setComputePipelineState:"),
        .setBuffer = rt.selReg("setBuffer:offset:atIndex:"),
        .setBytes = rt.selReg("setBytes:length:atIndex:"),
        .dispatchThreadgroups = rt.selReg("dispatchThreadgroups:threadsPerThreadgroup:"),
        .endEncoding = rt.selReg("endEncoding"),
        .commit = rt.selReg("commit"),
        .waitUntilCompleted = rt.selReg("waitUntilCompleted"),
        .status = rt.selReg("status"),
        .retain = rt.selReg("retain"),
        .release = rt.selReg("release"),
    };
    is_loaded = true;
}

pub fn poolPush() ?*anyopaque {
    return rt.poolPush();
}

pub fn poolPop(pool: ?*anyopaque) void {
    rt.poolPop(pool);
}

pub fn cls(name: [*:0]const u8) Id {
    return rt.getClass(name);
}

pub fn sel(name: [*:0]const u8) Id {
    return rt.selReg(name);
}

pub fn msgSel(comptime R: type, receiver: Id, s: Id, args: anytype) R {
    const ArgsType = @TypeOf(args);
    const fields = @typeInfo(ArgsType).@"struct".field_types;
    return switch (fields.len) {
        0 => @as(*const fn (Id, Id) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s),
        1 => @as(*const fn (Id, Id, fields[0]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0]),
        2 => @as(*const fn (Id, Id, fields[0], fields[1]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0], args[1]),
        3 => @as(*const fn (Id, Id, fields[0], fields[1], fields[2]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0], args[1], args[2]),
        4 => @as(*const fn (Id, Id, fields[0], fields[1], fields[2], fields[3]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0], args[1], args[2], args[3]),
        5 => @as(*const fn (Id, Id, fields[0], fields[1], fields[2], fields[3], fields[4]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0], args[1], args[2], args[3], args[4]),
        6 => @as(*const fn (Id, Id, fields[0], fields[1], fields[2], fields[3], fields[4], fields[5]) callconv(.c) R, @ptrCast(@alignCast(rt.msgSend)))(receiver, s, args[0], args[1], args[2], args[3], args[4], args[5]),
        else => @compileError("Unsupported objc_msgSend arity"),
    };
}

pub fn msg(comptime R: type, receiver: Id, selector: [*:0]const u8, args: anytype) R {
    return msgSel(R, receiver, sel(selector), args);
}

pub fn nsString(utf8: [*:0]const u8) Id {
    return msg(Id, cls("NSString"), "stringWithUTF8String:", .{utf8});
}

pub fn errorText(err_obj: Id) []const u8 {
    if (err_obj == null) return "(nil NSError)";
    const desc = msg(Id, err_obj, "localizedDescription", .{});
    if (desc == null) return "(no localizedDescription)";
    const cstr = msg(?[*:0]const u8, desc, "UTF8String", .{}) orelse return "(null UTF8String)";
    return std.mem.span(cstr);
}

pub fn release(obj: Id) void {
    if (obj != null) msgSel(void, obj, sels.release, .{});
}

pub fn applyPsoConfigToDescriptor(pdesc: Id, cfg: PsoConfig) void {
    msg(void, pdesc, "setMaxTotalThreadsPerThreadgroup:", .{cfg.max_threads_per_tg});
    msg(void, pdesc, "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:", .{cfg.multiple_of_simd});
    if (cfg.immutable_buf_mask != 0) {
        if (msg(Id, pdesc, "buffers", .{})) |bufs| {
            var m: u32 = cfg.immutable_buf_mask;
            while (m != 0) : (m &= m - 1) {
                const b_idx: usize = @ctz(m);
                if (msg(Id, bufs, "objectAtIndexedSubscript:", .{b_idx})) |bdesc| {
                    msg(void, bdesc, "setMutability:", .{MUTABILITY_IMMUTABLE});
                }
            }
        }
    }
}

pub const Pipeline = struct {
    pso: Id,
    simd_width: usize,
    max_threads_per_tg: usize,
    static_tg_mem_bytes: usize,
    multiple_of_simd: bool = true,
    immutable_buf_mask: u32 = 0,

    pub fn deinit(self: *Pipeline) void {
        release(self.pso);
        self.* = undefined;
    }
};

pub const SharedBuffer = struct {
    buf: Id,
    bytes: []u8,
    options: usize,

    pub fn deinit(self: *SharedBuffer) void {
        release(self.buf);
        self.* = undefined;
    }

    pub fn gpuAddress(self: *const SharedBuffer) u64 {
        if (self.buf == null) return 0;
        return msg(u64, self.buf, "gpuAddress", .{});
    }
};

pub const MetalContext = struct {
    dev: Id,
    queue: Id,

    pub fn initDefault() !MetalContext {
        try loadRuntime();
        const pool = poolPush();
        defer poolPop(pool);
        const dev = rt.createDevice() orelse return error.NoMetalDevice;
        errdefer release(dev);
        const queue = msg(Id, dev, "newCommandQueue", .{}) orelse return error.NoCommandQueue;
        return .{ .dev = dev, .queue = queue };
    }

    pub fn deinit(self: *MetalContext) void {
        release(self.queue);
        release(self.dev);
        self.* = .{ .dev = null, .queue = null };
    }

    pub fn compileLibrary(self: *const MetalContext, msl_src_z: [*:0]const u8, lang_version: ?usize, err_out: ?*[]u8) !Id {
        var opts: Id = null;
        if (lang_version) |ver| {
            opts = msg(Id, cls("MTLCompileOptions"), "new", .{});
            msg(void, opts, "setLanguageVersion:", .{ver});
        }
        defer release(opts);

        var ns_err: Id = null;
        const lib = msg(Id, self.dev, "newLibraryWithSource:options:error:", .{ nsString(msl_src_z), opts, &ns_err });
        if (lib == null) {
            const txt = errorText(ns_err);
            if (err_out) |out_slice| {
                const n: usize = @min(txt.len, out_slice.*.len);
                @memcpy(out_slice.*[0..n], txt[0..n]);
                out_slice.* = out_slice.*[0..n];
            } else {
                std.debug.print("Metal compile error: {s}\n", .{txt});
            }
            return error.MetalCompileFailed;
        }
        return lib;
    }

    pub fn createPipelineCfgErr(self: *const MetalContext, lib: Id, fn_name: [*:0]const u8, cfg: PsoConfig, err_out: ?*[]u8) !Pipeline {
        const pool = poolPush();
        defer poolPop(pool);

        const func = msg(Id, lib, "newFunctionWithName:", .{nsString(fn_name)}) orelse {
            if (err_out) |out_slice| {
                const msg_txt = "Metal function not found in compiled library";
                const n: usize = @min(msg_txt.len, out_slice.*.len);
                @memcpy(out_slice.*[0..n], msg_txt[0..n]);
                out_slice.* = out_slice.*[0..n];
            }
            return error.MetalFunctionNotFound;
        };
        defer release(func);

        const pdesc = msg(Id, cls("MTLComputePipelineDescriptor"), "new", .{}) orelse return error.MetalPipelineFailed;
        defer release(pdesc);
        msg(void, pdesc, "setComputeFunction:", .{func});
        applyPsoConfigToDescriptor(pdesc, cfg);

        var ns_err: Id = null;
        var pso: Id = null;
        if (msg(bool, self.dev, "respondsToSelector:", .{sel("newComputePipelineStateWithDescriptor:error:")})) {
            pso = msg(Id, self.dev, "newComputePipelineStateWithDescriptor:error:", .{ pdesc, &ns_err });
        } else {
            pso = msg(
                Id,
                self.dev,
                "newComputePipelineStateWithDescriptor:options:reflection:error:",
                .{ pdesc, @as(usize, 0), @as(?*Id, null), &ns_err },
            );
        }
        if (pso == null) {
            const txt = errorText(ns_err);
            if (err_out) |out_slice| {
                const n: usize = @min(txt.len, out_slice.*.len);
                @memcpy(out_slice.*[0..n], txt[0..n]);
                out_slice.* = out_slice.*[0..n];
            } else {
                std.debug.print("Metal PSO error ({s}): {s}\n", .{ std.mem.span(fn_name), txt });
            }
            return error.MetalPipelineFailed;
        }
        return .{
            .pso = pso,
            .simd_width = msg(usize, pso, "threadExecutionWidth", .{}),
            .max_threads_per_tg = msg(usize, pso, "maxTotalThreadsPerThreadgroup", .{}),
            .static_tg_mem_bytes = msg(usize, pso, "staticThreadgroupMemoryLength", .{}),
            .multiple_of_simd = cfg.multiple_of_simd,
            .immutable_buf_mask = cfg.immutable_buf_mask,
        };
    }

    pub fn createPipelineCfg(self: *const MetalContext, lib: Id, fn_name: [*:0]const u8, cfg: PsoConfig) !Pipeline {
        return self.createPipelineCfgErr(lib, fn_name, cfg, null);
    }

    pub fn createPipeline(self: *const MetalContext, lib: Id, fn_name: [*:0]const u8) !Pipeline {
        return self.createPipelineCfg(lib, fn_name, .{
            .max_threads_per_tg = 256,
            .multiple_of_simd = true,
            .immutable_buf_mask = 0,
        });
    }

    pub fn allocSharedBufferOpts(self: *const MetalContext, byte_len: usize, options: usize) !SharedBuffer {
        const buf = msg(Id, self.dev, "newBufferWithLength:options:", .{ byte_len, options }) orelse return error.MetalBufferAllocFailed;
        const raw_ptr = msg(?[*]u8, buf, "contents", .{}) orelse {
            release(buf);
            return error.MetalBufferNoContents;
        };
        return .{
            .buf = buf,
            .bytes = raw_ptr[0..byte_len],
            .options = options,
        };
    }

    pub fn allocSharedBuffer(self: *const MetalContext, byte_len: usize) !SharedBuffer {
        return self.allocSharedBufferOpts(byte_len, STORAGE_SHARED | HAZARD_UNTRACKED);
    }
};
