// ============================================================================
// JANUS // src/telemetry.zig
//
// Zero-dependency macOS hardware, memory footprint, and swap telemetry over
// `sysctlbyname`, `getrusage`, and Mach `task_info(TASK_VM_INFO)`.
// ============================================================================

const std = @import("std");
const builtin = @import("builtin");

pub const HardwareInfo = struct {
    chip_buf: [128]u8 = @splat(0),
    chip_len: usize = 0,
    model_buf: [64]u8 = @splat(0),
    model_len: usize = 0,
    os_buf: [64]u8 = @splat(0),
    os_len: usize = 0,
    ram_bytes: u64 = 0,

    pub fn chip(self: *const HardwareInfo) []const u8 {
        return if (self.chip_len > 0) self.chip_buf[0..self.chip_len] else "Apple Silicon";
    }

    pub fn model(self: *const HardwareInfo) []const u8 {
        return if (self.model_len > 0) self.model_buf[0..self.model_len] else "Mac";
    }

    pub fn osVersion(self: *const HardwareInfo) []const u8 {
        return if (self.os_len > 0) self.os_buf[0..self.os_len] else "unknown";
    }

    pub fn ramGiB(self: *const HardwareInfo) f64 {
        return @as(f64, @floatFromInt(self.ram_bytes)) / (1024.0 * 1024.0 * 1024.0);
    }
};

pub const MemStats = struct {
    peak_rss_bytes: u64 = 0,
    resident_bytes: u64 = 0,
    resident_peak_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
    phys_footprint_peak_bytes: u64 = 0,
    swapins: i64 = 0,
    rusage_swaps: i64 = 0,

    pub fn peakRssMiB(self: MemStats) f64 {
        return @as(f64, @floatFromInt(self.peak_rss_bytes)) / (1024.0 * 1024.0);
    }

    pub fn physFootprintMiB(self: MemStats) f64 {
        const b = if (self.phys_footprint_peak_bytes > 0) self.phys_footprint_peak_bytes else self.phys_footprint_bytes;
        return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
    }

    pub fn physFootprintCurMiB(self: MemStats) f64 {
        return @as(f64, @floatFromInt(self.phys_footprint_bytes)) / (1024.0 * 1024.0);
    }
};

const is_macos = (builtin.os.tag == .macos);

extern "c" fn sysctlbyname(
    name: [*:0]const u8,
    oldp: ?*anyopaque,
    oldlenp: *usize,
    newp: ?*const anyopaque,
    newlen: usize,
) c_int;

extern "c" fn mach_task_self() u32;
extern "c" fn task_info(
    target_task: u32,
    flavor: c_int,
    task_info_out: [*]u32,
    task_info_out_cnt: *u32,
) c_int;

const TASK_VM_INFO: c_int = 22;
const TASK_VM_INFO_COUNT: u32 = 93; // 372 bytes (packed natural_t words on Darwin arm64)

fn readSysctlStr(name: [*:0]const u8, dst: []u8) usize {
    if (!is_macos) return 0;
    var len: usize = dst.len;
    if (sysctlbyname(name, dst.ptr, &len, null, 0) != 0 or len == 0) return 0;
    var end = @min(len, dst.len);
    while (end > 0 and (dst[end - 1] == 0 or dst[end - 1] == '\n' or dst[end - 1] == '\r')) {
        end -= 1;
    }
    return end;
}

fn readSysctlU64(name: [*:0]const u8) u64 {
    if (!is_macos) return 0;
    var val: u64 = 0;
    var len: usize = @sizeOf(u64);
    if (sysctlbyname(name, &val, &len, null, 0) != 0) return 0;
    return val;
}

pub fn queryHardware() HardwareInfo {
    var hw = HardwareInfo{};
    hw.chip_len = readSysctlStr("machdep.cpu.brand_string", &hw.chip_buf);
    hw.model_len = readSysctlStr("hw.model", &hw.model_buf);
    hw.os_len = readSysctlStr("kern.osproductversion", &hw.os_buf);
    hw.ram_bytes = readSysctlU64("hw.memsize");
    return hw;
}

pub fn queryMemStats() MemStats {
    var ms = MemStats{};
    if (!is_macos) return ms;

    var ru: std.c.rusage = std.mem.zeroes(std.c.rusage);
    if (std.c.getrusage(std.c.rusage.SELF, &ru) == 0) {
        // On Darwin, ru_maxrss is in bytes.
        if (ru.maxrss > 0) ms.peak_rss_bytes = @intCast(ru.maxrss);
        ms.rusage_swaps = ru.nswap;
    }

    var words: [TASK_VM_INFO_COUNT]u32 = @splat(0);
    var cnt: u32 = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, &words, &cnt) == 0) {
        const raw: [*]const u8 = @ptrCast(&words);
        const bytes_avail: usize = @as(usize, cnt) * 4;
        if (bytes_avail >= 32) {
            ms.resident_bytes = std.mem.readInt(u64, raw[16..24], .little);
            ms.resident_peak_bytes = std.mem.readInt(u64, raw[24..32], .little);
        }
        if (bytes_avail >= 152) {
            ms.phys_footprint_bytes = std.mem.readInt(u64, raw[144..152], .little);
        }
        if (bytes_avail >= 176) {
            const pk = std.mem.readInt(i64, raw[168..176], .little);
            if (pk > 0) ms.phys_footprint_peak_bytes = @intCast(pk);
        }
        if (bytes_avail >= 356) {
            ms.swapins = std.mem.readInt(i64, raw[348..356], .little);
        }
    }
    return ms;
}

test "telemetry hardware and memory probes return sane values on macOS" {
    if (!is_macos) return;
    const hw = queryHardware();
    try std.testing.expect(hw.ram_bytes >= 1024 * 1024 * 1024);
    try std.testing.expect(hw.chip().len > 0);
    try std.testing.expect(hw.osVersion().len > 0);

    const ms = queryMemStats();
    try std.testing.expect(ms.peak_rss_bytes > 0);
    try std.testing.expect(ms.phys_footprint_bytes > 0);
    try std.testing.expect(ms.physFootprintMiB() > 0.0);
}
