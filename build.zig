const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = optimize != .debug,
        .link_libc = true,
    });
    exe_mod.addAnonymousImport("janus_metal_msl", .{
        .root_source_file = b.path("shaders/janus_metal.metal"),
    });

    const exe = b.addExecutable(.{
        .name = "janus",
        .root_module = exe_mod,
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run Janus (8 GB Apple Silicon 27B hybrid LLM streaming engine)").dependOn(&run_cmd.step);

    // Pure-CPU CI unit tests (quantization, FWHT-64, TreeSpec 640-tree stack bound,
    // KV/GDN bounds, container memory-budget invariants, BPE tokenizer, safetensors, HTTP/SSE).
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    test_mod.addAnonymousImport("janus_metal_msl", .{
        .root_source_file = b.path("shaders/janus_metal.metal"),
    });
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    b.step("test", "Run pure unit tests (quantization, TreeSpec, KV/GDN & streaming invariants)").dependOn(&b.addRunArtifact(unit_tests).step);

    // Full Apple Silicon Metal GPU-vs-CPU parity & streaming engine tests.
    const metal_test_mod = b.createModule(.{
        .root_source_file = b.path("src/engine.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    metal_test_mod.addAnonymousImport("janus_metal_msl", .{
        .root_source_file = b.path("shaders/janus_metal.metal"),
    });
    const metal_tests = b.addTest(.{ .root_module = metal_test_mod });
    b.step("test-metal", "Run Apple Silicon Metal GPU-vs-CPU parity, packer, and snapshot tests").dependOn(&b.addRunArtifact(metal_tests).step);
}
