// ============================================================================
// JANUS // src/http_sse.zig
//
// Minimal OpenAI-compatible HTTP/1.1 header parser and SSE delta formatter.
// ============================================================================

const std = @import("std");

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
};

pub fn parseHttpRequestHeader(raw: []const u8) !struct { method: []const u8, path: []const u8, header_end: usize, content_length: usize } {
    const hdr_end = std.mem.find(u8, raw, "\r\n\r\n") orelse return error.IncompleteHeader;
    const head = raw[0..hdr_end];
    const line_end = std.mem.find(u8, head, "\r\n") orelse head.len;
    const req_line = head[0..line_end];
    const sp1 = std.mem.findScalar(u8, req_line, ' ') orelse return error.MalformedHttp;
    const rest1 = req_line[sp1 + 1 ..];
    const sp2 = std.mem.findScalar(u8, rest1, ' ') orelse rest1.len;
    const method = req_line[0..sp1];
    const full_path = rest1[0..sp2];
    const qpos = std.mem.findScalar(u8, full_path, '?') orelse full_path.len;
    const path = full_path[0..qpos];

    var content_len: usize = 0;
    var lines = std.mem.splitSequence(u8, head[line_end..], "\r\n");
    while (lines.next()) |ln| {
        if (ln.len == 0) continue;
        const colon = std.mem.findScalar(u8, ln, ':') orelse continue;
        const k = std.mem.trim(u8, ln[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(k, "content-length")) {
            const v = std.mem.trim(u8, ln[colon + 1 ..], " \t");
            content_len = std.fmt.parseInt(usize, v, 10) catch return error.InvalidContentLength;
        }
    }
    if (content_len > MAX_HTTP_BODY_BYTES) return error.PayloadTooLarge;
    return .{ .method = method, .path = path, .header_end = hdr_end + 4, .content_length = content_len };
}

pub fn formatSseDeltaChunk(alloc: std.mem.Allocator, req_id: u64, created: i64, model_id: []const u8, piece: []const u8) ![]u8 {
    return std.fmt.allocPrint(
        alloc,
        "data: {{\"id\":\"chatcmpl-{d}\",\"object\":\"chat.completion.chunk\",\"created\":{d},\"model\":{f},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{f}}},\"finish_reason\":null}}]}}\n\n",
        .{ req_id, created, std.json.fmt(model_id, .{}), std.json.fmt(piece, .{}) },
    );
}

test "HTTP-01: request header parser & SSE delta chunk JSON escaping" {
    const alloc = std.testing.allocator;
    const raw = "POST /v1/chat/completions?stream=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 42\r\n\r\n{}";
    const h = try parseHttpRequestHeader(raw);
    try std.testing.expectEqualStrings("POST", h.method);
    try std.testing.expectEqualStrings("/v1/chat/completions", h.path);
    try std.testing.expectEqual(@as(usize, 42), h.content_length);

    const sse = try formatSseDeltaChunk(alloc, 7, 1700000000, "qwen35-27b", "hi \"world\"\n");
    defer alloc.free(sse);
    try std.testing.expect(std.mem.startsWith(u8, sse, "data: {"));
    try std.testing.expect(std.mem.endsWith(u8, sse, "}\n\n"));
    try std.testing.expect(std.mem.find(u8, sse, "\\\"world\\\"\\n") != null);
}
