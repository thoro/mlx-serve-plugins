//! The calls that a kernel left to the plain path. That path gives the same numbers many times slower, so each reason is logged once.

const std = @import("std");
const kit = @import("mlx_serve");
const fast = @import("fast/fast.zig");

pub const Kernel = enum { attention, picks, index_rows, experts, streams };

fn Why(comptime k: Kernel) type {
    return switch (k) {
        .attention => fast.attn.Refusal,
        .picks, .index_rows => fast.indexer.Refusal,
        .experts => fast.experts.Refusal,
        .streams => fast.hc.Refusal,
    };
}

/// Every reason so far.
pub fn reasons(comptime k: Kernel) *std.EnumSet(Why(k)) {
    const S = struct {
        const kernel = k;
        var seen: std.EnumSet(Why(kernel)) = .empty;
    };
    return &S.seen;
}

/// `why` is null where the kernel would take the call but one of the kit's inside it did not.
pub fn note(comptime k: Kernel, why: ?Why(k)) void {
    const S = struct {
        const kernel = k;
        var kit_declined = false;
    };
    const reason = why orelse {
        if (!S.kit_declined) kit.log.warn("hy41_tp: {t}: a kernel of the kit declined\n", .{S.kernel});
        S.kit_declined = true;
        return;
    };
    if (reasons(k).contains(reason)) return;
    reasons(k).insert(reason);
    kit.log.info("hy41_tp: {t}: plain path, {t}\n", .{ k, reason });
}
