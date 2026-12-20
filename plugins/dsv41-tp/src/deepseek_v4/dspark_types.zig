//! The DSpark round types of mlx-serve's DeepSeek-V4 model, which DeepSeek-V4.1 names.
//! copied_from: mlx-serve src/plugins/deepseek_v4/deepseek_v4.zig at 60ae12c3 (these declarations only).

const std = @import("std");
const log = @import("mlx_serve").log;

pub const DsparkDraft = struct {
    ids: []u32, // [block+1]; ids[0] = the trunk token that seeded the draft
    /// Drafts actually SUBMITTED for verification: `ids[1..len+1]`. Below
    /// `block` when the confidence gate truncated the block (0 = draft
    /// nothing, i.e. this round verifies the trunk token alone).
    len: usize,
    logits: []f32, // [block * vocab] Markov-biased logits (row-major; live rows only)
    confidence: []f32, // [block] logits; positions past `len` are unevaluated
    /// Sequential Markov-loop time (ns) — 0 unless profiling is armed.
    markov_ns: u64 = 0,

    pub fn deinit(self: *DsparkDraft, alloc: std.mem.Allocator) void {
        alloc.free(self.ids);
        alloc.free(self.logits);
        alloc.free(self.confidence);
    }
};

/// One round's measured phases (ns) plus what it bought.
pub const DsparkPhases = struct {
    draft_ns: u64 = 0,
    /// Of `draft_ns`: the sequential Markov bigram loop (B host syncs).
    markov_ns: u64 = 0,
    snapshot_ns: u64 = 0,
    verify_ns: u64 = 0,
    /// Of `verify_ns`: the vocab head over all B+1 rows (the M=B+1 lane).
    verify_head_ns: u64 = 0,
    /// Of `verify_ns`: blocking per-layer compressor-input reads.
    verify_comp_sync_ns: u64 = 0,
    /// Restore + re-extend of the accepted prefix (0 on a full accept).
    rollback_ns: u64 = 0,
    accepted: u32 = 0,
    committed: u32 = 0,
    /// Drafts SUBMITTED this round (what the confidence gate let through).
    submitted: u32 = 0,
};

pub const DsparkProfile = struct {
    rounds: u64 = 0,
    draft_ns: u64 = 0,
    markov_ns: u64 = 0,
    snapshot_ns: u64 = 0,
    verify_ns: u64 = 0,
    verify_head_ns: u64 = 0,
    verify_comp_sync_ns: u64 = 0,
    rollback_ns: u64 = 0,
    accepted: u64 = 0,
    committed: u64 = 0,
    submitted: u64 = 0,

};

pub const DsparkRound = struct {
    /// Tokens COMMITTED this round, in order: [t1, accepted drafts…].
    tokens: []u32,
    /// The next round's trunk token — the correction (partial accept) or the
    /// bonus token (full accept), always from the ORIGINAL verify logits at
    /// the acceptance point (the house partial-accept invariant).
    next_token: u32,
    /// Drafted tokens accepted (excludes the always-committed t1).
    accepted: u32,
    /// Measured phases — populated only while `Dsv4Model.ds_prof` is armed
    /// (the draft half is filled in by `dsparkRound`, which owns that call).
    phases: DsparkPhases = .{},

    pub fn deinit(self: *DsparkRound, alloc: std.mem.Allocator) void {
        alloc.free(self.tokens);
    }
};
