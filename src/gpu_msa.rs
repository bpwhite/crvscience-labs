//! Phase 2 GPU-Accelerated MSA Kernels (`wgpu` / WGSL Compute Shaders)
//!
//! Opt-in via `--features gpu` and bypassable at runtime via `CRV_DISABLE_GPU=1`.
//! Shares the singleton `wgpu::Device` and `wgpu::Queue` from `gpu_phylo::shared_gpu_device_queue()`.
//!
//! 1. **Kernel 2A (`try_sw_all_pairs_peaks_gpu`)**: Batched all-pairs local Smith-Waterman
//!    (`DNA200` / `BLOSUM62` + optional RNA stem bonus) in 64-wide antidiagonal strips, returning
//!    exact row-wise local peaks and 2-bit packed traceback arrays for exact host tract extraction.
//! 2. **Kernel 2B (`try_align_profiles_gotoh_gpu`)**: 2-stage GPU Profile-to-Profile Gotoh DP:
//!    Stage 1 computes the `WSP + hat3 cons_bonus` substitution score matrix (`DNA200` or
//!    `BLOSUM62`), and Stage 2 executes `16×16` tiled antidiagonal wavefront DP across a single
//!    `ComputePass` via dynamic uniform offsets, returning 6-bit packed traceback states + borders.

/// Minimum DP cells (`la * lb`) required to amortize GPU profile Gotoh dispatch overhead.
#[cfg(feature = "gpu")]
const MIN_GPU_GOTOH_CELLS: usize = 16_384;

/// Maximum profile length supported on either side by the GPU Gotoh kernel.
#[cfg(feature = "gpu")]
const MAX_GPU_GOTOH_LEN: usize = 4_096;

/// Output returned by GPU profile-to-profile Gotoh forward DP for host traceback.
#[derive(Debug, Clone)]
pub(crate) struct GpuGotohDpResult {
    pub la: usize,
    pub lb: usize,
    pub lb_pad: usize,
    /// Packed 6-bit `(tr_m | (tr_d << 2) | (tr_i << 4))` cells, 4 per `u32`, row-major `(i - 1) * (lb_pad / 4) + (j - 1) / 4`.
    pub packed_trace: Vec<u32>,
    /// Bottom row `mat_m[la * cols + 0..=lb]`.
    pub bottom_m: Vec<i32>,
    /// Right column `mat_m[(0..=la) * cols + lb]`.
    pub right_m: Vec<i32>,
    pub end_m: i32,
    pub end_d: i32,
    pub end_i: i32,
}

impl GpuGotohDpResult {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    #[inline]
    pub(crate) fn trace_states(&self, i: usize, j: usize) -> (u8, u8, u8) {
        debug_assert!(i >= 1 && i <= self.la && j >= 1 && j <= self.lb);
        let jm = j - 1;
        let word_idx = (i - 1) * (self.lb_pad / 4) + (jm >> 2);
        let shift = (jm & 3) * 8;
        let byte = ((self.packed_trace[word_idx] >> shift) & 0x3F) as u8;
        (byte & 3, (byte >> 2) & 3, (byte >> 4) & 3)
    }
}

/// Output returned per sequence pair by GPU all-pairs Smith-Waterman.
#[derive(Debug, Clone)]
pub(crate) struct GpuSwPairOutput {
    #[allow(dead_code)]
    pub la: usize,
    pub lb: usize,
    #[allow(dead_code)]
    pub max_score: i32,
    /// Top local peaks `(score, end_i_1based, end_j_1based)` sorted descending by score.
    pub peaks: Vec<(i32, usize, usize)>,
    /// Packed 2-bit tracewords (16 vertical rows per word, column-major inside 16-row blocks):
    /// `word_idx = (row0 >> 4) * lb + col0`, shift `2 * (row0 & 15)`.
    pub packed_trace: Vec<u32>,
}

impl GpuSwPairOutput {
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    #[inline]
    pub(crate) fn trace_at(&self, i_1based: usize, j_1based: usize) -> u8 {
        let r0 = i_1based - 1;
        let c0 = j_1based - 1;
        let w = self.packed_trace[(r0 >> 4) * self.lb + c0];
        ((w >> ((r0 & 15) * 2)) & 3) as u8
    }
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_sw_all_pairs_peaks_gpu(
    _seqs: &[Vec<u8>],
    _pairs: &[(usize, usize)],
    _use_rna_stem: bool,
    _stem_props: &[Vec<i32>],
    _is_protein: bool,
    _peak_floor: i32,
) -> Option<Vec<GpuSwPairOutput>> {
    None
}

#[cfg(not(feature = "gpu"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_align_profiles_gotoh_gpu(
    _la: usize,
    _lb: usize,
    _freq_a: &[[f64; 4]],
    _freq_b: &[[f64; 4]],
    _aa_freq_a: &[[f64; 20]],
    _aa_freq_b: &[[f64; 20]],
    _cons_bonus: &[i32],
    _open_pen_a: &[i32],
    _open_pen_b: &[i32],
    _gap_ext: i32,
    _free_leading_gaps: bool,
    _is_protein: bool,
) -> Option<GpuGotohDpResult> {
    None
}

#[cfg(feature = "gpu")]
mod imp {
    use super::{
        GpuGotohDpResult, GpuSwPairOutput, MAX_GPU_GOTOH_LEN, MIN_GPU_GOTOH_CELLS,
    };
    use crate::gpu_phylo::shared_gpu_device_queue;
    use bytemuck::{Pod, Zeroable};
    use std::sync::{Mutex, OnceLock};

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct WspParams {
        la: u32,
        lb: u32,
        is_protein: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GotohInitParams {
        la: u32,
        lb: u32,
        lb_pad: u32,
        gap_ext: i32,
        free_leading: u32,
        max_tiles: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GotohWaveUniform {
        diag_idx: u32,
        _pad0: [u32; 63], // 256-byte dynamic uniform alignment
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct SwPairDesc {
        off_a: u32,
        off_b: u32,
        la: u32,
        lb: u32,
        trace_off: u32,
        row_peak_off: u32,
        border_off: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct SwBatchParams {
        num_pairs: u32,
        is_protein: u32,
        use_rna_stem: u32,
        gap_open: i32,
        gap_ext: i32,
        peak_floor: i32,
        border_stride: u32,
        _pad: u32,
    }

    struct DynBuf {
        buf: wgpu::Buffer,
        cap: usize,
        usage: wgpu::BufferUsages,
        label: &'static str,
    }

    impl DynBuf {
        fn new(
            device: &wgpu::Device,
            initial_cap: usize,
            usage: wgpu::BufferUsages,
            label: &'static str,
        ) -> Self {
            let cap = initial_cap.max(256);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap as u64,
                usage,
                mapped_at_creation: false,
            });
            Self {
                buf,
                cap,
                usage,
                label,
            }
        }

        fn ensure(&mut self, device: &wgpu::Device, need: usize) -> bool {
            let need = need.max(256);
            if need <= self.cap {
                return false;
            }
            let new_cap = need.next_power_of_two();
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap as u64,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.cap = new_cap;
            true
        }
    }

    struct MsaGpuState {
        // Gotoh profile aligner buffers
        wsp_params: DynBuf,
        freq_a: DynBuf,
        freq_b: DynBuf,
        cons_bonus: DynBuf,
        sub_score: DynBuf,
        gotoh_params: DynBuf,
        wave_uniform: DynBuf,
        penalties: DynBuf,
        work_state: DynBuf,
        trace_packed: DynBuf,
        out_borders: DynBuf,
        gotoh_staging: DynBuf,

        // All-pairs Smith-Waterman buffers
        sw_params: DynBuf,
        sw_descs: DynBuf,
        sw_seqs: DynBuf,
        sw_stems: DynBuf,
        sw_borders: DynBuf,
        sw_row_peaks: DynBuf,
        sw_trace: DynBuf,
        sw_staging: DynBuf,
    }

    struct GpuMsaEngine {
        device: &'static wgpu::Device,
        queue: &'static wgpu::Queue,
        wsp_bgl: wgpu::BindGroupLayout,
        wsp_pipe: wgpu::ComputePipeline,
        gotoh_init_bgl: wgpu::BindGroupLayout,
        gotoh_init_pipe: wgpu::ComputePipeline,
        gotoh_tile_bgl: wgpu::BindGroupLayout,
        gotoh_tile_pipe: wgpu::ComputePipeline,
        sw_bgl: wgpu::BindGroupLayout,
        sw_pipe: wgpu::ComputePipeline,
        state: Mutex<MsaGpuState>,
    }

    static MSA_ENGINE: OnceLock<Option<GpuMsaEngine>> = OnceLock::new();

    const BLOSUM62_WGSL: &str = r#"
const BLOSUM62: array<i32, 400> = array<i32, 400>(
     4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0,
    -1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3,
    -2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,
    -2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,
     0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1,
    -1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,
    -1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,
     0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3,
    -2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,
    -1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3,
    -1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1,
    -1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,
    -1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1,
    -2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1,
    -1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2,
     1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,
     0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0,
    -3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3,
    -2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1,
     0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4
);
"#;

    const WSP_WGSL_BODY: &str = r#"
struct WspParams {
    la: u32,
    lb: u32,
    is_protein: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: WspParams;
@group(0) @binding(1) var<storage, read> freq_a: array<f32>;
@group(0) @binding(2) var<storage, read> freq_b: array<f32>;
@group(0) @binding(3) var<storage, read> cons_bonus: array<i32>;
@group(0) @binding(4) var<storage, read_write> sub_score: array<i32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.y;
    let j = gid.x;
    if (i >= params.la || j >= params.lb) {
        return;
    }
    var wsp: f32 = 0.0;
    if (params.is_protein != 0u) {
        let base_a = i * 20u;
        let base_b = j * 20u;
        for (var x: u32 = 0u; x < 20u; x = x + 1u) {
            let ax = freq_a[base_a + x];
            if (ax > 0.0) {
                var acc: f32 = 0.0;
                let row_off = x * 20u;
                for (var y: u32 = 0u; y < 20u; y = y + 1u) {
                    let by = freq_b[base_b + y];
                    if (by > 0.0) {
                        acc = acc + by * f32(BLOSUM62[row_off + y]);
                    }
                }
                wsp = wsp + ax * acc * 22.0;
            }
        }
    } else {
        let DNA200 = array<f32, 16>(
            100.0, -60.0,  24.0, -60.0,
            -60.0, 100.0, -60.0,  24.0,
             24.0, -60.0, 100.0, -60.0,
            -60.0,  24.0, -60.0, 100.0
        );
        let base_a = i * 4u;
        let base_b = j * 4u;
        for (var x: u32 = 0u; x < 4u; x = x + 1u) {
            let ax = freq_a[base_a + x];
            if (ax > 0.0) {
                let row_off = x * 4u;
                for (var y: u32 = 0u; y < 4u; y = y + 1u) {
                    wsp = wsp + ax * freq_b[base_b + y] * DNA200[row_off + y];
                }
            }
        }
    }
    var r_wsp: i32;
    if (wsp >= 0.0) {
        r_wsp = i32(wsp + 0.5);
    } else {
        r_wsp = -i32(-wsp + 0.5);
    }
    let idx = i * params.lb + j;
    sub_score[idx] = r_wsp + cons_bonus[idx];
}
"#;

    const GOTOH_INIT_WGSL: &str = r#"
const NEG_INF: i32 = -1000000000;
const TERM_GAP_EXT: i32 = -1;

struct GotohInitParams {
    la: u32,
    lb: u32,
    lb_pad: u32,
    gap_ext: i32,
    free_leading: u32,
    max_tiles: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> gp: GotohInitParams;
@group(0) @binding(1) var<storage, read> penalties: array<i32>;
@group(0) @binding(2) var<storage, read_write> ws: array<i32>;
@group(0) @binding(3) var<storage, read_write> out_borders: array<i32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let sr = gp.lb + 1u;
    let sc = gp.la + 1u;
    let off_row_d = sr;
    let off_row_best = 2u * sr;
    let off_row_src = 3u * sr;
    let off_col_m = 4u * sr;
    let off_col_i = off_col_m + sc;
    let off_col_best = off_col_m + 2u * sc;
    let off_col_src = off_col_m + 3u * sc;
    let off_right_m = gp.lb + 1u;

    if (idx <= gp.lb) {
        if (idx == 0u) {
            ws[0u] = 0;
            ws[off_row_d + 0u] = NEG_INF;
            ws[off_row_best + 0u] = 0;
            ws[off_row_src + 0u] = 0;
        } else {
            let lead_i = select(penalties[0u] + (i32(idx) - 1) * gp.gap_ext, i32(idx) * TERM_GAP_EXT, gp.free_leading != 0u);
            ws[idx] = NEG_INF;
            ws[off_row_d + idx] = NEG_INF;
            ws[off_row_best + idx] = lead_i;
            ws[off_row_src + idx] = 2;
        }
        out_borders[idx] = NEG_INF;
    }
    if (idx <= gp.la) {
        if (idx == 0u) {
            ws[off_col_m + 0u] = 0;
            ws[off_col_i + 0u] = NEG_INF;
            ws[off_col_best + 0u] = 0;
            ws[off_col_src + 0u] = 0;
        } else {
            let lead_d = select(penalties[gp.la] + (i32(idx) - 1) * gp.gap_ext, i32(idx) * TERM_GAP_EXT, gp.free_leading != 0u);
            ws[off_col_m + idx] = NEG_INF;
            ws[off_col_i + idx] = NEG_INF;
            ws[off_col_best + idx] = lead_d;
            ws[off_col_src + idx] = 1;
        }
        out_borders[off_right_m + idx] = NEG_INF;
    }
}
"#;

    const GOTOH_TILE_WGSL: &str = r#"
const NEG_INF: i32 = -1000000000;

struct GotohInitParams {
    la: u32,
    lb: u32,
    lb_pad: u32,
    gap_ext: i32,
    free_leading: u32,
    max_tiles: u32,
    _pad0: u32,
    _pad1: u32,
};

struct WaveUniform {
    diag_idx: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> gp: GotohInitParams;
@group(0) @binding(1) var<uniform> wave: WaveUniform;
@group(0) @binding(2) var<storage, read> penalties: array<i32>;
@group(0) @binding(3) var<storage, read> sub_score: array<i32>;
@group(0) @binding(4) var<storage, read_write> ws: array<i32>;
@group(0) @binding(5) var<storage, read_write> trace_packed: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_borders: array<i32>;

var<workgroup> wg_top_m: array<i32, 16>;
var<workgroup> wg_top_d: array<i32, 16>;
var<workgroup> wg_diag_best: array<i32, 32>;
var<workgroup> wg_diag_src: array<u32, 32>;

@compute @workgroup_size(16, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nt_i = (gp.la + 15u) / 16u;
    let nt_j = (gp.lb + 15u) / 16u;
    let diag = wave.diag_idx;
    let ti_min = select(0u, diag + 1u - nt_j, diag >= nt_j);
    let ti = ti_min + wgid.x;
    if (ti >= nt_i || ti > diag) {
        return;
    }
    let tj = diag - ti;
    if (tj >= nt_j) {
        return;
    }

    let sr = gp.lb + 1u;
    let sc_s = gp.la + 1u;
    let off_row_d = sr;
    let off_row_best = 2u * sr;
    let off_row_src = 3u * sr;
    let off_col_m = 4u * sr;
    let off_col_i = off_col_m + sc_s;
    let off_col_best = off_col_m + 2u * sc_s;
    let off_col_src = off_col_m + 3u * sc_s;
    let off_corner_best = off_col_m + 4u * sc_s;
    let off_corner_src = off_corner_best + 3u * gp.max_tiles;
    let off_right_m = gp.lb + 1u;
    let off_end_triple = off_right_m + gp.la + 1u;

    let r = lid.x;
    let gi = ti * 16u + r + 1u;
    let row_active = gi <= gp.la;
    let i_end = min((ti + 1u) * 16u, gp.la);
    let j_end = min((tj + 1u) * 16u, gp.lb);
    let r_last = i_end - ti * 16u - 1u;
    let c_last = j_end - tj * 16u - 1u;

    var left_m: i32 = NEG_INF;
    var left_i: i32 = NEG_INF;
    var left_col_diag_best: i32 = NEG_INF;
    var left_col_diag_src: u32 = 0u;
    if (row_active) {
        left_m = ws[off_col_m + gi];
        left_i = ws[off_col_i + gi];
        left_col_diag_best = ws[off_col_best + gi - 1u];
        left_col_diag_src = u32(ws[off_col_src + gi - 1u]);
    }

    var r0_prev_best: i32 = NEG_INF;
    var r0_prev_src: u32 = 0u;
    if (r == 0u) {
        if (ti == 0u) {
            r0_prev_best = ws[off_row_best + tj * 16u];
            r0_prev_src = u32(ws[off_row_src + tj * 16u]);
        } else if (tj == 0u) {
            r0_prev_best = left_col_diag_best;
            r0_prev_src = left_col_diag_src;
        } else {
            let rd_off = (diag % 3u) * gp.max_tiles + tj;
            r0_prev_best = ws[off_corner_best + rd_off];
            r0_prev_src = u32(ws[off_corner_src + rd_off]);
        }
    }

    var pk0: u32 = 0u;
    var pk1: u32 = 0u;
    var pk2: u32 = 0u;
    var pk3: u32 = 0u;

    let words_per_row = gp.lb_pad / 4u;

    for (var s: u32 = 0u; s < 31u; s = s + 1u) {
        let p_idx = (s & 1u) * 16u;
        let c_s = i32(s) - i32(r);
        let in_tile = c_s >= 0 && c_s < 16;
        let uc = u32(max(c_s, 0));
        let gj = tj * 16u + uc + 1u;
        let cell_active = in_tile && row_active && gj <= gp.lb;

        var top_m_val: i32 = NEG_INF;
        var top_d_val: i32 = NEG_INF;
        var diag_best_val: i32 = NEG_INF;
        var diag_src_val: u32 = 0u;

        if (cell_active) {
            if (r == 0u) {
                top_m_val = ws[gj];
                top_d_val = ws[off_row_d + gj];
                diag_best_val = r0_prev_best;
                diag_src_val = r0_prev_src;
                r0_prev_best = ws[off_row_best + gj];
                r0_prev_src = u32(ws[off_row_src + gj]);
            } else {
                top_m_val = wg_top_m[r - 1u];
                top_d_val = wg_top_d[r - 1u];
                if (uc == 0u) {
                    diag_best_val = left_col_diag_best;
                    diag_src_val = left_col_diag_src;
                } else {
                    diag_best_val = wg_diag_best[p_idx + r - 1u];
                    diag_src_val = wg_diag_src[p_idx + r - 1u];
                }
            }
        }

        workgroupBarrier();

        if (cell_active) {
            let op_a = penalties[gi - 1u];
            let op_b = penalties[gp.la + (gj - 1u)];

            let d_open = top_m_val + op_b;
            let d_ext = top_d_val + gp.gap_ext;
            var new_d: i32;
            var tr_d_val: u32;
            if (d_ext >= d_open) {
                new_d = d_ext;
                tr_d_val = 1u;
            } else {
                new_d = d_open;
                tr_d_val = 0u;
            }

            let i_open = left_m + op_a;
            let i_ext = left_i + gp.gap_ext;
            var new_i: i32;
            var tr_i_val: u32;
            if (i_ext >= i_open) {
                new_i = i_ext;
                tr_i_val = 1u;
            } else {
                new_i = i_open;
                tr_i_val = 0u;
            }

            let sc = sub_score[(gi - 1u) * gp.lb + (gj - 1u)];
            let new_m = diag_best_val + sc;
            let tr_m_val = diag_src_val;

            var cell_best: i32;
            var cell_src: u32;
            if (new_m >= new_d && new_m >= new_i) {
                cell_best = new_m;
                cell_src = 0u;
            } else if (new_d >= new_i) {
                cell_best = new_d;
                cell_src = 1u;
            } else {
                cell_best = new_i;
                cell_src = 2u;
            }

            let tr_byte = tr_m_val | (tr_d_val << 2u) | (tr_i_val << 4u);
            let sh = (uc & 3u) * 8u;
            let wslot = uc >> 2u;
            if (wslot == 0u) {
                pk0 = pk0 | (tr_byte << sh);
            } else if (wslot == 1u) {
                pk1 = pk1 | (tr_byte << sh);
            } else if (wslot == 2u) {
                pk2 = pk2 | (tr_byte << sh);
            } else {
                pk3 = pk3 | (tr_byte << sh);
            }

            left_m = new_m;
            left_i = new_i;

            wg_top_m[r] = new_m;
            wg_top_d[r] = new_d;
            wg_diag_best[p_idx + r] = cell_best;
            wg_diag_src[p_idx + r] = cell_src;

            if (r == r_last) {
                ws[gj] = new_m;
                ws[off_row_d + gj] = new_d;
                ws[off_row_best + gj] = cell_best;
                ws[off_row_src + gj] = i32(cell_src);
            }
            if (uc == c_last) {
                ws[off_col_m + gi] = new_m;
                ws[off_col_i + gi] = new_i;
                ws[off_col_best + gi] = cell_best;
                ws[off_col_src + gi] = i32(cell_src);
            }
            if (r == r_last && uc == c_last) {
                let wr_off = ((diag + 2u) % 3u) * gp.max_tiles + tj + 1u;
                ws[off_corner_best + wr_off] = cell_best;
                ws[off_corner_src + wr_off] = i32(cell_src);
            }
            if (gi == gp.la) {
                out_borders[gj] = new_m;
            }
            if (gj == gp.lb) {
                out_borders[off_right_m + gi] = new_m;
            }
            if (gi == gp.la && gj == gp.lb) {
                out_borders[off_end_triple + 0u] = new_m;
                out_borders[off_end_triple + 1u] = new_d;
                out_borders[off_end_triple + 2u] = new_i;
            }
        }

        workgroupBarrier();
    }

    if (row_active) {
        let base_w = (gi - 1u) * words_per_row + tj * 4u;
        let max_w = (gi - 1u) * words_per_row + words_per_row;
        if (base_w + 0u < max_w && tj * 16u + 0u < gp.lb) { trace_packed[base_w + 0u] = pk0; }
        if (base_w + 1u < max_w && tj * 16u + 4u < gp.lb) { trace_packed[base_w + 1u] = pk1; }
        if (base_w + 2u < max_w && tj * 16u + 8u < gp.lb) { trace_packed[base_w + 2u] = pk2; }
        if (base_w + 3u < max_w && tj * 16u + 12u < gp.lb) { trace_packed[base_w + 3u] = pk3; }
    }
}
"#;

    const SW_WGSL_BODY: &str = r#"
struct SwPairDesc {
    off_a: u32,
    off_b: u32,
    la: u32,
    lb: u32,
    trace_off: u32,
    row_peak_off: u32,
    border_off: u32,
    _pad: u32,
};

struct SwBatchParams {
    num_pairs: u32,
    is_protein: u32,
    use_rna_stem: u32,
    gap_open: i32,
    gap_ext: i32,
    peak_floor: i32,
    border_stride: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: SwBatchParams;
@group(0) @binding(1) var<storage, read> descs: array<SwPairDesc>;
@group(0) @binding(2) var<storage, read> seqs: array<u32>;
@group(0) @binding(3) var<storage, read> stems: array<i32>;
@group(0) @binding(4) var<storage, read_write> borders: array<i32>;
@group(0) @binding(5) var<storage, read_write> row_peaks: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> trace_out: array<u32>;

var<workgroup> wg_h: array<i32, 64>;
var<workgroup> wg_f: array<i32, 64>;
var<workgroup> wg_diag_h: array<i32, 128>;
var<workgroup> wg_b: array<u32, 64>;
var<workgroup> wg_sb: array<i32, 64>;

fn sw_pair_score(ca: u32, cb: u32, sa: i32, sb: i32) -> i32 {
    if (params.is_protein != 0u) {
        let ia = (ca >> 8u) & 255u;
        let ib = (cb >> 8u) & 255u;
        if (ia < 20u && ib < 20u) {
            return BLOSUM62[ia * 20u + ib] * 22;
        }
        let ra = ca & 255u;
        let rb = cb & 255u;
        if (ra == rb && ra != 88u && ra != 42u) {
            return 44;
        }
        return -22;
    } else {
        // ASCII bytes: A=65, C=67, G=71, T=84, N=78
        var sub: i32;
        if (ca == cb && (ca == 65u || ca == 67u || ca == 71u || ca == 84u)) {
            sub = 100;
        } else if ((ca == 65u && cb == 71u) || (ca == 71u && cb == 65u)
                || (ca == 67u && cb == 84u) || (ca == 84u && cb == 67u)) {
            sub = 20;
        } else if (ca == 78u || cb == 78u) {
            sub = 0;
        } else {
            sub = -75;
        }
        if (params.use_rna_stem != 0u && sa > 0 && sb > 0) {
            let trans = (ca == 65u && cb == 71u) || (ca == 71u && cb == 65u)
                     || (ca == 67u && cb == 84u) || (ca == 84u && cb == 67u);
            if (ca == cb || trans) {
                sub = sub + (min(sa, sb) / 2);
            }
        }
        return sub;
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let pid = wgid.x;
    if (pid >= params.num_pairs) {
        return;
    }
    let pd = descs[pid];
    let la = pd.la;
    let lb = pd.lb;
    if (la < 8u || lb < 8u) {
        return;
    }
    let t = lid.x;

    // Zero border bank 0 for first strip (H=0, F=-1_000_000)
    let b_base0 = pd.border_off;
    let b_base1 = pd.border_off + 2u * params.border_stride;
    for (var ii: u32 = t; ii <= la; ii = ii + 64u) {
        borders[b_base0 + ii] = 0;
        borders[b_base0 + params.border_stride + ii] = -1000000;
    }
    for (var ii: u32 = t; ii < la; ii = ii + 64u) {
        atomicStore(&row_peaks[pd.row_peak_off + ii], 0u);
    }
    workgroupBarrier();

    let n_strips = (lb + 63u) / 64u;
    for (var s_idx: u32 = 0u; s_idx < n_strips; s_idx = s_idx + 1u) {
        let j_start = s_idx * 64u;
        let w = min(64u, lb - j_start);
        let gj = j_start + t + 1u;
        let col_active = t < w;

        if (col_active) {
            wg_b[t] = seqs[pd.off_b + (gj - 1u)];
            wg_sb[t] = select(0, stems[pd.off_b + (gj - 1u)], params.use_rna_stem != 0u);
        } else {
            wg_b[t] = 0u;
            wg_sb[t] = 0;
        }
        workgroupBarrier();

        let rd_b = select(b_base1, b_base0, (s_idx & 1u) == 0u);
        let wr_b = select(b_base0, b_base1, (s_idx & 1u) == 0u);
        if (s_idx > 0u && t == 0u) {
            borders[wr_b + 0u] = 0;
            borders[wr_b + params.border_stride + 0u] = -1000000;
        }

        var up_h: i32 = 0;
        var up_e: i32 = -1000000;
        var packed_tr: u32 = 0u;
        var t0_prev_diag_h: i32 = 0;

        let total_steps = la + w - 1u;
        for (var step: u32 = 0u; step < total_steps; step = step + 1u) {
            let p_idx = (step & 1u) * 64u;
            let row_s = i32(step) - i32(t);
            let cell_active = col_active && row_s >= 0 && u32(row_s) < la;
            let gi = u32(max(row_s, 0)) + 1u;

            var left_h: i32 = 0;
            var left_f: i32 = -1000000;
            var diag_h: i32 = 0;
            if (cell_active) {
                if (t == 0u) {
                    left_h = borders[rd_b + gi];
                    left_f = borders[rd_b + params.border_stride + gi];
                    diag_h = t0_prev_diag_h;
                    t0_prev_diag_h = left_h;
                } else {
                    left_h = wg_h[t - 1u];
                    left_f = wg_f[t - 1u];
                    if (gi == 1u) {
                        diag_h = 0;
                    } else {
                        diag_h = wg_diag_h[p_idx + t - 1u];
                    }
                }
            }

            workgroupBarrier();

            if (cell_active) {
                let ai = seqs[pd.off_a + (gi - 1u)];
                let sa = select(0, stems[pd.off_a + (gi - 1u)], params.use_rna_stem != 0u);
                let sub = sw_pair_score(ai, wg_b[t], sa, wg_sb[t]);

                let e_val = max(up_h + params.gap_open, up_e + params.gap_ext);
                let f_val = max(left_h + params.gap_open, left_f + params.gap_ext);
                let d_val = diag_h + sub;

                var best: i32 = 0;
                var tr: u32 = 0u;
                if (d_val > best) {
                    best = d_val;
                    tr = 1u;
                }
                if (e_val > best) {
                    best = e_val;
                    tr = 2u;
                }
                if (f_val > best) {
                    best = f_val;
                    tr = 3u;
                }

                up_h = best;
                up_e = e_val;
                wg_h[t] = best;
                wg_f[t] = f_val;
                wg_diag_h[p_idx + t] = best;

                let r0 = gi - 1u;
                packed_tr = packed_tr | (tr << (2u * (r0 & 15u)));
                if ((r0 & 15u) == 15u || gi == la) {
                    trace_out[pd.trace_off + (r0 >> 4u) * lb + (gj - 1u)] = packed_tr;
                    packed_tr = 0u;
                }

                if (best >= params.peak_floor && tr == 1u) {
                    let pk = (u32(best) << 11u) | (gj & 2047u);
                    atomicMax(&row_peaks[pd.row_peak_off + r0], pk);
                }

                if (t == w - 1u) {
                    borders[wr_b + gi] = best;
                    borders[wr_b + params.border_stride + gi] = f_val;
                }
            }

            workgroupBarrier();
        }
    }
}
"#;

    fn get_msa_engine() -> Option<&'static GpuMsaEngine> {
        MSA_ENGINE.get_or_init(|| init_msa_engine()).as_ref()
    }

    fn init_msa_engine() -> Option<GpuMsaEngine> {
        let (device, queue) = shared_gpu_device_queue()?;

        let wsp_src = format!("{}\n{}", BLOSUM62_WGSL, WSP_WGSL_BODY);
        let wsp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("msa-wsp-wgsl"),
            source: wgpu::ShaderSource::Wgsl(wsp_src.into()),
        });
        let init_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("msa-gotoh-init-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GOTOH_INIT_WGSL.into()),
        });
        let tile_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("msa-gotoh-tile-wgsl"),
            source: wgpu::ShaderSource::Wgsl(GOTOH_TILE_WGSL.into()),
        });
        let sw_src = format!("{}\n{}", BLOSUM62_WGSL, SW_WGSL_BODY);
        let sw_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("msa-sw-wgsl"),
            source: wgpu::ShaderSource::Wgsl(sw_src.into()),
        });

        let uni = |binding: u32, dynamic: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: dynamic,
                min_binding_size: None,
            },
            count: None,
        };
        let ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let wsp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("msa-wsp-bgl"),
            entries: &[uni(0, false), ro(1), ro(2), ro(3), rw(4)],
        });
        let wsp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msa-wsp-pl"),
            bind_group_layouts: &[&wsp_bgl],
            push_constant_ranges: &[],
        });
        let wsp_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("msa-wsp-pipe"),
            layout: Some(&wsp_pl),
            module: &wsp_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let gotoh_init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("msa-gotoh-init-bgl"),
            entries: &[uni(0, false), ro(1), rw(2), rw(3)],
        });
        let init_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msa-gotoh-init-pl"),
            bind_group_layouts: &[&gotoh_init_bgl],
            push_constant_ranges: &[],
        });
        let gotoh_init_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("msa-gotoh-init-pipe"),
            layout: Some(&init_pl),
            module: &init_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let gotoh_tile_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("msa-gotoh-tile-bgl"),
            entries: &[uni(0, false), uni(1, true), ro(2), ro(3), rw(4), rw(5), rw(6)],
        });
        let tile_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msa-gotoh-tile-pl"),
            bind_group_layouts: &[&gotoh_tile_bgl],
            push_constant_ranges: &[],
        });
        let gotoh_tile_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("msa-gotoh-tile-pipe"),
            layout: Some(&tile_pl),
            module: &tile_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let sw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("msa-sw-bgl"),
            entries: &[uni(0, false), ro(1), ro(2), ro(3), rw(4), rw(5), rw(6)],
        });
        let sw_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("msa-sw-pl"),
            bind_group_layouts: &[&sw_bgl],
            push_constant_ranges: &[],
        });
        let sw_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("msa-sw-pipe"),
            layout: Some(&sw_pl),
            module: &sw_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let u_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let u_rw = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let u_uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let u_map = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        let state = MsaGpuState {
            wsp_params: DynBuf::new(device, 256, u_uni, "msa-wsp-params"),
            freq_a: DynBuf::new(device, 128 * 1024, u_ro, "msa-freq-a"),
            freq_b: DynBuf::new(device, 128 * 1024, u_ro, "msa-freq-b"),
            cons_bonus: DynBuf::new(device, 1024 * 1024, u_ro, "msa-cons-bonus"),
            sub_score: DynBuf::new(device, 1024 * 1024, u_rw, "msa-sub-score"),
            gotoh_params: DynBuf::new(device, 256, u_uni, "msa-gotoh-params"),
            wave_uniform: DynBuf::new(device, 512 * 256, u_uni, "msa-wave-uniform"),
            penalties: DynBuf::new(device, 32 * 1024, u_ro, "msa-penalties"),
            work_state: DynBuf::new(device, 128 * 1024, u_rw, "msa-work-state"),
            trace_packed: DynBuf::new(device, 4 * 1024 * 1024, u_rw, "msa-trace-packed"),
            out_borders: DynBuf::new(device, 64 * 1024, u_rw, "msa-out-borders"),
            gotoh_staging: DynBuf::new(device, 4 * 1024 * 1024, u_map, "msa-gotoh-staging"),

            sw_params: DynBuf::new(device, 256, u_uni, "msa-sw-params"),
            sw_descs: DynBuf::new(device, 16 * 1024, u_ro, "msa-sw-descs"),
            sw_seqs: DynBuf::new(device, 512 * 1024, u_ro, "msa-sw-seqs"),
            sw_stems: DynBuf::new(device, 512 * 1024, u_ro, "msa-sw-stems"),
            sw_borders: DynBuf::new(device, 8 * 1024 * 1024, u_rw, "msa-sw-borders"),
            sw_row_peaks: DynBuf::new(device, 2 * 1024 * 1024, u_rw, "msa-sw-peaks"),
            sw_trace: DynBuf::new(device, 48 * 1024 * 1024, u_rw, "msa-sw-trace"),
            sw_staging: DynBuf::new(device, 50 * 1024 * 1024, u_map, "msa-sw-staging"),
        };

        Some(GpuMsaEngine {
            device,
            queue,
            wsp_bgl,
            wsp_pipe,
            gotoh_init_bgl,
            gotoh_init_pipe,
            gotoh_tile_bgl,
            gotoh_tile_pipe,
            sw_bgl,
            sw_pipe,
            state: Mutex::new(state),
        })
    }

    #[inline]
    fn aa20_idx_byte(b: u8) -> u8 {
        match b.to_ascii_uppercase() {
            b'A' => 0,
            b'R' => 1,
            b'N' => 2,
            b'D' => 3,
            b'C' => 4,
            b'Q' => 5,
            b'E' => 6,
            b'G' => 7,
            b'H' => 8,
            b'I' => 9,
            b'L' => 10,
            b'K' => 11,
            b'M' => 12,
            b'F' => 13,
            b'P' => 14,
            b'S' => 15,
            b'T' => 16,
            b'W' => 17,
            b'Y' => 18,
            b'V' => 19,
            _ => 255,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_align_profiles_gotoh_gpu(
        la: usize,
        lb: usize,
        freq_a: &[[f64; 4]],
        freq_b: &[[f64; 4]],
        aa_freq_a: &[[f64; 20]],
        aa_freq_b: &[[f64; 20]],
        cons_bonus: &[i32],
        open_pen_a: &[i32],
        open_pen_b: &[i32],
        gap_ext: i32,
        free_leading_gaps: bool,
        is_protein: bool,
    ) -> Option<GpuGotohDpResult> {
        if la == 0
            || lb == 0
            || la * lb < MIN_GPU_GOTOH_CELLS
            || la > MAX_GPU_GOTOH_LEN
            || lb > MAX_GPU_GOTOH_LEN
        {
            return None;
        }
        let eng = get_msa_engine()?;

        let nt_i = (la + 15) / 16;
        let nt_j = (lb + 15) / 16;
        let n_diags = nt_i + nt_j - 1;
        let max_tiles = nt_j + 2;
        let lb_pad = nt_j * 16;
        let words_per_row = lb_pad / 4;

        let fa_f32: Vec<f32> = if is_protein {
            aa_freq_a.iter().flat_map(|r| r.iter().map(|&v| v as f32)).collect()
        } else {
            freq_a.iter().flat_map(|r| r.iter().map(|&v| v as f32)).collect()
        };
        let fb_f32: Vec<f32> = if is_protein {
            aa_freq_b.iter().flat_map(|r| r.iter().map(|&v| v as f32)).collect()
        } else {
            freq_b.iter().flat_map(|r| r.iter().map(|&v| v as f32)).collect()
        };

        let trace_bytes = la * words_per_row * 4;
        let out_border_ints = (lb + 1) + (la + 1) + 3;
        let out_border_bytes = out_border_ints * 4;
        let total_read_bytes = trace_bytes + out_border_bytes;
        let work_state_ints = 4 * (lb + 1) + 4 * (la + 1) + 6 * max_tiles;
        let mut penalties_vec = Vec::with_capacity(la + lb);
        penalties_vec.extend_from_slice(open_pen_a);
        penalties_vec.extend_from_slice(open_pen_b);

        let mut st = eng.state.lock().ok()?;
        st.freq_a.ensure(eng.device, fa_f32.len() * 4);
        st.freq_b.ensure(eng.device, fb_f32.len() * 4);
        st.cons_bonus.ensure(eng.device, cons_bonus.len() * 4);
        st.sub_score.ensure(eng.device, la * lb * 4);
        st.wave_uniform.ensure(eng.device, n_diags * 256);
        st.penalties.ensure(eng.device, penalties_vec.len() * 4);
        st.work_state.ensure(eng.device, work_state_ints * 4);
        st.trace_packed.ensure(eng.device, trace_bytes);
        st.out_borders.ensure(eng.device, out_border_bytes);
        st.gotoh_staging.ensure(eng.device, total_read_bytes);

        let wsp_p = WspParams {
            la: la as u32,
            lb: lb as u32,
            is_protein: if is_protein { 1 } else { 0 },
            _pad: 0,
        };
        let gotoh_p = GotohInitParams {
            la: la as u32,
            lb: lb as u32,
            lb_pad: lb_pad as u32,
            gap_ext,
            free_leading: if free_leading_gaps { 1 } else { 0 },
            max_tiles: max_tiles as u32,
            _pad0: 0,
            _pad1: 0,
        };
        let waves: Vec<GotohWaveUniform> = (0..n_diags)
            .map(|d| GotohWaveUniform {
                diag_idx: d as u32,
                _pad0: [0u32; 63],
            })
            .collect();

        eng.queue.write_buffer(&st.wsp_params.buf, 0, bytemuck::bytes_of(&wsp_p));
        eng.queue.write_buffer(&st.freq_a.buf, 0, bytemuck::cast_slice(&fa_f32));
        eng.queue.write_buffer(&st.freq_b.buf, 0, bytemuck::cast_slice(&fb_f32));
        eng.queue.write_buffer(&st.cons_bonus.buf, 0, bytemuck::cast_slice(cons_bonus));
        eng.queue.write_buffer(&st.gotoh_params.buf, 0, bytemuck::bytes_of(&gotoh_p));
        eng.queue.write_buffer(&st.wave_uniform.buf, 0, bytemuck::cast_slice(&waves));
        eng.queue.write_buffer(&st.penalties.buf, 0, bytemuck::cast_slice(&penalties_vec));

        let wsp_bg = eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("msa-wsp-bg"),
            layout: &eng.wsp_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.wsp_params.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.freq_a.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: st.freq_b.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.cons_bonus.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: st.sub_score.buf.as_entire_binding() },
            ],
        });

        let init_bg = eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("msa-gotoh-init-bg"),
            layout: &eng.gotoh_init_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.gotoh_params.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.penalties.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: st.work_state.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.out_borders.buf.as_entire_binding() },
            ],
        });

        let tile_bg = eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("msa-gotoh-tile-bg"),
            layout: &eng.gotoh_tile_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.gotoh_params.buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &st.wave_uniform.buf,
                        offset: 0,
                        size: std::num::NonZeroU64::new(std::mem::size_of::<GotohWaveUniform>() as u64),
                    }),
                },
                wgpu::BindGroupEntry { binding: 2, resource: st.penalties.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.sub_score.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: st.work_state.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.trace_packed.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.out_borders.buf.as_entire_binding() },
            ],
        });

        let mut enc = eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("msa-gotoh-enc"),
        });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("msa-gotoh-pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&eng.wsp_pipe);
            cp.set_bind_group(0, &wsp_bg, &[]);
            cp.dispatch_workgroups(((lb + 7) / 8) as u32, ((la + 7) / 8) as u32, 1);

            cp.set_pipeline(&eng.gotoh_init_pipe);
            cp.set_bind_group(0, &init_bg, &[]);
            let init_n = la.max(lb) + 1;
            cp.dispatch_workgroups(((init_n + 63) / 64) as u32, 1, 1);

            cp.set_pipeline(&eng.gotoh_tile_pipe);
            for d in 0..n_diags {
                let ti_min = if d >= nt_j { d + 1 - nt_j } else { 0 };
                let ti_max = d.min(nt_i - 1);
                let active_tiles = (ti_max - ti_min + 1) as u32;
                let dyn_off = (d * 256) as u32;
                cp.set_bind_group(0, &tile_bg, &[dyn_off]);
                cp.dispatch_workgroups(active_tiles, 1, 1);
            }
        }

        enc.copy_buffer_to_buffer(&st.trace_packed.buf, 0, &st.gotoh_staging.buf, 0, trace_bytes as u64);
        enc.copy_buffer_to_buffer(&st.out_borders.buf, 0, &st.gotoh_staging.buf, trace_bytes as u64, out_border_bytes as u64);

        eng.queue.submit(Some(enc.finish()));
        let slice = st.gotoh_staging.buf.slice(..total_read_bytes as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        eng.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let view = slice.get_mapped_range();
        let all_bytes: &[u8] = &view;
        let packed_trace: Vec<u32> =
            bytemuck::cast_slice(&all_bytes[..trace_bytes]).to_vec();
        let borders_slice: &[i32] =
            bytemuck::cast_slice(&all_bytes[trace_bytes..total_read_bytes]);
        let b_end = lb + 1;
        let r_end = b_end + la + 1;
        let bottom_m = borders_slice[..b_end].to_vec();
        let right_m = borders_slice[b_end..r_end].to_vec();
        let (end_m, end_d, end_i) = (borders_slice[r_end], borders_slice[r_end + 1], borders_slice[r_end + 2]);
        drop(view);
        st.gotoh_staging.buf.unmap();

        Some(GpuGotohDpResult {
            la,
            lb,
            lb_pad,
            packed_trace,
            bottom_m,
            right_m,
            end_m,
            end_d,
            end_i,
        })
    }

    pub(super) fn try_sw_all_pairs_peaks_gpu(
        seqs: &[Vec<u8>],
        pairs: &[(usize, usize)],
        use_rna_stem: bool,
        stem_props: &[Vec<i32>],
        is_protein: bool,
        peak_floor: i32,
    ) -> Option<Vec<GpuSwPairOutput>> {
        if pairs.len() < 32 {
            return None;
        }
        let eng = get_msa_engine()?;

        // Encode all sequences once
        let mut seq_offsets = Vec::with_capacity(seqs.len());
        let mut flat_seqs: Vec<u32> = Vec::new();
        let mut flat_stems: Vec<i32> = Vec::new();
        for (si, s) in seqs.iter().enumerate() {
            seq_offsets.push(flat_seqs.len() as u32);
            for &b in s {
                let u = b.to_ascii_uppercase();
                let code = if is_protein {
                    ((aa20_idx_byte(u) as u32) << 8) | (u as u32)
                } else {
                    u as u32
                };
                flat_seqs.push(code);
            }
            if use_rna_stem {
                if let Some(sp) = stem_props.get(si) {
                    if sp.len() == s.len() {
                        flat_stems.extend_from_slice(sp);
                    } else {
                        flat_stems.extend(std::iter::repeat(0).take(s.len()));
                    }
                } else {
                    flat_stems.extend(std::iter::repeat(0).take(s.len()));
                }
            }
        }
        if flat_stems.is_empty() {
            flat_stems.push(0);
        }

        let gap_open: i32 = if is_protein { -240 } else { -220 };
        let gap_ext: i32 = if is_protein { -20 } else { -12 };

        let mut st = eng.state.lock().ok()?;
        st.sw_seqs.ensure(eng.device, flat_seqs.len() * 4);
        st.sw_stems.ensure(eng.device, flat_stems.len() * 4);
        eng.queue.write_buffer(&st.sw_seqs.buf, 0, bytemuck::cast_slice(&flat_seqs));
        eng.queue.write_buffer(&st.sw_stems.buf, 0, bytemuck::cast_slice(&flat_stems));

        const MAX_TRACE_WORDS_PER_BATCH: usize = 10 * 1024 * 1024; // 40 MB trace chunk
        const MAX_PAIRS_PER_BATCH: usize = 512;

        let mut out = Vec::with_capacity(pairs.len());
        let mut cursor = 0usize;
        while cursor < pairs.len() {
            let mut descs: Vec<SwPairDesc> = Vec::new();
            let mut trace_cursor_words = 0usize;
            let mut peak_cursor_words = 0usize;
            let mut max_la = 0usize;
            while cursor + descs.len() < pairs.len() && descs.len() < MAX_PAIRS_PER_BATCH {
                let (a, b) = pairs[cursor + descs.len()];
                let la = seqs[a].len();
                let lb = seqs[b].len();
                let row_blocks = (la + 15) / 16;
                let t_words = row_blocks * lb;
                if !descs.is_empty() && trace_cursor_words + t_words > MAX_TRACE_WORDS_PER_BATCH {
                    break;
                }
                descs.push(SwPairDesc {
                    off_a: seq_offsets[a],
                    off_b: seq_offsets[b],
                    la: la as u32,
                    lb: lb as u32,
                    trace_off: trace_cursor_words as u32,
                    row_peak_off: peak_cursor_words as u32,
                    border_off: 0, // populated below
                    _pad: 0,
                });
                trace_cursor_words += t_words.max(1);
                peak_cursor_words += la.max(1);
                max_la = max_la.max(la);
            }

            let border_stride = max_la + 2;
            let border_words_per_pair = 4 * border_stride;
            for (di, d) in descs.iter_mut().enumerate() {
                d.border_off = (di * border_words_per_pair) as u32;
            }
            let total_border_bytes = descs.len() * border_words_per_pair * 4;
            let total_peak_bytes = peak_cursor_words.max(1) * 4;
            let total_trace_bytes = trace_cursor_words.max(1) * 4;
            let total_read_bytes = total_peak_bytes + total_trace_bytes;

            st.sw_descs.ensure(eng.device, descs.len() * std::mem::size_of::<SwPairDesc>());
            st.sw_borders.ensure(eng.device, total_border_bytes);
            st.sw_row_peaks.ensure(eng.device, total_peak_bytes);
            st.sw_trace.ensure(eng.device, total_trace_bytes);
            st.sw_staging.ensure(eng.device, total_read_bytes);

            let bp = SwBatchParams {
                num_pairs: descs.len() as u32,
                is_protein: if is_protein { 1 } else { 0 },
                use_rna_stem: if use_rna_stem { 1 } else { 0 },
                gap_open,
                gap_ext,
                peak_floor,
                border_stride: border_stride as u32,
                _pad: 0,
            };
            eng.queue.write_buffer(&st.sw_params.buf, 0, bytemuck::bytes_of(&bp));
            eng.queue.write_buffer(&st.sw_descs.buf, 0, bytemuck::cast_slice(&descs));

            let bg = eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("msa-sw-bg"),
                layout: &eng.sw_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: st.sw_params.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: st.sw_descs.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: st.sw_seqs.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: st.sw_stems.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: st.sw_borders.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: st.sw_row_peaks.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: st.sw_trace.buf.as_entire_binding() },
                ],
            });

            let mut enc = eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("msa-sw-enc"),
            });
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("msa-sw-pass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&eng.sw_pipe);
                cp.set_bind_group(0, &bg, &[]);
                cp.dispatch_workgroups(descs.len() as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&st.sw_row_peaks.buf, 0, &st.sw_staging.buf, 0, total_peak_bytes as u64);
            enc.copy_buffer_to_buffer(&st.sw_trace.buf, 0, &st.sw_staging.buf, total_peak_bytes as u64, total_trace_bytes as u64);
            eng.queue.submit(Some(enc.finish()));

            let slice = st.sw_staging.buf.slice(..total_read_bytes as u64);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            eng.device.poll(wgpu::Maintain::Wait);
            rx.recv().ok()?.ok()?;

            let view = slice.get_mapped_range();
            let all_bytes: &[u8] = &view;
            let peaks_words: &[u32] = bytemuck::cast_slice(&all_bytes[..total_peak_bytes]);
            let trace_words: &[u32] = bytemuck::cast_slice(&all_bytes[total_peak_bytes..total_read_bytes]);

            for d in &descs {
                let la = d.la as usize;
                let lb = d.lb as usize;
                let p_off = d.row_peak_off as usize;
                let t_off = d.trace_off as usize;
                let t_len = ((la + 15) / 16) * lb;

                let mut pair_peaks: Vec<(i32, usize, usize)> = Vec::new();
                let mut max_sc = 0i32;
                for r0 in 0..la {
                    let pk = peaks_words[p_off + r0];
                    if pk != 0 {
                        let sc = (pk >> 11) as i32;
                        let end_j = (pk & 2047) as usize;
                        max_sc = max_sc.max(sc);
                        pair_peaks.push((sc, r0 + 1, end_j));
                    }
                }
                pair_peaks.sort_unstable_by(|x, y| y.0.cmp(&x.0));
                let packed_trace = if !pair_peaks.is_empty() {
                    trace_words[t_off..t_off + t_len].to_vec()
                } else {
                    Vec::new()
                };
                out.push(GpuSwPairOutput {
                    la,
                    lb,
                    max_score: max_sc,
                    peaks: pair_peaks,
                    packed_trace,
                });
            }
            drop(view);
            st.sw_staging.buf.unmap();
            cursor += descs.len();
        }

        Some(out)
    }
}

#[cfg(feature = "gpu")]
pub(crate) fn try_sw_all_pairs_peaks_gpu(
    seqs: &[Vec<u8>],
    pairs: &[(usize, usize)],
    use_rna_stem: bool,
    stem_props: &[Vec<i32>],
    is_protein: bool,
    peak_floor: i32,
) -> Option<Vec<GpuSwPairOutput>> {
    imp::try_sw_all_pairs_peaks_gpu(seqs, pairs, use_rna_stem, stem_props, is_protein, peak_floor)
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_align_profiles_gotoh_gpu(
    la: usize,
    lb: usize,
    freq_a: &[[f64; 4]],
    freq_b: &[[f64; 4]],
    aa_freq_a: &[[f64; 20]],
    aa_freq_b: &[[f64; 20]],
    cons_bonus: &[i32],
    open_pen_a: &[i32],
    open_pen_b: &[i32],
    gap_ext: i32,
    free_leading_gaps: bool,
    is_protein: bool,
) -> Option<GpuGotohDpResult> {
    imp::try_align_profiles_gotoh_gpu(
        la,
        lb,
        freq_a,
        freq_b,
        aa_freq_a,
        aa_freq_b,
        cons_bonus,
        open_pen_a,
        open_pen_b,
        gap_ext,
        free_leading_gaps,
        is_protein,
    )
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::prng_util::DeterministicLcg64;
    use std::time::Instant;

    fn random_dna(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = DeterministicLcg64::new(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        (0..len).map(|_| bases[(rng.next_u64() as usize) % 4]).collect()
    }

    fn mutate_dna(src: &[u8], mut_rate: f64, seed: u64) -> Vec<u8> {
        let mut rng = DeterministicLcg64::new(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        let mut out = Vec::with_capacity(src.len());
        for &b in src {
            let u = rng.next_f64();
            if u < mut_rate * 0.15 {
                // deletion
                continue;
            } else if u < mut_rate * 0.30 {
                out.push(b);
                out.push(bases[(rng.next_u64() as usize) % 4]);
            } else if u < mut_rate {
                out.push(bases[(rng.next_u64() as usize) % 4]);
            } else {
                out.push(b);
            }
        }
        out
    }

    #[test]
    fn test_gpu_msa_sw_and_profile_gotoh_parity_and_speedup() {
        let backend = crate::gpu_phylo::gpu_backend_info().expect("GPU backend required");
        eprintln!("[gpu_msa test] Detected GPU backend: {}", backend);

        // 1. All-pairs Smith-Waterman parity & speedup on 32 seqs x ~750 bp (496 pairs)
        let backbone = random_dna(760, 42);
        let seqs: Vec<Vec<u8>> = (0..32)
            .map(|i| mutate_dna(&backbone, 0.08 + (i as f64) * 0.004, 100 + i as u64))
            .collect();
        let pairs: Vec<(usize, usize)> = (0..seqs.len())
            .flat_map(|a| ((a + 1)..seqs.len()).map(move |b| (a, b)))
            .collect();

        let t_cpu_sw = Instant::now();
        let cpu_peaks: Vec<(usize, i32)> = pairs
            .iter()
            .map(|&(a, b)| {
                let tracts = crate::mafft_native::extract_smith_waterman_local_tracts_pub(
                    &seqs[a],
                    &seqs[b],
                    false,
                    &[],
                    &[],
                    false,
                );
                (tracts.len(), tracts.iter().map(|t| t.2).sum())
            })
            .collect();
        let cpu_sw_ms = t_cpu_sw.elapsed().as_secs_f64() * 1000.0;

        let t_gpu_sw = Instant::now();
        let gpu_sw = try_sw_all_pairs_peaks_gpu(&seqs, &pairs, false, &[], false, 680)
            .expect("GPU SW batch succeeded");
        let gpu_sw_ms = t_gpu_sw.elapsed().as_secs_f64() * 1000.0;

        // Warm call to measure steady-state kernel speed
        let t_gpu_hot = Instant::now();
        let _ = try_sw_all_pairs_peaks_gpu(&seqs, &pairs, false, &[], false, 680)
            .expect("GPU SW hot succeeded");
        let gpu_sw_hot_ms = t_gpu_hot.elapsed().as_secs_f64() * 1000.0;

        let mut exact_pairs = 0usize;
        let mut total_cpu_len = 0usize;
        let mut total_gpu_len = 0usize;
        for (pi, &(a, b)) in pairs.iter().enumerate() {
            let gpu_tracts = crate::mafft_native::extract_sw_tracts_from_gpu_pub(
                &seqs[a],
                &seqs[b],
                false,
                &gpu_sw[pi],
            );
            let glen = gpu_tracts.len();
            let clen = cpu_peaks[pi].0;
            if glen == clen {
                exact_pairs += 1;
            }
            assert!(
                (glen as isize - clen as isize).abs() <= 24,
                "SW tract count diverged too far on pair ({}, {}): gpu={} cpu={}",
                a,
                b,
                glen,
                clen
            );
            total_gpu_len += glen;
            total_cpu_len += clen;
        }
        let concord_pct = (total_gpu_len.min(total_cpu_len) as f64 / total_cpu_len.max(1) as f64) * 100.0;
        assert!(
            concord_pct >= 99.0,
            "SW batch concordance {:.2}% < 99.0%",
            concord_pct
        );
        eprintln!(
            "[gpu_msa test] 32-seq (496 pairs, ~760bp) Smith-Waterman: CPU={:.2} ms, GPU(cold)={:.2} ms, GPU(hot)={:.2} ms ({:.1}x vs 1T-CPU), exact_pairs={}/{}, len_concord={:.3}%",
            cpu_sw_ms,
            gpu_sw_ms,
            gpu_sw_hot_ms,
            cpu_sw_ms / gpu_sw_hot_ms.max(0.01),
            exact_pairs,
            pairs.len(),
            concord_pct
        );

        // 2. Profile Gotoh DP parity on 1000 x 1000 nucleotide profiles & 500 x 500 protein BLOSUM62 profiles
        for &(la, lb, is_prot) in &[(1000usize, 1000usize, false), (500usize, 500usize, true)] {
            let mut rng = DeterministicLcg64::new(if is_prot { 909 } else { 707 });
            let freq_a: Vec<[f64; 4]> = (0..la)
                .map(|_| {
                    let mut f = [0.0; 4];
                    f[(rng.next_u64() as usize) % 4] = 0.8;
                    f[(rng.next_u64() as usize) % 4] += 0.2;
                    f
                })
                .collect();
            let freq_b: Vec<[f64; 4]> = (0..lb)
                .map(|_| {
                    let mut f = [0.0; 4];
                    f[(rng.next_u64() as usize) % 4] = 0.8;
                    f[(rng.next_u64() as usize) % 4] += 0.2;
                    f
                })
                .collect();
            let aa_a: Vec<[f64; 20]> = if is_prot {
                (0..la)
                    .map(|_| {
                        let mut f = [0.0; 20];
                        f[(rng.next_u64() as usize) % 20] = 0.75;
                        f[(rng.next_u64() as usize) % 20] += 0.25;
                        f
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let aa_b: Vec<[f64; 20]> = if is_prot {
                (0..lb)
                    .map(|_| {
                        let mut f = [0.0; 20];
                        f[(rng.next_u64() as usize) % 20] = 0.75;
                        f[(rng.next_u64() as usize) % 20] += 0.25;
                        f
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let cons_bonus = vec![0i32; la * lb];
            let open_a = vec![if is_prot { -420 } else { -460 }; la];
            let open_b = vec![if is_prot { -420 } else { -460 }; lb];
            let gap_ext = if is_prot { -18 } else { -12 };

            let t_cpu = Instant::now();
            let (cpu_steps, cpu_best) = crate::mafft_native::gotoh_cpu_reference_for_test(
                la,
                lb,
                &freq_a,
                &freq_b,
                &aa_a,
                &aa_b,
                &cons_bonus,
                &open_a,
                &open_b,
                gap_ext,
                true,
                true,
                is_prot,
            );
            let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

            let t_gpu = Instant::now();
            let gpu_dp = try_align_profiles_gotoh_gpu(
                la,
                lb,
                &freq_a,
                &freq_b,
                &aa_a,
                &aa_b,
                &cons_bonus,
                &open_a,
                &open_b,
                gap_ext,
                true,
                is_prot,
            )
            .expect("GPU Gotoh profile succeeded");
            let (gpu_steps, gpu_best) = crate::mafft_native::traceback_gpu_gotoh_for_test(
                &gpu_dp,
                true,
            );
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;

            let t_gpu_hot = Instant::now();
            let gpu_dp2 = try_align_profiles_gotoh_gpu(
                la,
                lb,
                &freq_a,
                &freq_b,
                &aa_a,
                &aa_b,
                &cons_bonus,
                &open_a,
                &open_b,
                gap_ext,
                true,
                is_prot,
            )
            .expect("GPU Gotoh profile hot succeeded");
            let _ = crate::mafft_native::traceback_gpu_gotoh_for_test(&gpu_dp2, true);
            let gpu_hot_ms = t_gpu_hot.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(gpu_best, cpu_best, "Gotoh best score mismatch (prot={})", is_prot);
            assert_eq!(gpu_steps, cpu_steps, "Gotoh traceback steps mismatch (prot={})", is_prot);
            eprintln!(
                "[gpu_msa test] Profile Gotoh {}x{} (prot={}): CPU={:.2} ms, GPU(cold)={:.2} ms, GPU(hot)={:.2} ms, best_score={} (exact match)",
                la, lb, is_prot, cpu_ms, gpu_ms, gpu_hot_ms, gpu_best
            );
        }
    }
}
