//! Phase 3 GPU-Accelerated 61-State Codon `dN/dS` & Bitwise 64-Taxon Quartet MSC (`wgpu` / WGSL)
//!
//! Opt-in via `--features gpu` and bypassable at runtime via `CRV_DISABLE_GPU=1`.
//! Shares the singleton `wgpu::Device` and `wgpu::Queue` from `gpu_phylo::shared_gpu_device_queue()`.
//!
//! 1. **Kernel 3A (`try_eval_codon_classes_gpu`)**: Batched 61-state / 60-state Goldman–Yang
//!    codon Felsenstein pruning across `M >= 1` site classes (`M0`, `M2a`, `21`-class 4D BEB grid)
//!    in a single GPU dispatch (`64`-thread workgroups with shared conditional buffers & log-scaling).
//! 2. **Kernel 3B (`GpuQuartetSession`)**: Exact `64`-bit integer bitwise quartet tripartition
//!    scoring (`ASTRAL`-equivalent DP weights) using hardware WGSL `countOneBits` (`POPC`) and
//!    `vec2<u32>` carry-add accumulation for zero-rounding bit-exact `u64` parity.

use crate::codon_selection::{CodonAlignmentPatterns, CodonModelSpace, CodonTree, GoldmanYangEigenSystem};

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_codon_classes_gpu(
    _tree: &CodonTree,
    _pats: &CodonAlignmentPatterns,
    _space: &CodonModelSpace,
    _class_eigs: &[(&GoldmanYangEigenSystem, Option<&GoldmanYangEigenSystem>)],
    _branch_scale: f64,
) -> Option<Vec<Vec<f64>>> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) struct GpuQuartetSession;

#[cfg(not(feature = "gpu"))]
impl GpuQuartetSession {
    pub(crate) fn new(_binary_parts: &[([u64; 3], u64)]) -> Option<Self> {
        None
    }

    pub(crate) fn eval_tripartitions_batch(&self, _queries: &[(u64, u64, u64)]) -> Option<Vec<u64>> {
        None
    }
}

#[cfg(feature = "gpu")]
pub(crate) use imp::GpuQuartetSession;

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_codon_classes_gpu(
    tree: &CodonTree,
    pats: &CodonAlignmentPatterns,
    space: &CodonModelSpace,
    class_eigs: &[(&GoldmanYangEigenSystem, Option<&GoldmanYangEigenSystem>)],
    branch_scale: f64,
) -> Option<Vec<Vec<f64>>> {
    imp::try_eval_codon_classes_gpu(tree, pats, space, class_eigs, branch_scale)
}

#[cfg(feature = "gpu")]
mod imp {
    use super::{CodonAlignmentPatterns, CodonModelSpace, CodonTree, GoldmanYangEigenSystem};
    use crate::gpu_phylo::shared_gpu_device_queue;
    use bytemuck::{Pod, Zeroable};
    use rayon::prelude::*;
    use std::sync::{Mutex, OnceLock};

    const MAX_CODON_GPU_NODES: usize = 60;
    const MIN_CODON_GPU_WORK: usize = 256;
    const MIN_QUARTET_QUERIES: usize = 128;
    const MIN_QUARTET_PARTS: usize = 16;

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct CodonParams {
        n_pats: u32,
        n_taxa: u32,
        n_nodes: u32,
        n_states: u32,
        n_classes: u32,
        root: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct CodonNodeMeta {
        taxon_idx: i32,
        first_child: u32,
        child_count: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct QuartetParams {
        n_queries: u32,
        n_parts: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct QuartetGtPart {
        g0_lo: u32,
        g0_hi: u32,
        g1_lo: u32,
        g1_hi: u32,
        g2_lo: u32,
        g2_hi: u32,
        mult: u32,
        _pad: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct QuartetQuery {
        y_lo: u32,
        y_hi: u32,
        z_lo: u32,
        z_hi: u32,
        o_lo: u32,
        o_hi: u32,
        _pad0: u32,
        _pad1: u32,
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

        fn ensure(&mut self, device: &wgpu::Device, need: usize) {
            let need = need.max(256);
            if need <= self.cap {
                return;
            }
            let new_cap = need.next_power_of_two();
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap as u64,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.cap = new_cap;
        }
    }

    struct CodonMscGpuState {
        // Kernel 3A buffers
        c_params: DynBuf,
        c_meta: DynBuf,
        c_postorder: DynBuf,
        c_children: DynBuf,
        c_pats: DynBuf,
        c_pi: DynBuf,
        c_pmats: DynBuf,
        c_out: DynBuf,
        c_staging: DynBuf,

        // Kernel 3B buffers
        q_params: DynBuf,
        q_queries: DynBuf,
        q_out: DynBuf,
        q_staging: DynBuf,
    }

    struct GpuCodonMscEngine {
        device: &'static wgpu::Device,
        queue: &'static wgpu::Queue,
        c_bgl: wgpu::BindGroupLayout,
        c_pipe: wgpu::ComputePipeline,
        q_bgl: wgpu::BindGroupLayout,
        q_pipe: wgpu::ComputePipeline,
        state: Mutex<CodonMscGpuState>,
    }

    static CODON_MSC_ENGINE: OnceLock<Option<GpuCodonMscEngine>> = OnceLock::new();

    const CODON_PRUNE_WGSL: &str = r#"
struct CodonParams {
    n_pats: u32,
    n_taxa: u32,
    n_nodes: u32,
    n_states: u32,
    n_classes: u32,
    root: u32,
    _pad0: u32,
    _pad1: u32,
};

struct CodonNodeMeta {
    taxon_idx: i32,
    first_child: u32,
    child_count: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: CodonParams;
@group(0) @binding(1) var<storage, read> node_meta: array<CodonNodeMeta>;
@group(0) @binding(2) var<storage, read> postorder: array<u32>;
@group(0) @binding(3) var<storage, read> children: array<u32>;
@group(0) @binding(4) var<storage, read> patterns: array<u32>;
@group(0) @binding(5) var<storage, read> pi_eq: array<f32>;
@group(0) @binding(6) var<storage, read> pmats: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_lnl: array<f32>;

var<workgroup> cond: array<f32, 3840>; // up to 60 nodes x 64 states = 15,360 bytes
var<workgroup> wg_red: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let p_idx = wgid.x;
    let c_idx = wgid.y;
    if (p_idx >= params.n_pats || c_idx >= params.n_classes) {
        return;
    }
    let tid = lid.x;
    let ns = params.n_states;
    let nn = params.n_nodes;
    let pat_base = p_idx * params.n_taxa;
    let class_pmat_base = c_idx * nn * ns * ns;

    var log_scale: f32 = 0.0;

    for (var pi: u32 = 0u; pi < nn; pi = pi + 1u) {
        let u = postorder[pi];
        let nm = node_meta[u];
        let u_base = u * 64u;

        if (nm.child_count == 0u) {
            if (tid < ns) {
                if (nm.taxon_idx >= 0) {
                    let obs = patterns[pat_base + u32(nm.taxon_idx)];
                    if (obs < ns) {
                        cond[u_base + tid] = select(0.0, 1.0, tid == obs);
                    } else {
                        cond[u_base + tid] = 1.0;
                    }
                } else {
                    cond[u_base + tid] = 1.0;
                }
            }
            workgroupBarrier();
        } else {
            var pval: f32 = 1.0;
            if (tid < ns) {
                for (var ck: u32 = 0u; ck < nm.child_count; ck = ck + 1u) {
                    let ch = children[nm.first_child + ck];
                    let p_row = class_pmat_base + (ch * ns + tid) * ns;
                    let ch_base = ch * 64u;
                    var sum: f32 = 0.0;
                    for (var j: u32 = 0u; j < ns; j = j + 1u) {
                        sum = sum + pmats[p_row + j] * cond[ch_base + j];
                    }
                    pval = pval * sum;
                }
            } else {
                pval = 0.0;
            }
            wg_red[tid] = pval;
            workgroupBarrier();

            for (var s: u32 = 32u; s >= 1u; s = s >> 1u) {
                if (tid < s) {
                    wg_red[tid] = max(wg_red[tid], wg_red[tid + s]);
                }
                workgroupBarrier();
            }
            let max_v = wg_red[0];
            if (max_v > 0.0 && max_v < 1e-10) {
                if (tid < ns) {
                    pval = pval / max_v;
                }
                log_scale = log_scale + log(max_v);
            }
            if (tid < ns) {
                cond[u_base + tid] = pval;
            }
            workgroupBarrier();
        }
    }

    let r_base = params.root * 64u;
    if (tid < ns) {
        wg_red[tid] = pi_eq[tid] * cond[r_base + tid];
    } else {
        wg_red[tid] = 0.0;
    }
    workgroupBarrier();

    for (var s: u32 = 32u; s >= 1u; s = s >> 1u) {
        if (tid < s) {
            wg_red[tid] = wg_red[tid] + wg_red[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let lnl = log(max(wg_red[0], 1e-37)) + log_scale;
        out_lnl[c_idx * params.n_pats + p_idx] = lnl;
    }
}
"#;

    const QUARTET_MSC_WGSL: &str = r#"
struct QuartetParams {
    n_queries: u32,
    n_parts: u32,
    _pad0: u32,
    _pad1: u32,
};

struct QuartetGtPart {
    g0_lo: u32,
    g0_hi: u32,
    g1_lo: u32,
    g1_hi: u32,
    g2_lo: u32,
    g2_hi: u32,
    mult: u32,
    _pad: u32,
};

struct QuartetQuery {
    y_lo: u32,
    y_hi: u32,
    z_lo: u32,
    z_hi: u32,
    o_lo: u32,
    o_hi: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: QuartetParams;
@group(0) @binding(1) var<storage, read> parts: array<QuartetGtPart>;
@group(0) @binding(2) var<storage, read> queries: array<QuartetQuery>;
@group(0) @binding(3) var<storage, read_write> out_weights: array<vec2<u32>>;

var<workgroup> wg_lo: array<u32, 64>;
var<workgroup> wg_hi: array<u32, 64>;

fn popc64(a_lo: u32, a_hi: u32, b_lo: u32, b_hi: u32) -> u32 {
    return countOneBits(a_lo & b_lo) + countOneBits(a_hi & b_hi);
}

fn mul_u32_wide(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn add_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let qid = wgid.x;
    if (qid >= params.n_queries) {
        return;
    }
    let tid = lid.x;
    let q = queries[qid];
    var acc: vec2<u32> = vec2<u32>(0u, 0u);

    for (var k: u32 = tid; k < params.n_parts; k = k + 64u) {
        let gp = parts[k];
        let y0 = popc64(q.y_lo, q.y_hi, gp.g0_lo, gp.g0_hi);
        let y1 = popc64(q.y_lo, q.y_hi, gp.g1_lo, gp.g1_hi);
        let y2 = popc64(q.y_lo, q.y_hi, gp.g2_lo, gp.g2_hi);

        let z0 = popc64(q.z_lo, q.z_hi, gp.g0_lo, gp.g0_hi);
        let z1 = popc64(q.z_lo, q.z_hi, gp.g1_lo, gp.g1_hi);
        let z2 = popc64(q.z_lo, q.z_hi, gp.g2_lo, gp.g2_hi);

        let o0 = popc64(q.o_lo, q.o_hi, gp.g0_lo, gp.g0_hi);
        let o1 = popc64(q.o_lo, q.o_hi, gp.g1_lo, gp.g1_hi);
        let o2 = popc64(q.o_lo, q.o_hi, gp.g2_lo, gp.g2_hi);

        let c_o0 = (o0 * select(0u, o0 - 1u, o0 > 0u)) >> 1u;
        let c_o1 = (o1 * select(0u, o1 - 1u, o1 > 0u)) >> 1u;
        let c_o2 = (o2 * select(0u, o2 - 1u, o2 > 0u)) >> 1u;

        let c_z0 = (z0 * select(0u, z0 - 1u, z0 > 0u)) >> 1u;
        let c_z1 = (z1 * select(0u, z1 - 1u, z1 > 0u)) >> 1u;
        let c_z2 = (z2 * select(0u, z2 - 1u, z2 > 0u)) >> 1u;

        let c_y0 = (y0 * select(0u, y0 - 1u, y0 > 0u)) >> 1u;
        let c_y1 = (y1 * select(0u, y1 - 1u, y1 > 0u)) >> 1u;
        let c_y2 = (y2 * select(0u, y2 - 1u, y2 > 0u)) >> 1u;

        var w: u32 = c_o0 * (y1 * z2 + y2 * z1) + c_o1 * (y0 * z2 + y2 * z0) + c_o2 * (y0 * z1 + y1 * z0);
        w = w + c_z0 * (y1 * o2 + y2 * o1) + c_z1 * (y0 * o2 + y2 * o0) + c_z2 * (y0 * o1 + y1 * o0);
        w = w + c_y0 * (z1 * o2 + z2 * o1) + c_y1 * (z0 * o2 + z2 * o0) + c_y2 * (z0 * o1 + z1 * o0);

        acc = add_u64(acc, mul_u32_wide(w, gp.mult));
    }

    wg_lo[tid] = acc.x;
    wg_hi[tid] = acc.y;
    workgroupBarrier();

    for (var s: u32 = 32u; s >= 1u; s = s >> 1u) {
        if (tid < s) {
            let sum = add_u64(vec2<u32>(wg_lo[tid], wg_hi[tid]), vec2<u32>(wg_lo[tid + s], wg_hi[tid + s]));
            wg_lo[tid] = sum.x;
            wg_hi[tid] = sum.y;
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        out_weights[qid] = vec2<u32>(wg_lo[0], wg_hi[0]);
    }
}
"#;

    fn get_engine() -> Option<&'static GpuCodonMscEngine> {
        CODON_MSC_ENGINE.get_or_init(|| init_engine()).as_ref()
    }

    fn init_engine() -> Option<GpuCodonMscEngine> {
        let (device, queue) = shared_gpu_device_queue()?;
        let c_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("codon-prune-wgsl"),
            source: wgpu::ShaderSource::Wgsl(CODON_PRUNE_WGSL.into()),
        });
        let q_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("quartet-msc-wgsl"),
            source: wgpu::ShaderSource::Wgsl(QUARTET_MSC_WGSL.into()),
        });

        let uni = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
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

        let c_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("codon-prune-bgl"),
            entries: &[uni(0), ro(1), ro(2), ro(3), ro(4), ro(5), ro(6), rw(7)],
        });
        let c_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("codon-prune-pl"),
            bind_group_layouts: &[&c_bgl],
            push_constant_ranges: &[],
        });
        let c_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("codon-prune-pipe"),
            layout: Some(&c_pl),
            module: &c_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let q_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("quartet-msc-bgl"),
            entries: &[uni(0), ro(1), ro(2), rw(3)],
        });
        let q_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("quartet-msc-pl"),
            bind_group_layouts: &[&q_bgl],
            push_constant_ranges: &[],
        });
        let q_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("quartet-msc-pipe"),
            layout: Some(&q_pl),
            module: &q_mod,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let u_uni = wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST;
        let u_ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let u_out = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let u_map = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;

        let state = CodonMscGpuState {
            c_params: DynBuf::new(device, 256, u_uni, "codon-params"),
            c_meta: DynBuf::new(device, 4096, u_ro, "codon-meta"),
            c_postorder: DynBuf::new(device, 1024, u_ro, "codon-postorder"),
            c_children: DynBuf::new(device, 1024, u_ro, "codon-children"),
            c_pats: DynBuf::new(device, 256 * 1024, u_ro, "codon-pats"),
            c_pi: DynBuf::new(device, 512, u_ro, "codon-pi"),
            c_pmats: DynBuf::new(device, 16 * 1024 * 1024, u_ro, "codon-pmats"),
            c_out: DynBuf::new(device, 256 * 1024, u_out, "codon-out"),
            c_staging: DynBuf::new(device, 256 * 1024, u_map, "codon-staging"),

            q_params: DynBuf::new(device, 256, u_uni, "quartet-params"),
            q_queries: DynBuf::new(device, 256 * 1024, u_ro, "quartet-queries"),
            q_out: DynBuf::new(device, 128 * 1024, u_out, "quartet-out"),
            q_staging: DynBuf::new(device, 128 * 1024, u_map, "quartet-staging"),
        };

        Some(GpuCodonMscEngine {
            device,
            queue,
            c_bgl,
            c_pipe,
            q_bgl,
            q_pipe,
            state: Mutex::new(state),
        })
    }

    pub(super) fn try_eval_codon_classes_gpu(
        tree: &CodonTree,
        pats: &CodonAlignmentPatterns,
        space: &CodonModelSpace,
        class_eigs: &[(&GoldmanYangEigenSystem, Option<&GoldmanYangEigenSystem>)],
        branch_scale: f64,
    ) -> Option<Vec<Vec<f64>>> {
        let n_nodes = tree.nodes.len();
        let n_states = space.sense_to_64.len();
        let n_pats = pats.patterns.len();
        let n_classes = class_eigs.len();
        if n_nodes == 0
            || n_nodes > MAX_CODON_GPU_NODES
            || n_states == 0
            || n_states > 64
            || n_pats == 0
            || n_classes == 0
        {
            return None;
        }
        let n_internal = tree.nodes.iter().filter(|nd| !nd.children.is_empty()).count();
        if n_pats * n_internal.max(1) * n_classes < MIN_CODON_GPU_WORK {
            return None;
        }

        let eng = get_engine()?;

        let mut node_meta = Vec::with_capacity(n_nodes);
        let mut flat_children = Vec::new();
        for nd in &tree.nodes {
            let first = flat_children.len() as u32;
            for &ch in &nd.children {
                flat_children.push(ch as u32);
            }
            node_meta.push(CodonNodeMeta {
                taxon_idx: nd.taxon_idx.map(|t| t as i32).unwrap_or(-1),
                first_child: first,
                child_count: nd.children.len() as u32,
                _pad: 0,
            });
        }
        if flat_children.is_empty() {
            flat_children.push(0);
        }
        let postorder_u32: Vec<u32> = tree.postorder.iter().map(|&u| u as u32).collect();
        let mut flat_pats: Vec<u32> = Vec::with_capacity(n_pats * pats.n_taxa);
        for col in &pats.patterns {
            for &st_opt in col {
                flat_pats.push(st_opt.map(|s| s as u32).unwrap_or(255));
            }
        }
        let pi_f32: Vec<f32> = space.pi.iter().map(|&v| v as f32).collect();

        // Compute transition matrices in parallel across (class, node) on CPU (~microseconds)
        let jobs: Vec<(usize, usize)> = (0..n_classes)
            .flat_map(|ci| (0..n_nodes).map(move |ni| (ci, ni)))
            .collect();
        let stride = n_states * n_states;
        let mats_per_job: Vec<Vec<f32>> = jobs
            .into_par_iter()
            .map(|(ci, ni)| {
                if ni == tree.root {
                    vec![0.0f32; stride]
                } else {
                    let nd = &tree.nodes[ni];
                    let (bg_eig, fg_eig) = class_eigs[ci];
                    let eig = if nd.branch_label == 1 {
                        fg_eig.unwrap_or(bg_eig)
                    } else {
                        bg_eig
                    };
                    eig.transition_matrix(nd.branch_length * branch_scale)
                        .into_iter()
                        .map(|v| v as f32)
                        .collect()
                }
            })
            .collect();
        let mut flat_pmats = Vec::with_capacity(n_classes * n_nodes * stride);
        for v in mats_per_job {
            flat_pmats.extend_from_slice(&v);
        }

        let total_out_floats = n_classes * n_pats;
        let out_bytes = total_out_floats * 4;
        let cp = CodonParams {
            n_pats: n_pats as u32,
            n_taxa: pats.n_taxa as u32,
            n_nodes: n_nodes as u32,
            n_states: n_states as u32,
            n_classes: n_classes as u32,
            root: tree.root as u32,
            _pad0: 0,
            _pad1: 0,
        };

        let mut st = eng.state.lock().ok()?;
        st.c_meta.ensure(eng.device, node_meta.len() * std::mem::size_of::<CodonNodeMeta>());
        st.c_postorder.ensure(eng.device, postorder_u32.len() * 4);
        st.c_children.ensure(eng.device, flat_children.len() * 4);
        st.c_pats.ensure(eng.device, flat_pats.len() * 4);
        st.c_pi.ensure(eng.device, pi_f32.len() * 4);
        st.c_pmats.ensure(eng.device, flat_pmats.len() * 4);
        st.c_out.ensure(eng.device, out_bytes);
        st.c_staging.ensure(eng.device, out_bytes);

        eng.queue.write_buffer(&st.c_params.buf, 0, bytemuck::bytes_of(&cp));
        eng.queue.write_buffer(&st.c_meta.buf, 0, bytemuck::cast_slice(&node_meta));
        eng.queue.write_buffer(&st.c_postorder.buf, 0, bytemuck::cast_slice(&postorder_u32));
        eng.queue.write_buffer(&st.c_children.buf, 0, bytemuck::cast_slice(&flat_children));
        eng.queue.write_buffer(&st.c_pats.buf, 0, bytemuck::cast_slice(&flat_pats));
        eng.queue.write_buffer(&st.c_pi.buf, 0, bytemuck::cast_slice(&pi_f32));
        eng.queue.write_buffer(&st.c_pmats.buf, 0, bytemuck::cast_slice(&flat_pmats));

        let bg = eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("codon-prune-bg"),
            layout: &eng.c_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: st.c_params.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: st.c_meta.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: st.c_postorder.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: st.c_children.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: st.c_pats.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: st.c_pi.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: st.c_pmats.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: st.c_out.buf.as_entire_binding() },
            ],
        });

        let mut enc = eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("codon-prune-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("codon-prune-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&eng.c_pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(n_pats as u32, n_classes as u32, 1);
        }
        enc.copy_buffer_to_buffer(&st.c_out.buf, 0, &st.c_staging.buf, 0, out_bytes as u64);
        eng.queue.submit(Some(enc.finish()));

        let slice = st.c_staging.buf.slice(..out_bytes as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        eng.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let view = slice.get_mapped_range();
        let lnls_f32: &[f32] = bytemuck::cast_slice(&view);
        let mut results = Vec::with_capacity(n_classes);
        for ci in 0..n_classes {
            let base = ci * n_pats;
            let v: Vec<f64> = lnls_f32[base..base + n_pats]
                .iter()
                .map(|&lv| (lv as f64).exp().max(1e-300))
                .collect();
            results.push(v);
        }
        drop(view);
        st.c_staging.buf.unmap();
        Some(results)
    }

    pub(crate) struct GpuQuartetSession {
        eng: &'static GpuCodonMscEngine,
        parts_buf: wgpu::Buffer,
        n_parts: usize,
    }

    impl GpuQuartetSession {
        pub(crate) fn new(binary_parts: &[([u64; 3], u64)]) -> Option<Self> {
            if binary_parts.len() < MIN_QUARTET_PARTS {
                return None;
            }
            let eng = get_engine()?;
            let gpu_parts: Vec<QuartetGtPart> = binary_parts
                .iter()
                .map(|&(p, mult)| QuartetGtPart {
                    g0_lo: p[0] as u32,
                    g0_hi: (p[0] >> 32) as u32,
                    g1_lo: p[1] as u32,
                    g1_hi: (p[1] >> 32) as u32,
                    g2_lo: p[2] as u32,
                    g2_hi: (p[2] >> 32) as u32,
                    mult: mult.min(u32::MAX as u64) as u32,
                    _pad: 0,
                })
                .collect();
            use wgpu::util::DeviceExt;
            let parts_buf = eng.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("quartet-session-parts"),
                contents: bytemuck::cast_slice(&gpu_parts),
                usage: wgpu::BufferUsages::STORAGE,
            });
            Some(Self {
                eng,
                parts_buf,
                n_parts: binary_parts.len(),
            })
        }

        pub(crate) fn eval_tripartitions_batch(&self, queries: &[(u64, u64, u64)]) -> Option<Vec<u64>> {
            if queries.len() < MIN_QUARTET_QUERIES {
                return None;
            }
            let nq = queries.len();
            let gpu_q: Vec<QuartetQuery> = queries
                .iter()
                .map(|&(y, z, o)| QuartetQuery {
                    y_lo: y as u32,
                    y_hi: (y >> 32) as u32,
                    z_lo: z as u32,
                    z_hi: (z >> 32) as u32,
                    o_lo: o as u32,
                    o_hi: (o >> 32) as u32,
                    _pad0: 0,
                    _pad1: 0,
                })
                .collect();

            let out_bytes = nq * 8;
            let qp = QuartetParams {
                n_queries: nq as u32,
                n_parts: self.n_parts as u32,
                _pad0: 0,
                _pad1: 0,
            };

            let mut st = self.eng.state.lock().ok()?;
            st.q_queries.ensure(self.eng.device, gpu_q.len() * std::mem::size_of::<QuartetQuery>());
            st.q_out.ensure(self.eng.device, out_bytes);
            st.q_staging.ensure(self.eng.device, out_bytes);

            self.eng.queue.write_buffer(&st.q_params.buf, 0, bytemuck::bytes_of(&qp));
            self.eng.queue.write_buffer(&st.q_queries.buf, 0, bytemuck::cast_slice(&gpu_q));

            let bg = self.eng.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("quartet-msc-bg"),
                layout: &self.eng.q_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: st.q_params.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.parts_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: st.q_queries.buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: st.q_out.buf.as_entire_binding() },
                ],
            });

            let mut enc = self.eng.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("quartet-msc-enc"),
            });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("quartet-msc-pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.eng.q_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(nq as u32, 1, 1);
            }
            enc.copy_buffer_to_buffer(&st.q_out.buf, 0, &st.q_staging.buf, 0, out_bytes as u64);
            self.eng.queue.submit(Some(enc.finish()));

            let slice = st.q_staging.buf.slice(..out_bytes as u64);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.eng.device.poll(wgpu::Maintain::Wait);
            rx.recv().ok()?.ok()?;

            let view = slice.get_mapped_range();
            let words: &[u32] = bytemuck::cast_slice(&view);
            let mut weights = Vec::with_capacity(nq);
            for qi in 0..nq {
                let lo = words[qi * 2] as u64;
                let hi = words[qi * 2 + 1] as u64;
                weights.push((hi << 32) | lo);
            }
            drop(view);
            st.q_staging.buf.unmap();
            Some(weights)
        }
    }
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::codon_selection::{
        evaluate_pattern_likelihoods_single_class_cpu, CodonAlignmentPatterns, CodonModelSpace,
        CodonTree, GoldmanYangEigenSystem,
    };
    use crate::prng_util::DeterministicLcg64;
    use std::time::Instant;

    #[test]
    fn test_gpu_codon_pruning_and_quartet_msc_parity() {
        let backend = crate::gpu_phylo::gpu_backend_info().expect("GPU backend required");
        eprintln!("[gpu_codon_msc test] Detected GPU backend: {}", backend);

        // 1. 61-State Goldman-Yang Codon Pruning across 21 BEB classes (16 taxa x 400 patterns)
        let n_taxa = 16usize;
        let taxon_names: Vec<String> = (0..n_taxa).map(|i| format!("T{:02}", i + 1)).collect();
        let nwk = "(((T01:0.05,T02:0.06):0.04,(T03:0.07,T04:0.05):0.03):0.05,(((T05:0.08,T06:0.04):0.03,(T07:0.05,T08:0.06):0.04):0.03,(((T09:0.05,T10:0.07):0.04,(T11:0.06,T12:0.05):0.03):0.03,((T13:0.07,T14:0.04):0.05,(T15:0.06,T16:0.05):0.04):0.03):0.04):0.04);";
        let tree = CodonTree::parse_newick(nwk, &taxon_names);

        let mut rng = DeterministicLcg64::new(13579);
        let bases = [b'T', b'C', b'A', b'G'];
        let mut seqs: Vec<(String, String)> = Vec::with_capacity(n_taxa);
        let n_codons = 420usize;
        let mut base_seq = Vec::with_capacity(n_codons * 3);
        for _ in 0..n_codons {
            loop {
                let c = [
                    bases[(rng.next_u64() as usize) % 4],
                    bases[(rng.next_u64() as usize) % 4],
                    bases[(rng.next_u64() as usize) % 4],
                ];
                if crate::codon_selection::codon_bytes_to_64idx(&c)
                    .map(|idx| crate::codon_selection::translate_codon_64(idx, 0) != '*')
                    .unwrap_or(false)
                {
                    base_seq.extend_from_slice(&c);
                    break;
                }
            }
        }
        for t in 0..n_taxa {
            let mut s = base_seq.clone();
            for c in 0..n_codons {
                if rng.next_f64() < 0.08 {
                    let b_old = [s[c * 3], s[c * 3 + 1], s[c * 3 + 2]];
                    for _attempt in 0..10 {
                        let cand = [
                            if rng.next_f64() < 0.4 { bases[(rng.next_u64() as usize) % 4] } else { b_old[0] },
                            if rng.next_f64() < 0.4 { bases[(rng.next_u64() as usize) % 4] } else { b_old[1] },
                            bases[(rng.next_u64() as usize) % 4],
                        ];
                        if crate::codon_selection::codon_bytes_to_64idx(&cand)
                            .map(|idx| crate::codon_selection::translate_codon_64(idx, 0) != '*')
                            .unwrap_or(false)
                        {
                            s[c * 3] = cand[0];
                            s[c * 3 + 1] = cand[1];
                            s[c * 3 + 2] = cand[2];
                            break;
                        }
                    }
                }
            }
            seqs.push((
                taxon_names[t].clone(),
                String::from_utf8(s)
                    .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()),
            ));
        }
        let space = CodonModelSpace::from_alignment(&seqs, 0);
        let pats = CodonAlignmentPatterns::from_alignment(&seqs, &space);

        let omegas: Vec<f64> = (0..10)
            .map(|i| 0.05 + (i as f64) * 0.1)
            .chain(std::iter::once(1.0))
            .chain((0..10).map(|i| 1.5 + (i as f64)))
            .collect();
        let eigs: Vec<GoldmanYangEigenSystem> = omegas
            .iter()
            .map(|&w| GoldmanYangEigenSystem::build(&space, 2.4, w, None))
            .collect();
        let class_refs: Vec<(&GoldmanYangEigenSystem, Option<&GoldmanYangEigenSystem>)> =
            eigs.iter().map(|e| (e, None)).collect();

        let t_cpu_c = Instant::now();
        let cpu_classes: Vec<Vec<f64>> = class_refs
            .iter()
            .map(|&(e, fg)| {
                evaluate_pattern_likelihoods_single_class_cpu(&tree, &pats, &space, e, fg, 1.0)
            })
            .collect();
        let cpu_c_ms = t_cpu_c.elapsed().as_secs_f64() * 1000.0;

        // Warm once for shader/buffer steady state and check cold vs hot
        let t_gpu_c_cold = Instant::now();
        let gpu_classes = try_eval_codon_classes_gpu(&tree, &pats, &space, &class_refs, 1.0)
            .expect("GPU 61-state codon pruning succeeded");
        let gpu_c_cold_ms = t_gpu_c_cold.elapsed().as_secs_f64() * 1000.0;

        let t_gpu_c_hot = Instant::now();
        let _ = try_eval_codon_classes_gpu(&tree, &pats, &space, &class_refs, 1.0)
            .expect("GPU 61-state codon hot succeeded");
        let gpu_c_hot_ms = t_gpu_c_hot.elapsed().as_secs_f64() * 1000.0;

        let mut max_dl = 0.0f64;
        for ci in 0..class_refs.len() {
            let l_cpu: f64 = cpu_classes[ci]
                .iter()
                .zip(&pats.weights)
                .map(|(l, w)| w * l.ln())
                .sum();
            let l_gpu: f64 = gpu_classes[ci]
                .iter()
                .zip(&pats.weights)
                .map(|(l, w)| w * l.ln())
                .sum();
            max_dl = max_dl.max((l_cpu - l_gpu).abs());
        }
        assert!(
            max_dl < 5e-2,
            "61-state GPU codon max |ΔlnL|={} exceeded 5e-2",
            max_dl
        );
        eprintln!(
            "[gpu_codon_msc test] 61-state 21-class BEB ({} taxa x {} pats): CPU={:.2} ms, GPU(cold)={:.2} ms, GPU(hot)={:.2} ms ({:.1}x vs 1T-CPU), max |ΔlnL|={:.4e}",
            n_taxa,
            pats.patterns.len(),
            cpu_c_ms,
            gpu_c_cold_ms,
            gpu_c_hot_ms,
            cpu_c_ms / gpu_c_hot_ms.max(0.01),
            max_dl
        );

        // 2. 64-Taxon Bitwise Quartet MSC Scoring exact u64 parity (2,000 queries x 1,200 tripartitions)
        let mut binary_parts: Vec<([u64; 3], u64)> = Vec::with_capacity(1200);
        for k in 0..1200 {
            let mut g0 = 0u64;
            let mut g1 = 0u64;
            let mut g2 = 0u64;
            for bit in 0..64 {
                match (rng.next_u64() as usize) % 3 {
                    0 => g0 |= 1u64 << bit,
                    1 => g1 |= 1u64 << bit,
                    _ => g2 |= 1u64 << bit,
                }
            }
            let mult = 1 + (k as u64 % 5);
            binary_parts.push(([g0, g1, g2], mult));
        }

        let mut queries: Vec<(u64, u64, u64)> = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let mut y = 0u64;
            let mut z = 0u64;
            let mut o = 0u64;
            for bit in 0..64 {
                match (rng.next_u64() as usize) % 3 {
                    0 => y |= 1u64 << bit,
                    1 => z |= 1u64 << bit,
                    _ => o |= 1u64 << bit,
                }
            }
            queries.push((y, z, o));
        }

        let t_cpu_q = Instant::now();
        let cpu_q: Vec<u64> = queries
            .iter()
            .map(|&(y, z, out)| crate::coalescent::eval_binary_tripartitions_cpu(&binary_parts, y, z, out))
            .collect();
        let cpu_q_ms = t_cpu_q.elapsed().as_secs_f64() * 1000.0;

        let session = GpuQuartetSession::new(&binary_parts).expect("GPU Quartet session");
        let t_gpu_q_cold = Instant::now();
        let gpu_q = session
            .eval_tripartitions_batch(&queries)
            .expect("GPU Quartet batch");
        let gpu_q_cold_ms = t_gpu_q_cold.elapsed().as_secs_f64() * 1000.0;

        let t_gpu_q_hot = Instant::now();
        let _ = session
            .eval_tripartitions_batch(&queries)
            .expect("GPU Quartet hot batch");
        let gpu_q_hot_ms = t_gpu_q_hot.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(gpu_q, cpu_q, "Quartet MSC GPU weights diverged from CPU u64 exact!");
        eprintln!(
            "[gpu_codon_msc test] 64-taxon Quartet MSC (2,000 queries x 1,200 parts): CPU={:.2} ms, GPU(cold)={:.2} ms, GPU(hot)={:.2} ms ({:.1}x vs 1T-CPU), exact u64 match",
            cpu_q_ms,
            gpu_q_cold_ms,
            gpu_q_hot_ms,
            cpu_q_ms / gpu_q_hot_ms.max(0.01)
        );
    }
}
