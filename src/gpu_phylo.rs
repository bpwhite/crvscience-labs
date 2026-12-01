//! Cross-Platform GPU Compute Backend (`wgpu` / WGSL) for Felsenstein Phylogenetic Pruning
//!
//! Activated when compiled with `--features gpu` and disabled at runtime via `CRV_DISABLE_GPU=1`.
//! Falls back transparently and deterministically to the CPU engines in `tree_builder.rs`,
//! `partitioned_modeltest.rs`, and `mcmc_skyline.rs` whenever the `gpu` feature is off, no GPU
//! adapter is available, or pattern count is below the dispatch threshold.
//!
//! Precision Architecture (Mixed `f32` + Per-Site Log Scaling + `f64` Reduction):
//! - Stores site patterns once in resident VRAM keyed by content fingerprint (`splitmix64`).
//! - Evaluates conditional likelihoods in `f32` (`vec4<f32>` dot products) with Felsenstein
//!   per-node underflow log-scaling (`max_v < 1e-10`), preserving full 24-bit mantissa precision.
//! - Sums weighted per-pattern log-likelihoods in `f64` on host CPU to avoid `f32` accumulation drift.

use crate::mcmc_skyline::{CompressedPattern, FlatTreeNode};
use crate::tree_builder::{CompressedAlignment, MlTreeNode};

/// Partition descriptor slice passed into batched multi-partition GPU likelihood evaluation.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct GpuPartitionSlice<'a> {
    pub(crate) aln: &'a CompressedAlignment,
    pub(crate) p_mats: &'a [Vec<[[f64; 4]; 4]>],
    pub(crate) pi: &'a [f64; 4],
    pub(crate) pinv: f64,
    pub(crate) rate_cats: &'a [(f64, f64)],
}

/// Minimum compressed site patterns required to amortize GPU dispatch overhead.
#[cfg(feature = "gpu")]
const MIN_GPU_PATTERNS: usize = 256;

/// Maximum internal binary tree nodes per thread (fits 2 KB WGSL private registers -> supports up to 129 taxa).
#[cfg(feature = "gpu")]
const MAX_GPU_INTERNAL_NODES: usize = 128;

/// Maximum rate categories supported per partition in the WGSL kernel.
#[cfg(feature = "gpu")]
const MAX_GPU_RATE_CATS: usize = 16;

/// Maximum cached alignment buffers kept resident in VRAM.
#[cfg(feature = "gpu")]
const MAX_RESIDENT_PATTERN_CACHES: usize = 16;

#[cfg(not(feature = "gpu"))]
pub fn gpu_backend_info() -> Option<String> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_site_pattern_lnls_gpu(
    _nodes: &[MlTreeNode],
    _aln: &CompressedAlignment,
    _p_mats: &[Vec<[[f64; 4]; 4]>],
    _pi: &[f64; 4],
    _pinv: f64,
    _rate_cats: &[(f64, f64)],
) -> Option<Vec<f64>> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_weighted_tree_lnl_gpu(
    _nodes: &[MlTreeNode],
    _aln: &CompressedAlignment,
    _p_mats: &[Vec<[[f64; 4]; 4]>],
    _pi: &[f64; 4],
    _pinv: f64,
    _rate_cats: &[(f64, f64)],
) -> Option<f64> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_partitioned_lnl_gpu(
    _nodes: &[MlTreeNode],
    _parts: &[GpuPartitionSlice<'_>],
) -> Option<f64> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_partitioned_site_lnls_gpu(
    _nodes: &[MlTreeNode],
    _parts: &[GpuPartitionSlice<'_>],
) -> Option<Vec<Vec<f64>>> {
    None
}

#[cfg(not(feature = "gpu"))]
pub(crate) fn try_eval_flat_felsenstein_lnl_gpu(
    _flat_tree: &[FlatTreeNode],
    _patterns: &[CompressedPattern],
    _trans: &[Vec<[[f64; 4]; 4]>],
    _pi: &[f64; 4],
    _effective_cat_weights: &[f64],
    _p_inv: f64,
) -> Option<f64> {
    None
}

#[cfg(feature = "gpu")]
mod imp {
    use super::{
        CompressedAlignment, CompressedPattern, FlatTreeNode, GpuPartitionSlice, MlTreeNode,
        MAX_GPU_INTERNAL_NODES, MAX_GPU_RATE_CATS, MAX_RESIDENT_PATTERN_CACHES, MIN_GPU_PATTERNS,
    };
    use crate::prng_util::splitmix64;
    use bytemuck::{Pod, Zeroable};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuParams {
        total_pats: u32,
        n_parts: u32,
        _pad0: u32,
        _pad1: u32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuPartMeta {
        pi: [f32; 4],
        pat_offset: u32,
        pat_count: u32,
        words_per_pat: u32,
        n_nodes: u32,
        topo_offset: u32,
        n_internal: u32,
        n_cats: u32,
        weight_offset: u32,
        mat_offset: u32,
        _pad0: u32,
        _pad1: u32,
        pinv: f32,
    }

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct GpuNodeOp {
        left_ref: i32,
        right_ref: i32,
        left_orig: u32,
        right_orig: u32,
    }

    struct CachedGpuPatterns {
        key: u64,
        patterns_buf: wgpu::Buffer,
        pat_inv_buf: wgpu::Buffer,
        #[allow(dead_code)]
        total_pats: usize,
        use_order: u64,
    }

    struct DynamicBuffer {
        buf: wgpu::Buffer,
        byte_cap: usize,
        usage: wgpu::BufferUsages,
        label: &'static str,
        gen_id: u64,
    }

    impl DynamicBuffer {
        fn new(
            device: &wgpu::Device,
            min_bytes: usize,
            usage: wgpu::BufferUsages,
            label: &'static str,
        ) -> Self {
            let cap = align_up(min_bytes.max(64), 256);
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: cap as u64,
                usage,
                mapped_at_creation: false,
            });
            Self {
                buf,
                byte_cap: cap,
                usage,
                label,
                gen_id: 1,
            }
        }

        /// Resize if needed (`true` if buffer was recreated) and upload byte slice via `queue.write_buffer`.
        fn write_bytes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bytes: &[u8]) -> bool {
            let needed = align_up(bytes.len().max(16), 16);
            let mut recreated = false;
            if needed > self.byte_cap {
                let new_cap = align_up((needed * 3) / 2, 256);
                self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(self.label),
                    size: new_cap as u64,
                    usage: self.usage,
                    mapped_at_creation: false,
                });
                self.byte_cap = new_cap;
                self.gen_id += 1;
                recreated = true;
            }
            if !bytes.is_empty() {
                if bytes.len() % 4 == 0 {
                    queue.write_buffer(&self.buf, 0, bytes);
                } else {
                    let mut padded = vec![0u8; align_up(bytes.len(), 4)];
                    padded[..bytes.len()].copy_from_slice(bytes);
                    queue.write_buffer(&self.buf, 0, &padded);
                }
            }
            recreated
        }

        fn ensure_size(&mut self, device: &wgpu::Device, min_bytes: usize) -> bool {
            let needed = align_up(min_bytes.max(16), 16);
            if needed <= self.byte_cap {
                return false;
            }
            let new_cap = align_up((needed * 3) / 2, 256);
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap as u64,
                usage: self.usage,
                mapped_at_creation: false,
            });
            self.byte_cap = new_cap;
            self.gen_id += 1;
            true
        }
    }

    struct CachedBindGroup {
        pat_key: u64,
        dyn_gens: [u64; 5],
        bind_group: wgpu::BindGroup,
    }

    struct GpuState {
        params_buf: DynamicBuffer,
        meta_buf: DynamicBuffer,
        topo_buf: DynamicBuffer,
        pmats_buf: DynamicBuffer,
        catw_buf: DynamicBuffer,
        out_buf: DynamicBuffer,
        staging_buf: DynamicBuffer,
        pattern_cache: HashMap<u64, Arc<CachedGpuPatterns>>,
        use_clock: u64,
        last_bg: Option<CachedBindGroup>,
    }

    pub(super) struct GpuPhyloEngine {
        adapter_desc: String,
        device: wgpu::Device,
        queue: wgpu::Queue,
        bgl: wgpu::BindGroupLayout,
        pipeline: wgpu::ComputePipeline,
        state: Mutex<GpuState>,
    }

    const FELSENSTEIN_WGSL: &str = r#"
struct Params {
    total_pats: u32,
    n_parts: u32,
    _pad0: u32,
    _pad1: u32,
};

struct PartMeta {
    pi: vec4<f32>,
    pat_offset: u32,
    pat_count: u32,
    words_per_pat: u32,
    n_nodes: u32,
    topo_offset: u32,
    n_internal: u32,
    n_cats: u32,
    weight_offset: u32,
    mat_offset: u32,
    _pad0: u32,
    _pad1: u32,
    pinv: f32,
};

struct NodeOp {
    left_ref: i32,
    right_ref: i32,
    left_orig: u32,
    right_orig: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> part_meta: array<PartMeta>;
@group(0) @binding(2) var<storage, read> patterns_u32: array<u32>;
@group(0) @binding(3) var<storage, read> pat_inv: array<u32>;
@group(0) @binding(4) var<storage, read> ops: array<NodeOp>;
@group(0) @binding(5) var<storage, read> p_mats: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> cat_weights: array<f32>;
@group(0) @binding(7) var<storage, read_write> out_lnl: array<f32>;

fn find_part(pat_idx: u32) -> u32 {
    if (params.n_parts <= 1u) {
        return 0u;
    }
    var lo: u32 = 0u;
    var hi: u32 = params.n_parts - 1u;
    while (lo < hi) {
        let mid = (lo + hi + 1u) >> 1u;
        if (part_meta[mid].pat_offset <= pat_idx) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo;
}

fn leaf_vec(pat_word_base: u32, tip: u32) -> vec4<f32> {
    let w = patterns_u32[pat_word_base + (tip >> 2u)];
    let m = (w >> ((tip & 3u) * 8u)) & 0xFFu;
    return vec4<f32>(
        select(0.0, 1.0, (m & 1u) != 0u),
        select(0.0, 1.0, (m & 2u) != 0u),
        select(0.0, 1.0, (m & 4u) != 0u),
        select(0.0, 1.0, (m & 8u) != 0u),
    );
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pat_idx = gid.x;
    if (pat_idx >= params.total_pats) {
        return;
    }

    let p = find_part(pat_idx);
    let pm = part_meta[p];
    let pat_word_base = pat_idx * pm.words_per_pat;

    var cl: array<vec4<f32>, 128>;
    var terms: array<f32, 17>;
    var n_terms: u32 = 0u;

    let inv_b = pat_inv[pat_idx];
    if (pm.pinv > 0.0 && inv_b < 4u) {
        let inv_term = pm.pinv * pm.pi[inv_b];
        if (inv_term > 0.0) {
            terms[n_terms] = log(inv_term);
            n_terms += 1u;
        }
    }

    let root_slot = pm.n_internal - 1u;
    for (var c: u32 = 0u; c < pm.n_cats; c += 1u) {
        let cat_w = cat_weights[pm.weight_offset + c];
        let cat_mat_base = (pm.mat_offset + c * pm.n_nodes) * 4u;
        var log_scale: f32 = 0.0;

        for (var k: u32 = 0u; k < pm.n_internal; k += 1u) {
            let op = ops[pm.topo_offset + k];
            var cl_l: vec4<f32>;
            if (op.left_ref >= 0) {
                cl_l = cl[u32(op.left_ref)];
            } else {
                cl_l = leaf_vec(pat_word_base, u32(-(op.left_ref + 1)));
            }
            var cl_r: vec4<f32>;
            if (op.right_ref >= 0) {
                cl_r = cl[u32(op.right_ref)];
            } else {
                cl_r = leaf_vec(pat_word_base, u32(-(op.right_ref + 1)));
            }

            let ml = cat_mat_base + op.left_orig * 4u;
            let mr = cat_mat_base + op.right_orig * 4u;
            let sum_l = vec4<f32>(
                dot(p_mats[ml + 0u], cl_l),
                dot(p_mats[ml + 1u], cl_l),
                dot(p_mats[ml + 2u], cl_l),
                dot(p_mats[ml + 3u], cl_l),
            );
            let sum_r = vec4<f32>(
                dot(p_mats[mr + 0u], cl_r),
                dot(p_mats[mr + 1u], cl_r),
                dot(p_mats[mr + 2u], cl_r),
                dot(p_mats[mr + 3u], cl_r),
            );
            var u_vec = sum_l * sum_r;
            let max_v = max(max(u_vec.x, u_vec.y), max(u_vec.z, u_vec.w));
            if (max_v > 0.0 && max_v < 1e-10) {
                u_vec *= (1.0 / max_v);
                log_scale += log(max_v);
            }
            cl[k] = u_vec;
        }

        let cat_l = dot(pm.pi, cl[root_slot]);
        if (cat_l > 0.0 && cat_w > 0.0) {
            terms[n_terms] = log(cat_w) + log(cat_l) + log_scale;
            n_terms += 1u;
        }
    }

    if (n_terms == 0u) {
        out_lnl[pat_idx] = -690.7755;
    } else {
        var max_log = terms[0];
        for (var ti: u32 = 1u; ti < n_terms; ti += 1u) {
            max_log = max(max_log, terms[ti]);
        }
        var sum_exp: f32 = 0.0;
        for (var ti: u32 = 0u; ti < n_terms; ti += 1u) {
            sum_exp += exp(terms[ti] - max_log);
        }
        out_lnl[pat_idx] = max_log + log(sum_exp);
    }
}
"#;

    #[inline]
    fn align_up(n: usize, align: usize) -> usize {
        ((n + align - 1) / align) * align
    }

    #[inline]
    fn gpu_disabled_at_runtime() -> bool {
        std::env::var("CRV_DISABLE_GPU").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    }

    static GPU_ENGINE: OnceLock<Option<GpuPhyloEngine>> = OnceLock::new();

    fn get_engine() -> Option<&'static GpuPhyloEngine> {
        if gpu_disabled_at_runtime() {
            return None;
        }
        GPU_ENGINE
            .get_or_init(|| init_gpu_engine())
            .as_ref()
    }

    fn init_gpu_engine() -> Option<GpuPhyloEngine> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = futures_lite::future::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            },
        ))?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return None;
        }
        let adapter_desc = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = futures_lite::future::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("bio-suite-gpu-phylo"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .ok()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("felsenstein-pruning-wgsl"),
            source: wgpu::ShaderSource::Wgsl(FELSENSTEIN_WGSL.into()),
        });

        let ro_storage = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu-phylo-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(1),
                ro_storage(2),
                ro_storage(3),
                ro_storage(4),
                ro_storage(5),
                ro_storage(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu-phylo-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("felsenstein-pruning-pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let ro_u = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let state = GpuState {
            params_buf: DynamicBuffer::new(
                &device,
                256,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                "gpu-phylo-params",
            ),
            meta_buf: DynamicBuffer::new(&device, 4096, ro_u, "gpu-phylo-part-meta"),
            topo_buf: DynamicBuffer::new(&device, 8192, ro_u, "gpu-phylo-topo"),
            pmats_buf: DynamicBuffer::new(&device, 512 * 1024, ro_u, "gpu-phylo-pmats"),
            catw_buf: DynamicBuffer::new(&device, 1024, ro_u, "gpu-phylo-catw"),
            out_buf: DynamicBuffer::new(
                &device,
                256 * 1024,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                "gpu-phylo-out",
            ),
            staging_buf: DynamicBuffer::new(
                &device,
                256 * 1024,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                "gpu-phylo-staging",
            ),
            pattern_cache: HashMap::new(),
            use_clock: 0,
            last_bg: None,
        };

        Some(GpuPhyloEngine {
            adapter_desc,
            device,
            queue,
            bgl,
            pipeline,
            state: Mutex::new(state),
        })
    }

    pub(super) fn gpu_backend_info() -> Option<String> {
        get_engine().map(|e| e.adapter_desc.clone())
    }

    pub(super) fn shared_gpu_device_queue() -> Option<(&'static wgpu::Device, &'static wgpu::Queue)> {
        get_engine().map(|e| (&e.device, &e.queue))
    }

    /// Encode rooted binary `MlTreeNode`s in post-order DFS from `root_id = nodes.len() - 1`.
    fn compile_ml_tree_ops(nodes: &[MlTreeNode]) -> Option<Vec<GpuNodeOp>> {
        let n_nodes = nodes.len();
        if n_nodes < 3 {
            return None;
        }
        let root_id = n_nodes - 1;
        let mut ops = Vec::with_capacity(n_nodes / 2 + 1);
        let mut visited = vec![false; n_nodes];

        fn dfs(
            u: usize,
            nodes: &[MlTreeNode],
            visited: &mut [bool],
            ops: &mut Vec<GpuNodeOp>,
        ) -> Option<i32> {
            if u >= nodes.len() || visited[u] {
                return None;
            }
            visited[u] = true;
            match (nodes[u].left, nodes[u].right) {
                (Some(l), Some(r)) => {
                    let lr = dfs(l, nodes, visited, ops)?;
                    let rr = dfs(r, nodes, visited, ops)?;
                    if ops.len() >= MAX_GPU_INTERNAL_NODES {
                        return None;
                    }
                    let slot = ops.len() as i32;
                    ops.push(GpuNodeOp {
                        left_ref: lr,
                        right_ref: rr,
                        left_orig: l as u32,
                        right_orig: r as u32,
                    });
                    Some(slot)
                }
                (None, None) => Some(-1 - (u as i32)),
                _ => None,
            }
        }

        let root_ref = dfs(root_id, nodes, &mut visited, &mut ops)?;
        if root_ref < 0 || ops.is_empty() || ops.len() > MAX_GPU_INTERNAL_NODES {
            return None;
        }
        Some(ops)
    }

    /// Binarize `FlatTreeNode` (handling multifurcating roots via virtual identity-edge nodes)
    /// and append identity transition matrices for virtual internal edges.
    fn compile_flat_tree_and_mats(
        flat_tree: &[FlatTreeNode],
        trans: &[Vec<[[f64; 4]; 4]>],
    ) -> Option<(Vec<GpuNodeOp>, usize, Vec<[f32; 4]>)> {
        let n_flat = flat_tree.len();
        let n_cats = trans.len();
        if n_flat < 3 || n_cats == 0 || n_cats > MAX_GPU_RATE_CATS {
            return None;
        }
        let root_id = n_flat - 1;
        let mut ops = Vec::with_capacity(n_flat);
        let mut n_virtual = 0usize;

        fn dfs_flat(
            u: usize,
            flat_tree: &[FlatTreeNode],
            n_flat: usize,
            n_virtual: &mut usize,
            ops: &mut Vec<GpuNodeOp>,
        ) -> Option<(i32, u32)> {
            let nd = flat_tree.get(u)?;
            if nd.children.is_empty() {
                let tip = nd.tip_index?;
                return Some((-1 - (tip as i32), u as u32));
            }
            if nd.children.len() == 1 {
                return None;
            }
            let (mut acc_ref, mut acc_orig) =
                dfs_flat(nd.children[0], flat_tree, n_flat, n_virtual, ops)?;
            for (ci, &ch) in nd.children.iter().enumerate().skip(1) {
                let (r_ref, r_orig) = dfs_flat(ch, flat_tree, n_flat, n_virtual, ops)?;
                if ops.len() >= MAX_GPU_INTERNAL_NODES {
                    return None;
                }
                let slot = ops.len() as i32;
                let is_last = ci + 1 == nd.children.len();
                let cur_orig = if is_last {
                    u as u32
                } else {
                    let v_id = (n_flat + *n_virtual) as u32;
                    *n_virtual += 1;
                    v_id
                };
                ops.push(GpuNodeOp {
                    left_ref: acc_ref,
                    right_ref: r_ref,
                    left_orig: acc_orig,
                    right_orig: r_orig,
                });
                acc_ref = slot;
                acc_orig = cur_orig;
            }
            Some((acc_ref, u as u32))
        }

        let (root_ref, _) = dfs_flat(root_id, flat_tree, n_flat, &mut n_virtual, &mut ops)?;
        if root_ref < 0 || ops.is_empty() || ops.len() > MAX_GPU_INTERNAL_NODES {
            return None;
        }

        let n_nodes_padded = n_flat + n_virtual;
        let mut p_mats_f32 = Vec::with_capacity(n_cats * n_nodes_padded * 4);
        for cat in trans {
            for m in cat {
                for row in 0..4 {
                    p_mats_f32.push([
                        m[row][0] as f32,
                        m[row][1] as f32,
                        m[row][2] as f32,
                        m[row][3] as f32,
                    ]);
                }
            }
            for _ in 0..n_virtual {
                p_mats_f32.push([1.0, 0.0, 0.0, 0.0]);
                p_mats_f32.push([0.0, 1.0, 0.0, 0.0]);
                p_mats_f32.push([0.0, 0.0, 1.0, 0.0]);
                p_mats_f32.push([0.0, 0.0, 0.0, 1.0]);
            }
        }
        Some((ops, n_nodes_padded, p_mats_f32))
    }

    fn hash_compressed_slices(slices: &[&CompressedAlignment], words_per_pat: usize) -> u64 {
        let mut h = 0x517C_C1B7_2722_0A95_u64 ^ ((slices.len() as u64) << 16) ^ (words_per_pat as u64);
        for aln in slices {
            let n_pats = aln.patterns.len();
            h = splitmix64(h ^ (n_pats as u64) ^ ((aln.n_sites as u64) << 24));
            let ptr = aln.patterns.as_ptr() as usize as u64;
            h = splitmix64(h ^ ptr);
            let sample_indices = [0usize, n_pats / 3, (2 * n_pats) / 3, n_pats.saturating_sub(1)];
            for &pi in &sample_indices {
                if let Some(pat) = aln.patterns.get(pi) {
                    for (bi, &b) in pat.iter().enumerate() {
                        h = splitmix64(h ^ ((b as u64) << ((bi & 7) * 8)));
                    }
                    let inv = aln.is_invariant_base.get(pi).copied().flatten().unwrap_or(99) as u64;
                    h = splitmix64(h ^ (inv << 12) ^ aln.weights[pi].to_bits());
                }
            }
        }
        h
    }

    fn hash_flat_patterns(patterns: &[CompressedPattern], words_per_pat: usize) -> u64 {
        let n_pats = patterns.len();
        let mut h = 0x9E37_79B9_7F4A_7C15_u64
            ^ (n_pats as u64)
            ^ ((words_per_pat as u64) << 24)
            ^ (patterns.as_ptr() as usize as u64);
        let sample_indices = [0usize, n_pats / 4, n_pats / 2, n_pats.saturating_sub(1)];
        for &pi in &sample_indices {
            if let Some(pat) = patterns.get(pi) {
                for (bi, &s) in pat.states.iter().enumerate() {
                    h = splitmix64(h ^ ((s as u64) << ((bi & 7) * 8)));
                }
                h = splitmix64(h ^ ((pat.weight as u64) << 16) ^ ((pat.inv_base as u64) << 3));
            }
        }
        h
    }

    fn pack_compressed_slices(
        slices: &[&CompressedAlignment],
        n_taxa: usize,
    ) -> (Vec<u32>, Vec<u32>, usize, usize) {
        let words_per_pat = n_taxa.div_ceil(4).max(1);
        let total_pats: usize = slices.iter().map(|s| s.patterns.len()).sum();
        let mut words = vec![0u32; (total_pats * words_per_pat).max(4)];
        let mut pat_inv = vec![u32::MAX; total_pats.max(4)];

        let mut g_idx = 0usize;
        for aln in slices {
            for (p_idx, pat) in aln.patterns.iter().enumerate() {
                let row_base = g_idx * words_per_pat;
                for (t_idx, &m) in pat.iter().enumerate().take(n_taxa) {
                    words[row_base + (t_idx >> 2)] |= ((m as u32) & 0xFF) << ((t_idx & 3) * 8);
                }
                pat_inv[g_idx] = match aln.is_invariant_base[p_idx] {
                    Some(b) if b < 4 => b as u32,
                    _ => u32::MAX,
                };
                g_idx += 1;
            }
        }
        (words, pat_inv, words_per_pat, total_pats)
    }

    fn pack_flat_patterns(
        patterns: &[CompressedPattern],
        n_tips: usize,
    ) -> (Vec<u32>, Vec<u32>, usize) {
        let words_per_pat = n_tips.div_ceil(4).max(1);
        let total_pats = patterns.len();
        let mut words = vec![0u32; (total_pats * words_per_pat).max(4)];
        let mut pat_inv = vec![u32::MAX; total_pats.max(4)];

        for (p_idx, pat) in patterns.iter().enumerate() {
            let row_base = p_idx * words_per_pat;
            for (t_idx, &st) in pat.states.iter().enumerate().take(n_tips) {
                let mask: u32 = if st < 4 { 1u32 << st } else { 0b1111 };
                words[row_base + (t_idx >> 2)] |= mask << ((t_idx & 3) * 8);
            }
            pat_inv[p_idx] = if pat.is_invariant && pat.inv_base < 4 {
                pat.inv_base as u32
            } else {
                u32::MAX
            };
        }
        (words, pat_inv, words_per_pat)
    }

    fn get_or_upload_patterns<F>(
        engine: &GpuPhyloEngine,
        st: &mut GpuState,
        pat_key: u64,
        total_pats: usize,
        pack_fn: F,
    ) -> Arc<CachedGpuPatterns>
    where
        F: FnOnce() -> (Vec<u32>, Vec<u32>),
    {
        st.use_clock = st.use_clock.wrapping_add(1);
        let clock_now = st.use_clock;
        if let Some(entry) = st.pattern_cache.get_mut(&pat_key) {
            if let Some(m) = Arc::get_mut(entry) {
                m.use_order = clock_now;
            }
            return Arc::clone(entry);
        }

        if st.pattern_cache.len() >= MAX_RESIDENT_PATTERN_CACHES {
            if let Some((&evict_key, _)) = st
                .pattern_cache
                .iter()
                .min_by_key(|(_, v)| v.use_order)
            {
                st.pattern_cache.remove(&evict_key);
                if st.last_bg.as_ref().is_some_and(|bg| bg.pat_key == evict_key) {
                    st.last_bg = None;
                }
            }
        }

        let (words, pat_inv) = pack_fn();
        let patterns_buf = engine
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gpu-phylo-cached-patterns"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let pat_inv_buf = engine
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("gpu-phylo-cached-pat-inv"),
                contents: bytemuck::cast_slice(&pat_inv),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let arc = Arc::new(CachedGpuPatterns {
            key: pat_key,
            patterns_buf,
            pat_inv_buf,
            total_pats,
            use_order: clock_now,
        });
        st.pattern_cache.insert(pat_key, Arc::clone(&arc));
        arc
    }

    fn dispatch_and_readback(
        engine: &GpuPhyloEngine,
        st: &mut GpuState,
        cached_pats: &Arc<CachedGpuPatterns>,
        params: GpuParams,
        metas: &[GpuPartMeta],
        ops: &[GpuNodeOp],
        pmats_f32: &[[f32; 4]],
        cat_weights_f32: &[f32],
        total_pats: usize,
    ) -> Option<Vec<f32>> {
        if total_pats == 0 {
            return Some(Vec::new());
        }
        let workgroups = (total_pats as u32).div_ceil(64);
        if workgroups > 65_535 {
            return None;
        }

        let r0 = st.params_buf.write_bytes(&engine.device, &engine.queue, bytemuck::bytes_of(&params));
        let r1 = st.meta_buf.write_bytes(&engine.device, &engine.queue, bytemuck::cast_slice(metas));
        let r2 = st.topo_buf.write_bytes(&engine.device, &engine.queue, bytemuck::cast_slice(ops));
        let r3 = st.pmats_buf.write_bytes(&engine.device, &engine.queue, bytemuck::cast_slice(pmats_f32));
        let r4 = st.catw_buf.write_bytes(&engine.device, &engine.queue, bytemuck::cast_slice(cat_weights_f32));
        let out_bytes = align_up(total_pats * std::mem::size_of::<f32>(), 4);
        let r5 = st.out_buf.ensure_size(&engine.device, out_bytes);
        let _ = st.staging_buf.ensure_size(&engine.device, out_bytes);

        let cur_gens = [
            st.params_buf.gen_id,
            st.meta_buf.gen_id,
            st.topo_buf.gen_id,
            st.pmats_buf.gen_id,
            st.out_buf.gen_id ^ (st.catw_buf.gen_id << 20),
        ];

        let need_bg = r0
            || r1
            || r2
            || r3
            || r4
            || r5
            || st
                .last_bg
                .as_ref()
                .is_none_or(|bg| bg.pat_key != cached_pats.key || bg.dyn_gens != cur_gens);

        if need_bg {
            let bind_group = engine.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("gpu-phylo-bg"),
                layout: &engine.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: st.params_buf.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: st.meta_buf.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: cached_pats.patterns_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cached_pats.pat_inv_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: st.topo_buf.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: st.pmats_buf.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: st.catw_buf.buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: st.out_buf.buf.as_entire_binding(),
                    },
                ],
            });
            st.last_bg = Some(CachedBindGroup {
                pat_key: cached_pats.key,
                dyn_gens: cur_gens,
                bind_group,
            });
        }

        let bg = &st.last_bg.as_ref()?.bind_group;
        let mut encoder = engine
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-phylo-enc"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            cpass.set_pipeline(&engine.pipeline);
            cpass.set_bind_group(0, bg, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&st.out_buf.buf, 0, &st.staging_buf.buf, 0, out_bytes as u64);
        engine.queue.submit(Some(encoder.finish()));

        let slice = st.staging_buf.buf.slice(0..out_bytes as u64);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        engine.device.poll(wgpu::Maintain::Wait);
        rx.recv().ok()?.ok()?;

        let mapped = slice.get_mapped_range();
        let floats: &[f32] = bytemuck::cast_slice(&mapped);
        let result = floats[..total_pats].to_vec();
        drop(mapped);
        st.staging_buf.buf.unmap();
        Some(result)
    }

    pub(super) fn try_eval_partitioned_site_lnls_gpu(
        nodes: &[MlTreeNode],
        parts: &[GpuPartitionSlice<'_>],
    ) -> Option<Vec<Vec<f64>>> {
        let engine = get_engine()?;
        if parts.is_empty() || nodes.is_empty() {
            return None;
        }
        let total_pats: usize = parts.iter().map(|p| p.aln.patterns.len()).sum();
        if total_pats < MIN_GPU_PATTERNS {
            return None;
        }
        let ops = compile_ml_tree_ops(nodes)?;
        let n_nodes = nodes.len();
        let n_taxa = n_nodes.div_ceil(2);
        let first_pat_taxa = parts[0].aln.patterns.first().map(|p| p.len()).unwrap_or(0);
        if first_pat_taxa == 0 || first_pat_taxa > n_taxa + 1 {
            return None;
        }
        let pat_taxa = first_pat_taxa;
        for p in parts {
            if p.rate_cats.is_empty() || p.rate_cats.len() > MAX_GPU_RATE_CATS {
                return None;
            }
            if p.p_mats.len() != p.rate_cats.len() {
                return None;
            }
            if p.p_mats.iter().any(|cm| cm.len() != n_nodes) {
                return None;
            }
        }

        let words_per_pat = pat_taxa.div_ceil(4).max(1);
        let aln_refs: Vec<&CompressedAlignment> = parts.iter().map(|p| p.aln).collect();
        let pat_key = hash_compressed_slices(&aln_refs, words_per_pat);

        let mut metas = Vec::with_capacity(parts.len());
        let mut cat_weights_f32 = Vec::with_capacity(parts.len() * 4);
        let total_mats: usize = parts.iter().map(|p| p.rate_cats.len() * n_nodes).sum();
        let mut pmats_f32 = Vec::with_capacity(total_mats * 4);

        let mut pat_offset = 0u32;
        let mut weight_offset = 0u32;
        let mut mat_offset = 0u32;

        for p in parts {
            let pat_count = p.aln.patterns.len() as u32;
            let n_cats = p.rate_cats.len() as u32;
            metas.push(GpuPartMeta {
                pi: [p.pi[0] as f32, p.pi[1] as f32, p.pi[2] as f32, p.pi[3] as f32],
                pat_offset,
                pat_count,
                words_per_pat: words_per_pat as u32,
                n_nodes: n_nodes as u32,
                topo_offset: 0,
                n_internal: ops.len() as u32,
                n_cats,
                weight_offset,
                mat_offset,
                _pad0: 0,
                _pad1: 0,
                pinv: p.pinv as f32,
            });
            for &(_, w) in p.rate_cats {
                cat_weights_f32.push(w as f32);
            }
            for cat in p.p_mats {
                for m in cat {
                    for row in 0..4 {
                        pmats_f32.push([
                            m[row][0] as f32,
                            m[row][1] as f32,
                            m[row][2] as f32,
                            m[row][3] as f32,
                        ]);
                    }
                }
            }
            pat_offset += pat_count;
            weight_offset += n_cats;
            mat_offset += n_cats * (n_nodes as u32);
        }

        let mut st = engine.state.lock().ok()?;
        let cached_pats = get_or_upload_patterns(engine, &mut st, pat_key, total_pats, || {
            let (words, pinv, _, _) = pack_compressed_slices(&aln_refs, pat_taxa);
            (words, pinv)
        });
        let raw = dispatch_and_readback(
            engine,
            &mut st,
            &cached_pats,
            GpuParams {
                total_pats: total_pats as u32,
                n_parts: parts.len() as u32,
                _pad0: 0,
                _pad1: 0,
            },
            &metas,
            &ops,
            &pmats_f32,
            &cat_weights_f32,
            total_pats,
        )?;

        let mut per_part = Vec::with_capacity(parts.len());
        let mut pos = 0usize;
        for p in parts {
            let cnt = p.aln.patterns.len();
            per_part.push(raw[pos..pos + cnt].iter().map(|&v| v as f64).collect());
            pos += cnt;
        }
        Some(per_part)
    }

    pub(super) fn try_eval_partitioned_lnl_gpu(
        nodes: &[MlTreeNode],
        parts: &[GpuPartitionSlice<'_>],
    ) -> Option<f64> {
        let per_part = try_eval_partitioned_site_lnls_gpu(nodes, parts)?;
        let total_lnl: f64 = per_part
            .iter()
            .zip(parts.iter())
            .map(|(ell, p)| {
                ell.iter()
                    .zip(p.aln.weights.iter())
                    .map(|(&lp, &w)| if w > 0.0 { w * lp } else { 0.0 })
                    .sum::<f64>()
            })
            .sum();
        Some(total_lnl)
    }

    pub(super) fn try_eval_flat_felsenstein_lnl_gpu(
        flat_tree: &[FlatTreeNode],
        patterns: &[CompressedPattern],
        trans: &[Vec<[[f64; 4]; 4]>],
        pi: &[f64; 4],
        effective_cat_weights: &[f64],
        p_inv: f64,
    ) -> Option<f64> {
        let engine = get_engine()?;
        let total_pats = patterns.len();
        if total_pats < MIN_GPU_PATTERNS || trans.is_empty() || effective_cat_weights.len() != trans.len() {
            return None;
        }
        let n_tips = patterns.first().map(|p| p.states.len()).unwrap_or(0);
        if n_tips == 0 {
            return None;
        }
        let (ops, n_nodes_padded, pmats_f32) = compile_flat_tree_and_mats(flat_tree, trans)?;
        let words_per_pat = n_tips.div_ceil(4).max(1);
        let pat_key = hash_flat_patterns(patterns, words_per_pat);
        let meta = GpuPartMeta {
            pi: [pi[0] as f32, pi[1] as f32, pi[2] as f32, pi[3] as f32],
            pat_offset: 0,
            pat_count: total_pats as u32,
            words_per_pat: words_per_pat as u32,
            n_nodes: n_nodes_padded as u32,
            topo_offset: 0,
            n_internal: ops.len() as u32,
            n_cats: trans.len() as u32,
            weight_offset: 0,
            mat_offset: 0,
            _pad0: 0,
            _pad1: 0,
            pinv: p_inv as f32,
        };
        let cat_weights_f32: Vec<f32> = effective_cat_weights.iter().map(|&w| w as f32).collect();

        let mut st = engine.state.lock().ok()?;
        let cached_pats = get_or_upload_patterns(engine, &mut st, pat_key, total_pats, || {
            let (words, pinv, _) = pack_flat_patterns(patterns, n_tips);
            (words, pinv)
        });
        let raw = dispatch_and_readback(
            engine,
            &mut st,
            &cached_pats,
            GpuParams {
                total_pats: total_pats as u32,
                n_parts: 1,
                _pad0: 0,
                _pad1: 0,
            },
            &[meta],
            &ops,
            &pmats_f32,
            &cat_weights_f32,
            total_pats,
        )?;

        let total_lnl: f64 = raw
            .iter()
            .zip(patterns.iter())
            .map(|(&lp, pat)| (pat.weight as f64) * (lp as f64))
            .sum();
        Some(total_lnl)
    }
}

#[cfg(feature = "gpu")]
pub fn gpu_backend_info() -> Option<String> {
    imp::gpu_backend_info()
}

#[cfg(feature = "gpu")]
pub(crate) fn shared_gpu_device_queue() -> Option<(&'static wgpu::Device, &'static wgpu::Queue)> {
    imp::shared_gpu_device_queue()
}

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_site_pattern_lnls_gpu(
    nodes: &[MlTreeNode],
    aln: &CompressedAlignment,
    p_mats: &[Vec<[[f64; 4]; 4]>],
    pi: &[f64; 4],
    pinv: f64,
    rate_cats: &[(f64, f64)],
) -> Option<Vec<f64>> {
    let slice = GpuPartitionSlice {
        aln,
        p_mats,
        pi,
        pinv,
        rate_cats,
    };
    imp::try_eval_partitioned_site_lnls_gpu(nodes, &[slice]).and_then(|mut v| v.pop())
}

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_weighted_tree_lnl_gpu(
    nodes: &[MlTreeNode],
    aln: &CompressedAlignment,
    p_mats: &[Vec<[[f64; 4]; 4]>],
    pi: &[f64; 4],
    pinv: f64,
    rate_cats: &[(f64, f64)],
) -> Option<f64> {
    let slice = GpuPartitionSlice {
        aln,
        p_mats,
        pi,
        pinv,
        rate_cats,
    };
    imp::try_eval_partitioned_lnl_gpu(nodes, &[slice])
}

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_partitioned_lnl_gpu(
    nodes: &[MlTreeNode],
    parts: &[GpuPartitionSlice<'_>],
) -> Option<f64> {
    imp::try_eval_partitioned_lnl_gpu(nodes, parts)
}

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_partitioned_site_lnls_gpu(
    nodes: &[MlTreeNode],
    parts: &[GpuPartitionSlice<'_>],
) -> Option<Vec<Vec<f64>>> {
    imp::try_eval_partitioned_site_lnls_gpu(nodes, parts)
}

#[cfg(feature = "gpu")]
pub(crate) fn try_eval_flat_felsenstein_lnl_gpu(
    flat_tree: &[FlatTreeNode],
    patterns: &[CompressedPattern],
    trans: &[Vec<[[f64; 4]; 4]>],
    pi: &[f64; 4],
    effective_cat_weights: &[f64],
    p_inv: f64,
) -> Option<f64> {
    imp::try_eval_flat_felsenstein_lnl_gpu(
        flat_tree,
        patterns,
        trans,
        pi,
        effective_cat_weights,
        p_inv,
    )
}

#[cfg(all(test, feature = "gpu"))]
mod tests {
    use super::*;
    use crate::mcmc_skyline::{
        evaluate_felsenstein_ln_l, evaluate_felsenstein_ln_l_cpu, CompressedPattern, FlatTreeNode,
    };
    use crate::prng_util::DeterministicLcg64;
    use crate::tree_builder::{
        build_rate_cats_from_params, build_rate_matrix_q_for_run_model, build_transition_prob_mats,
        compress_alignment_and_estimate_rates, evaluate_pattern_range_weighted_lnl,
        evaluate_site_pattern_lnls_cpu, MlTreeNode, PhyloRunModel,
    };

    fn make_synthetic_binary_tree(n_taxa: usize, seed: u64) -> Vec<MlTreeNode> {
        let mut rng = DeterministicLcg64::new(seed);
        let mut nodes = Vec::with_capacity(2 * n_taxa - 1);
        let mut active = Vec::with_capacity(n_taxa);
        for i in 0..n_taxa {
            nodes.push(MlTreeNode {
                _id: i,
                label: Some(format!("T{:03}", i + 1)),
                left: None,
                right: None,
                branch_len: 0.015 + rng.next_f64() * 0.14,
                support_pct: 100.0,
            });
            active.push(i);
        }
        while active.len() >= 2 {
            let l = active.remove(0);
            let r = active.remove(0);
            let nid = nodes.len();
            nodes.push(MlTreeNode {
                _id: nid,
                label: None,
                left: Some(l),
                right: Some(r),
                branch_len: 0.01 + rng.next_f64() * 0.08,
                support_pct: 95.0,
            });
            active.push(nid);
        }
        if let Some(root) = nodes.last_mut() {
            root.branch_len = 0.0;
        }
        nodes
    }

    fn make_synthetic_seqs(n_taxa: usize, n_sites: usize, seed: u64) -> Vec<String> {
        let mut rng = DeterministicLcg64::new(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        let mut anc = Vec::with_capacity(n_sites);
        for _ in 0..n_sites {
            anc.push(bases[(rng.next_u64() % 4) as usize]);
        }
        (0..n_taxa)
            .map(|t| {
                let mut s = String::with_capacity(n_sites);
                for (c, &b) in anc.iter().enumerate() {
                    let ch = if (c % 5 != 0) && rng.next_f64() < 0.06 {
                        bases[(t + (rng.next_u64() as usize)) % 4]
                    } else if rng.next_f64() < 0.02 {
                        b'-'
                    } else {
                        b
                    };
                    s.push(ch as char);
                }
                s
            })
            .collect()
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn test_gpu_phylo_unpartitioned_partitioned_and_mcmc_parity() {
        let backend = gpu_backend_info().expect("Expected GPU adapter when running with --features gpu");
        eprintln!("[gpu_phylo test] Detected GPU backend: {}", backend);

        let n_taxa = 32usize;
        let nodes = make_synthetic_binary_tree(n_taxa, 0xA11CE_2026);
        let seqs_big = make_synthetic_seqs(n_taxa, 6_000, 0xBEEF_1001);
        let aln_big = compress_alignment_and_estimate_rates(&seqs_big);
        let (q, pi) = build_rate_matrix_q_for_run_model(PhyloRunModel::GtrInvGamma4Full, &aln_big);
        let (pinv_val, rate_cats) =
            build_rate_cats_from_params(PhyloRunModel::GtrInvGamma4Full, 0.72, 0.08, 0.5, 0.5);
        let p_mats = build_transition_prob_mats(&nodes, &q, &rate_cats, 1.0);

        // 1. Unpartitioned per-pattern parity (explicit CPU reference vs. GPU)
        let t_cpu0 = std::time::Instant::now();
        let cpu_ell = evaluate_site_pattern_lnls_cpu(
            &nodes, &aln_big, &q, &pi, pinv_val, &rate_cats, 1.0, false,
        );
        let cpu_ms = t_cpu0.elapsed().as_secs_f64() * 1000.0;

        let t_gpu0 = std::time::Instant::now();
        let gpu_ell =
            try_eval_site_pattern_lnls_gpu(&nodes, &aln_big, &p_mats, &pi, pinv_val, &rate_cats)
                .expect("GPU dispatch returned None");
        let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(cpu_ell.len(), gpu_ell.len());
        let mut max_pat_diff = 0.0_f64;
        let mut cpu_sum = 0.0_f64;
        let mut gpu_sum = 0.0_f64;
        for i in 0..cpu_ell.len() {
            let d = (cpu_ell[i] - gpu_ell[i]).abs();
            if d > max_pat_diff {
                max_pat_diff = d;
            }
            cpu_sum += aln_big.weights[i] * cpu_ell[i];
            gpu_sum += aln_big.weights[i] * gpu_ell[i];
        }
        eprintln!(
            "[gpu_phylo test] Single-locus {} pats x {} taxa: CPU={:.2} ms, GPU={:.2} ms, max_pat_diff={:.2e}, |ΔlnL|={:.4}",
            aln_big.patterns.len(), n_taxa, cpu_ms, gpu_ms, max_pat_diff, (cpu_sum - gpu_sum).abs()
        );
        assert!(max_pat_diff < 5e-4, "max_pat_diff={} exceeded 5e-4", max_pat_diff);
        assert!((cpu_sum - gpu_sum).abs() < 5e-2, "total |ΔlnL|={}", (cpu_sum - gpu_sum).abs());

        // 2. Multi-partition batched GPU dispatch (21 partitions @ ~9,000+ patterns total)
        let mut part_alns = Vec::new();
        let mut part_qs = Vec::new();
        let mut part_pis = Vec::new();
        let mut part_pinvs = Vec::new();
        let mut part_cats = Vec::new();
        let mut part_mats = Vec::new();
        for pi_idx in 0..21usize {
            let p_seqs = make_synthetic_seqs(n_taxa, 500, 0xCAFE_0000 + pi_idx as u64);
            let p_aln = compress_alignment_and_estimate_rates(&p_seqs);
            let (pq, ppi) =
                build_rate_matrix_q_for_run_model(PhyloRunModel::GtrInvGamma4Full, &p_aln);
            let (ppinv, pcats) = build_rate_cats_from_params(
                PhyloRunModel::GtrInvGamma4Full,
                0.8 + 0.05 * (pi_idx as f64),
                0.05,
                0.5,
                0.5,
            );
            let pmats =
                build_transition_prob_mats(&nodes, &pq, &pcats, 0.25 + 0.1 * (pi_idx as f64));
            part_alns.push(p_aln);
            part_qs.push(pq);
            part_pis.push(ppi);
            part_pinvs.push(ppinv);
            part_cats.push(pcats);
            part_mats.push(pmats);
        }
        let slices: Vec<GpuPartitionSlice<'_>> = (0..21)
            .map(|i| GpuPartitionSlice {
                aln: &part_alns[i],
                p_mats: &part_mats[i],
                pi: &part_pis[i],
                pinv: part_pinvs[i],
                rate_cats: &part_cats[i],
            })
            .collect();

        let t_pcpu = std::time::Instant::now();
        let cpu_part_lnl: f64 = (0..21)
            .map(|i| {
                evaluate_pattern_range_weighted_lnl(
                    &nodes,
                    &part_alns[i],
                    &part_mats[i],
                    &part_pis[i],
                    part_pinvs[i],
                    &part_cats[i],
                    0,
                    part_alns[i].patterns.len(),
                )
            })
            .sum();
        let pcpu_ms = t_pcpu.elapsed().as_secs_f64() * 1000.0;

        // Warm upload once, then time hot evaluation
        let _ = try_eval_partitioned_lnl_gpu(&nodes, &slices).expect("batched partition GPU");
        let t_pgpu = std::time::Instant::now();
        let gpu_part_lnl =
            try_eval_partitioned_lnl_gpu(&nodes, &slices).expect("batched partition GPU");
        let pgpu_ms = t_pgpu.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[gpu_phylo test] 21-partition batched ({} pats): CPU={:.2} ms, GPU(hot)={:.2} ms, |ΔlnL|={:.4}",
            part_alns.iter().map(|a| a.patterns.len()).sum::<usize>(),
            pcpu_ms,
            pgpu_ms,
            (cpu_part_lnl - gpu_part_lnl).abs()
        );
        assert!(
            (cpu_part_lnl - gpu_part_lnl).abs() < 5e-2,
            "21-part |ΔlnL|={}",
            (cpu_part_lnl - gpu_part_lnl).abs()
        );

        // 3. Stage 3C FlatTreeNode MCMC parity (including trifurcating root!)
        let mut flat: Vec<FlatTreeNode> = (0..n_taxa)
            .map(|i| FlatTreeNode {
                tip_index: Some(i),
                children: Vec::new(),
                branch_length: 0.04 + 0.01 * ((i % 5) as f64),
            })
            .collect();
        let mut cur_layer: Vec<usize> = (0..n_taxa).collect();
        while cur_layer.len() > 3 {
            let a = cur_layer.remove(0);
            let b = cur_layer.remove(0);
            let id = flat.len();
            flat.push(FlatTreeNode {
                tip_index: None,
                children: vec![a, b],
                branch_length: 0.025,
            });
            cur_layer.push(id);
        }
        // Intentionally multifurcating (trifurcating) root to exercise GPU binarizer
        flat.push(FlatTreeNode {
            tip_index: None,
            children: cur_layer,
            branch_length: 0.0,
        });

        let mut mcmc_rng = DeterministicLcg64::new(0x5555_1234);
        let flat_pats: Vec<CompressedPattern> = (0..9382)
            .map(|p_idx| {
                let is_inv = p_idx % 9 == 0;
                let inv_b = p_idx % 4;
                let states: Vec<u8> = (0..n_taxa)
                    .map(|_| if is_inv { inv_b as u8 } else { (mcmc_rng.next_u64() % 5) as u8 })
                    .collect();
                CompressedPattern {
                    states,
                    weight: 1 + (p_idx % 4),
                    is_invariant: is_inv,
                    inv_base: inv_b,
                }
            })
            .collect();
        let cat_rates = [0.12, 0.54, 1.12, 2.22];
        let cat_weights = [0.25, 0.25, 0.25, 0.25];
        let pi_mcmc = [0.27, 0.23, 0.22, 0.28];

        let t_mcpu = std::time::Instant::now();
        let mut mcmc_cpu = 0.0_f64;
        for step in 0..10 {
            mcmc_cpu = evaluate_felsenstein_ln_l_cpu(
                &flat, &flat_pats, &pi_mcmc, 2.4, 3.1, &cat_rates, &cat_weights, 0.12,
                0.95 + 0.01 * (step as f64),
            );
        }
        let mcpu_ms = t_mcpu.elapsed().as_secs_f64() * 1000.0;

        let _ = evaluate_felsenstein_ln_l(
            &flat, &flat_pats, &pi_mcmc, 2.4, 3.1, &cat_rates, &cat_weights, 0.12, 1.0,
        );
        let t_mgpu = std::time::Instant::now();
        let mut mcmc_gpu = 0.0_f64;
        for step in 0..10 {
            mcmc_gpu = evaluate_felsenstein_ln_l(
                &flat, &flat_pats, &pi_mcmc, 2.4, 3.1, &cat_rates, &cat_weights, 0.12,
                0.95 + 0.01 * (step as f64),
            );
        }
        let mgpu_ms = t_mgpu.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[gpu_phylo test] FlatTree MCMC (10 steps x 9382 pats x {} taxa): CPU={:.2} ms, GPU(hot)={:.2} ms ({:.1}x), |ΔlnL|={:.4}",
            n_taxa, mcpu_ms, mgpu_ms, mcpu_ms / mgpu_ms.max(0.001), (mcmc_cpu - mcmc_gpu).abs()
        );
        assert!(
            (mcmc_cpu - mcmc_gpu).abs() < 5e-2,
            "MCMC |ΔlnL|={} exceeded 5e-2",
            (mcmc_cpu - mcmc_gpu).abs()
        );
    }
}
