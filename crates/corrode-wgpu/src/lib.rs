//! GPU matrix multiplication for [`corrode_nn`] tensors, on [`wgpu`].
//!
//! This is a stand-alone kernel, not a backend for the autograd engine:
//! WebGPU's shading language has no `f64`, which the core library uses
//! throughout. Matrices are converted to `f32` on upload, so results carry
//! about 7 significant digits. See `docs/design.md` §9.
//!
//! ```
//! use corrode_nn::tensor::Tensor;
//! use corrode_wgpu::Gpu;
//!
//! // Machines without a usable GPU get an error, not a panic.
//! if let Ok(gpu) = Gpu::new() {
//!     let a = gpu.upload(&Tensor::new(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]));
//!     let b = gpu.upload(&Tensor::new(vec![5.0, 6.0, 7.0, 8.0], &[2, 2]));
//!     let c = gpu.matmul(&a, &b);
//!     assert_eq!(gpu.download(&c).data(), &[19.0, 22.0, 43.0, 50.0]);
//! }
//! ```

use std::error::Error;
use std::fmt;

use corrode_nn::tensor::Tensor;
use wgpu::{BufferDescriptor, BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor};

/// Tile edge: matrices are padded to multiples of this in both directions.
const TILE: usize = 4;
/// Tiles per workgroup along each axis; must match `matmul.wgsl`.
const WORKGROUP: usize = 8;

/// Why no GPU could be opened.
#[derive(Debug)]
pub enum GpuError {
    /// No suitable adapter on this machine.
    Adapter(wgpu::RequestAdapterError),
    /// The adapter refused to open a device.
    Device(wgpu::RequestDeviceError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(e) => write!(f, "no usable GPU: {e}"),
            Self::Device(e) => write!(f, "cannot open the GPU: {e}"),
        }
    }
}

impl Error for GpuError {}

/// An open GPU with the compiled matmul kernel.
#[derive(Debug)]
pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    name: String,
}

/// A matrix in GPU memory, created by [`Gpu::upload`] or [`Gpu::matmul`].
#[derive(Debug)]
#[must_use]
pub struct GpuMatrix {
    buffer: wgpu::Buffer,
    rows: usize,
    cols: usize,
}

impl GpuMatrix {
    /// `[rows, columns]`, without padding.
    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.cols]
    }
}

/// Bytes of a padded `rows × cols` matrix of `f32`.
fn padded_bytes(rows: usize, cols: usize) -> u64 {
    (rows.next_multiple_of(TILE) * cols.next_multiple_of(TILE) * size_of::<f32>()) as u64
}

impl Gpu {
    /// Opens the fastest available GPU and compiles the kernel.
    ///
    /// # Errors
    ///
    /// Returns a [`GpuError`] if there is no GPU or it cannot be opened.
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(async {
            let instance = wgpu::Instance::default();
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    ..Default::default()
                })
                .await
                .map_err(GpuError::Adapter)?;
            // Ask for all the adapter offers: the default limits cap a
            // buffer binding at 128 MiB.
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_limits: adapter.limits(),
                    ..Default::default()
                })
                .await
                .map_err(GpuError::Device)?;
            let shader = device.create_shader_module(wgpu::include_wgsl!("matmul.wgsl"));
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("matmul"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            Ok(Self { device, queue, pipeline, name: adapter.get_info().name })
        })
    }

    /// The adapter's name, for benchmark reports.
    pub fn name(&self) -> &str {
        &self.name
    }

    fn buffer(&self, size: u64, usage: BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn matrix(&self, rows: usize, cols: usize) -> GpuMatrix {
        let usage = BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST;
        GpuMatrix { buffer: self.buffer(padded_bytes(rows, cols), usage), rows, cols }
    }

    /// Copies a 2-D tensor to the GPU, rounding to `f32`.
    ///
    /// # Panics
    ///
    /// Panics if the tensor is not 2-D, is empty, or exceeds GPU limits.
    pub fn upload(&self, t: &Tensor) -> GpuMatrix {
        let &[rows, cols] = t.shape() else {
            panic!("upload needs a 2-D tensor, shape is {:?}", t.shape())
        };
        assert!(rows * cols > 0, "upload needs a non-empty tensor, shape is {:?}", t.shape());
        let width = cols.next_multiple_of(TILE);
        let mut padded = vec![0.0_f32; rows.next_multiple_of(TILE) * width];
        for (dst, src) in padded.chunks_exact_mut(width).zip(t.data().chunks_exact(cols)) {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s as f32;
            }
        }
        let m = self.matrix(rows, cols);
        self.queue.write_buffer(&m.buffer, 0, bytemuck::cast_slice(&padded));
        m
    }

    /// Submits the product `a · b` and returns without waiting for it.
    /// [`Gpu::download`] waits.
    ///
    /// # Panics
    ///
    /// Panics if the inner dimensions differ or the result exceeds GPU
    /// limits.
    pub fn matmul(&self, a: &GpuMatrix, b: &GpuMatrix) -> GpuMatrix {
        assert_eq!(a.cols, b.rows, "matmul shape mismatch: {:?} · {:?}", a.shape(), b.shape());
        let c = self.matrix(a.rows, b.cols);
        let tiles = [a.rows, a.cols, b.cols].map(|n| n.div_ceil(TILE) as u32);
        let dims = self.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let dims_data = [tiles[0], tiles[1], tiles[2], 0];
        self.queue.write_buffer(&dims, 0, bytemuck::cast_slice(&dims_data));

        let entries: Vec<_> = [&dims, &a.buffer, &b.buffer, &c.buffer]
            .iter()
            .zip(0..)
            .map(|(buffer, binding)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = |tiles: u32| tiles.div_ceil(WORKGROUP as u32);
            pass.dispatch_workgroups(groups(tiles[2]), groups(tiles[0]), 1);
        }
        self.queue.submit([encoder.finish()]);
        c
    }

    /// Blocks until all submitted products are finished.
    ///
    /// # Panics
    ///
    /// Panics if the GPU is lost.
    pub fn wait(&self) {
        self.device.poll(wgpu::PollType::Wait).expect("GPU lost while waiting");
    }

    /// Waits for a matrix and copies it back.
    ///
    /// # Panics
    ///
    /// Panics if the GPU is lost.
    pub fn download(&self, m: &GpuMatrix) -> Tensor {
        let size = padded_bytes(m.rows, m.cols);
        let staging = self.buffer(size, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&m.buffer, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);
        staging.map_async(wgpu::MapMode::Read, .., |result| {
            result.expect("GPU lost while reading back");
        });
        self.wait();
        let bytes = staging.get_mapped_range(..);
        let padded: &[f32] = bytemuck::cast_slice(&bytes);
        let data = padded
            .chunks_exact(m.cols.next_multiple_of(TILE))
            .take(m.rows)
            .flat_map(|row| row[..m.cols].iter().map(|&x| f64::from(x)))
            .collect();
        Tensor::new(data, &[m.rows, m.cols])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use corrode_nn::rng::Rng;

    /// CI runners have no GPU; there the tests report that they did nothing.
    fn gpu() -> Option<Gpu> {
        Gpu::new().map_err(|e| eprintln!("skipped: {e}")).ok()
    }

    #[test]
    fn matches_the_cpu_for_all_paddings() {
        let Some(gpu) = gpu() else { return };
        let mut rng = Rng::new(0);
        for (m, k, n) in [(1, 1, 1), (4, 4, 4), (3, 5, 7), (33, 34, 35), (64, 784, 128)] {
            let (a, b) = (Tensor::randn(&[m, k], &mut rng), Tensor::randn(&[k, n], &mut rng));
            let got = gpu.download(&gpu.matmul(&gpu.upload(&a), &gpu.upload(&b)));
            let tolerance = 1e-5 * (k as f64).sqrt().max(1.0);
            assert!(got.approx_eq(&a.matmul(&b), tolerance), "{m}x{k}x{n}");
        }
    }

    #[test]
    fn products_can_be_chained_on_the_gpu() {
        let Some(gpu) = gpu() else { return };
        let mut rng = Rng::new(1);
        let [a, b, c] = [[5, 6], [6, 7], [7, 2]].map(|shape| Tensor::randn(&shape, &mut rng));
        let ab = gpu.matmul(&gpu.upload(&a), &gpu.upload(&b));
        let abc = gpu.download(&gpu.matmul(&ab, &gpu.upload(&c)));
        assert!(abc.approx_eq(&a.matmul(&b).matmul(&c), 1e-4));
    }
}
