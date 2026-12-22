//! Compares matmul on the CPU (`f64`, all cores) and the GPU (`f32`).
//!
//! ```bash
//! cargo run --release -p corrode-wgpu --example compare
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use corrode_nn::rng::Rng;
use corrode_nn::tensor::Tensor;
use corrode_wgpu::Gpu;

/// Median time of `f` over about half a second, at least five runs, after
/// one unmeasured warm-up run.
fn median_ms(mut f: impl FnMut()) -> f64 {
    f();
    let begin = Instant::now();
    let mut times = Vec::new();
    while times.len() < 5 || begin.elapsed() < Duration::from_millis(500) {
        let start = Instant::now();
        f();
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gpu = Gpu::new()?;
    println!("GPU: {}\n", gpu.name());
    println!("   n    CPU f64    GPU f32   GPU + copies   (ms per n × n product)");
    for n in [64, 128, 256, 512, 1024, 2048] {
        let mut rng = Rng::new(0);
        let (a, b) = (Tensor::randn(&[n, n], &mut rng), Tensor::randn(&[n, n], &mut rng));
        let (ga, gb) = (gpu.upload(&a), gpu.upload(&b));
        let cpu = median_ms(|| drop(black_box(a.matmul(&b))));
        let kernel = median_ms(|| {
            let _c = gpu.matmul(&ga, &gb);
            gpu.wait();
        });
        let total = median_ms(|| {
            drop(black_box(gpu.download(&gpu.matmul(&gpu.upload(&a), &gpu.upload(&b)))));
        });
        println!("{n:>4} {cpu:>10.3} {kernel:>10.3} {total:>14.3}");
    }
    Ok(())
}
