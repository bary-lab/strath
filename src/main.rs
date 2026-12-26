use std::path::Path;
use strath::erosion::{DropletConfig, ShallowWaterConfig, ThermalConfig};
use strath::field::{HeightField, WorldScale};
use strath::gpu::{ComputeBackend, active_device_info, erode_droplets, erode_shallow_water, erode_thermal};
use strath::io::png::write_heightmap_png16;
use strath::noise::FractalParams;
use strath::tectonics::{BlendMode, apply_ridged};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && (args[1] == "--version" || args[1] == "-V") {
        println!("strath {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    let dev = active_device_info(ComputeBackend::Auto);
    if args.len() > 1 && args[1] == "info" {
        println!(
            "strath {} | device={} | backend={} | gpu={} | max_buf={} MiB",
            env!("CARGO_PKG_VERSION"),
            dev.name,
            dev.backend,
            dev.is_gpu,
            dev.max_storage_buffer_bytes / (1024 * 1024)
        );
        return;
    }

    let size = 256usize;
    let mut hf = HeightField::new(size, size, WorldScale::default());
    apply_ridged(&mut hf, FractalParams::default(), 2.2, 2400.0, BlendMode::Replace);
    let sw_gpu = erode_shallow_water(
        &mut hf,
        ShallowWaterConfig {
            iterations: 80,
            ..ShallowWaterConfig::default()
        },
        ComputeBackend::Auto,
    );
    let dr_gpu = erode_droplets(
        &mut hf,
        DropletConfig {
            droplets: 32_768,
            ..DropletConfig::default()
        },
        ComputeBackend::Auto,
    );
    let th_gpu = erode_thermal(
        &mut hf,
        ThermalConfig {
            iterations: 40,
            ..ThermalConfig::default()
        },
        ComputeBackend::Auto,
    );
    let (lo, hi) = hf.elevation_range();
    println!(
        "strath {} | device={} | gpu(sw={},dr={},th={}) | {}x{} [{:.1}m .. {:.1}m]",
        env!("CARGO_PKG_VERSION"),
        dev.name,
        sw_gpu,
        dr_gpu,
        th_gpu,
        hf.width,
        hf.height,
        lo,
        hi
    );
    if args.len() > 2 && args[1] == "demo" {
        let combined = hf.combined_heights();
        write_heightmap_png16(Path::new(&args[2]), hf.width, hf.height, &combined, lo, hi)
            .expect("failed to write 16-bit PNG");
    }
}
