use std::path::Path;
use strath::field::{HeightField, WorldScale};
use strath::io::png::write_heightmap_png16;
use strath::noise::{FractalParams, ridged_multifractal};
use strath::parallel::par_for_each_row_mut;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 && (args[1] == "--version" || args[1] == "-V") {
        println!("strath {}", env!("CARGO_PKG_VERSION"));
        return;
    }

    let size = 256usize;
    let mut hf = HeightField::new(size, size, WorldScale::default());
    let w = hf.width;
    let h = hf.height;
    let max_e = hf.scale.max_elevation_m;
    let params = FractalParams {
        freq: 2.2,
        octaves: 6,
        lacunarity: 2.1,
        gain: 0.5,
        seed: 42,
        tileable: false,
    };
    par_for_each_row_mut(&mut hf.bedrock, w, |y, row| {
        let v = y as f32 / (h - 1) as f32;
        for (x, cell) in row.iter_mut().enumerate() {
            let u = x as f32 / (w - 1) as f32;
            *cell = ridged_multifractal(u, v, params, 2.2) * max_e;
        }
    });
    let (lo, hi) = hf.elevation_range();
    println!(
        "strath {} bootstrap: {}x{} terrain [{:.1}m .. {:.1}m]",
        env!("CARGO_PKG_VERSION"),
        w,
        h,
        lo,
        hi
    );
    if args.len() > 2 && args[1] == "demo" {
        let combined = hf.combined_heights();
        write_heightmap_png16(Path::new(&args[2]), w, h, &combined, lo, hi)
            .expect("failed to write 16-bit PNG");
        println!("wrote {}", args[2]);
    }
}
