//! Zero-dependency deterministic multi-core parallel execution helpers built on `std::thread::scope`
//! (with transparent single-threaded sequential fallback on `wasm32-unknown-unknown`).

#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroUsize;

/// Returns the number of worker threads to use (capped sensibly for memory bandwidth; `1` on `wasm32`).
pub fn worker_count() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        1
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(4)
            .max(1)
    }
}

#[inline(never)]
fn par_for_each_row_mut_dyn<T: Send>(
    data: &mut [T],
    width: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    if width == 0 || data.is_empty() {
        return;
    }
    #[cfg(target_arch = "wasm32")]
    {
        for (y, row) in data.chunks_exact_mut(width).enumerate() {
            f(y, row);
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let height = data.len() / width;
        let threads = worker_count().min(height.max(1));
        if threads <= 1 || height < 32 {
            for (y, row) in data.chunks_exact_mut(width).enumerate() {
                f(y, row);
            }
            return;
        }
        let rows_per_chunk = height.div_ceil(threads);
        let elems_per_chunk = rows_per_chunk * width;
        std::thread::scope(|s| {
            for (chunk_idx, chunk) in data.chunks_mut(elems_per_chunk).enumerate() {
                let start_y = chunk_idx * rows_per_chunk;
                s.spawn(move || {
                    for (dy, row) in chunk.chunks_exact_mut(width).enumerate() {
                        f(start_y + dy, row);
                    }
                });
            }
        });
    }
}

/// Executes `f(row_idx, row_slice)` across mutable rows of a 2D buffer in parallel.
#[inline]
pub fn par_for_each_row_mut<T, F>(data: &mut [T], width: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    par_for_each_row_mut_dyn(data, width, &f);
}

#[inline(never)]
fn par_map_rows_dyn<T: Send>(height: usize, f: &(dyn Fn(usize) -> T + Sync)) -> Vec<T> {
    #[cfg(target_arch = "wasm32")]
    {
        (0..height).map(f).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = worker_count().min(height.max(1));
        if threads <= 1 || height < 32 {
            return (0..height).map(f).collect();
        }
        let rows_per_chunk = height.div_ceil(threads);
        let chunks: Vec<Vec<T>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for chunk_idx in 0..threads {
                let start = chunk_idx * rows_per_chunk;
                if start >= height {
                    break;
                }
                let end = (start + rows_per_chunk).min(height);
                handles.push(s.spawn(move || (start..end).map(f).collect::<Vec<T>>()));
            }
            handles
                .into_iter()
                .enumerate()
                .map(|(chunk_idx, h)| {
                    h.join().unwrap_or_else(|_| {
                        let start = chunk_idx * rows_per_chunk;
                        let end = (start + rows_per_chunk).min(height);
                        (start..end).map(f).collect::<Vec<T>>()
                    })
                })
                .collect()
        });
        let mut out = Vec::with_capacity(height);
        for mut c in chunks {
            out.append(&mut c);
        }
        out
    }
}

/// Executes `f(row_idx)` for `0..height` in parallel and collects row results in deterministic order.
#[inline]
pub fn par_map_rows<T, F>(height: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    par_map_rows_dyn(height, &f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_rows_matches_serial() {
        let width = 64;
        let height = 97;
        let mut buf = vec![0u32; width * height];
        par_for_each_row_mut(&mut buf, width, |y, row| {
            for (x, v) in row.iter_mut().enumerate() {
                *v = (y * width + x) as u32;
            }
        });
        for y in 0..height {
            for x in 0..width {
                assert_eq!(buf[y * width + x], (y * width + x) as u32);
            }
        }
    }
}
