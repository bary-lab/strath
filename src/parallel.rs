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

#[inline(never)]
fn heapsort_by_dyn<T>(slice: &mut [T], cmp: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering) {
    let len = slice.len();
    if len <= 1 {
        return;
    }
    let sift = |s: &mut [T],
                mut root: usize,
                end: usize,
                cmp: &mut dyn FnMut(&T, &T) -> std::cmp::Ordering| {
        loop {
            let left = 2 * root + 1;
            if left >= end {
                break;
            }
            let mut best = left;
            let right = left + 1;
            if right < end && cmp(&s[left], &s[right]) == std::cmp::Ordering::Less {
                best = right;
            }
            if cmp(&s[root], &s[best]) == std::cmp::Ordering::Less {
                s.swap(root, best);
                root = best;
            } else {
                break;
            }
        }
    };
    let mut start = len / 2;
    while start > 0 {
        start -= 1;
        sift(slice, start, len, cmp);
    }
    let mut end = len;
    while end > 1 {
        end -= 1;
        slice.swap(0, end);
        sift(slice, 0, end, cmp);
    }
}

/// Compact in-place $O(N \log N)$ heapsort eliminating `core::slice::sort` driftsort code bloat.
#[inline]
pub(crate) fn sort_slice_by<T>(
    slice: &mut [T],
    mut cmp: impl FnMut(&T, &T) -> std::cmp::Ordering,
) {
    heapsort_by_dyn(slice, &mut cmp);
}

/// Non-generic ascending `f32::total_cmp` $O(N \log N)$ in-place heapsort.
#[inline(never)]
pub(crate) fn sort_f32_asc(slice: &mut [f32]) {
    heapsort_by_dyn(slice, &mut f32::total_cmp);
}

/// Non-generic descending index heapsort ordering `order` by `values[idx]` descending.
#[inline(never)]
pub(crate) fn sort_indices_by_f32_desc(order: &mut [usize], values: &[f32]) {
    heapsort_by_dyn(order, &mut |&a, &b| values[b].total_cmp(&values[a]));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_heapsort_helpers_match_exact_total_order() {
        let mut xs = vec![9.5f32, -2.0, 4.25, 0.0, 9.5, -100.0, 3.25, 1.0];
        sort_f32_asc(&mut xs);
        assert_eq!(xs, vec![-100.0, -2.0, 0.0, 1.0, 3.25, 4.25, 9.5, 9.5]);

        let vals = [12.0f32, 85.0, 3.0, 44.0, 85.0, -5.0];
        let mut ord: Vec<usize> = (0..vals.len()).collect();
        sort_indices_by_f32_desc(&mut ord, &vals);
        for w in ord.windows(2) {
            assert!(vals[w[0]] >= vals[w[1]]);
        }
    }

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
