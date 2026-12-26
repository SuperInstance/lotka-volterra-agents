//! Eigenvalues of a real square matrix: Hessenberg reduction, then shifted QR
//! in complex arithmetic.

#[derive(Clone, Copy)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn scale(self, k: f64) -> C {
        C(self.0 * k, self.1 * k)
    }
    fn conj(self) -> C {
        C(self.0, -self.1)
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn sqrt(self) -> C {
        let r = self.abs();
        let re = ((r + self.0) / 2.0).max(0.0).sqrt();
        let im = ((r - self.0) / 2.0).max(0.0).sqrt();
        C(re, if self.1 < 0.0 { -im } else { im })
    }
}

/// Make `a` (row-major, n by n) upper Hessenberg by a similarity transform.
fn hessenberg(a: &mut [f64], n: usize) {
    for m in 1..n.saturating_sub(1) {
        let pivot = (m..n)
            .max_by(|&i, &j| a[i * n + m - 1].abs().total_cmp(&a[j * n + m - 1].abs()))
            .unwrap_or(m);
        if a[pivot * n + m - 1] == 0.0 {
            continue;
        }
        if pivot != m {
            for j in 0..n {
                a.swap(pivot * n + j, m * n + j);
            }
            for i in 0..n {
                a.swap(i * n + pivot, i * n + m);
            }
        }
        for i in m + 1..n {
            let f = a[i * n + m - 1] / a[m * n + m - 1];
            for j in 0..n {
                a[i * n + j] -= f * a[m * n + j];
            }
            for k in 0..n {
                a[k * n + m] += f * a[k * n + i];
            }
            a[i * n + m - 1] = 0.0;
        }
    }
}

/// `(real, imaginary)` pairs, or `None` when the input is not finite or the
/// iteration did not settle.
pub(crate) fn eigenvalues(matrix: &[f64], n: usize) -> Option<Vec<(f64, f64)>> {
    if !matrix.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut real = matrix.to_vec();
    hessenberg(&mut real, n);
    let norm = real.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let mut h: Vec<C> = real.iter().map(|&x| C(x, 0.0)).collect();
    let mut found = Vec::with_capacity(n);
    let (mut m, mut iterations) = (n, 0);
    while m > 0 {
        // Start of the unreduced block that ends at row m - 1.
        let mut l = m - 1;
        while l > 0 {
            let mut size = h[(l - 1) * n + l - 1].abs() + h[l * n + l].abs();
            if size == 0.0 {
                size = norm;
            }
            if h[l * n + l - 1].abs() <= f64::EPSILON * size {
                break;
            }
            l -= 1;
        }
        let last = (m - 1) * n + m - 1;
        if l == m - 1 {
            found.push(h[last]);
            m -= 1;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > 100 {
            return None;
        }
        let (a, b) = (h[(m - 2) * n + m - 2], h[(m - 2) * n + m - 1]);
        let (c, d) = (h[(m - 1) * n + m - 2], h[last]);
        let shift = if iterations % 11 == 0 {
            // Breaks the cycles that the usual shift can fall into.
            d.add(C(0.75 * c.abs(), 0.5 * c.abs()))
        } else {
            // The eigenvalue of the trailing 2x2 block closest to d.
            let half = a.sub(d).scale(0.5);
            let root = half.mul(half).add(b.mul(c)).sqrt();
            let (p, q) = (half.add(root), half.sub(root));
            d.add(if p.abs() < q.abs() { p } else { q })
        };
        for i in l..m {
            h[i * n + i] = h[i * n + i].sub(shift);
        }
        let mut rotations = Vec::with_capacity(m - l);
        for k in l..m - 1 {
            let (x, y) = (h[k * n + k], h[(k + 1) * n + k]);
            let r = x.abs().hypot(y.abs());
            let (cs, sn) = if r == 0.0 {
                (C(1.0, 0.0), C(0.0, 0.0))
            } else {
                (x.scale(1.0 / r), y.scale(1.0 / r))
            };
            for j in k..m {
                let (u, v) = (h[k * n + j], h[(k + 1) * n + j]);
                h[k * n + j] = cs.conj().mul(u).add(sn.conj().mul(v));
                h[(k + 1) * n + j] = cs.mul(v).sub(sn.mul(u));
            }
            rotations.push((cs, sn));
        }
        for (offset, &(cs, sn)) in rotations.iter().enumerate() {
            let k = l + offset;
            for i in l..(k + 2).min(m) {
                let (u, v) = (h[i * n + k], h[i * n + k + 1]);
                h[i * n + k] = u.mul(cs).add(v.mul(sn));
                h[i * n + k + 1] = v.mul(cs.conj()).sub(u.mul(sn.conj()));
            }
        }
        for i in l..m {
            h[i * n + i] = h[i * n + i].add(shift);
        }
    }
    Some(
        found
            .into_iter()
            .map(|z| (z.0, if z.1.abs() <= 1e-12 * norm { 0.0 } else { z.1 }))
            .collect(),
    )
}
