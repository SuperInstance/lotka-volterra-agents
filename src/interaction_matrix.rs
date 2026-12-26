//! Interaction matrix for competitive Lotka-Volterra systems.

use crate::error::{LvError, MAX_SPECIES};
use std::fmt;

/// Square interaction (competition) matrix for N species.
///
/// Entry `a[i][j]` represents the competitive effect of species j on species i.
/// Diagonal entries are typically 1.0 (intraspecific competition).
#[derive(Clone, Debug)]
pub struct InteractionMatrix {
    /// Row-major storage. `data[i * n + j]` = effect of j on i.
    data: Vec<f64>,
    n: usize,
}

impl InteractionMatrix {
    /// Create an N×N identity interaction matrix (no interspecific competition).
    /// The identity matrix; `n` is at most [`MAX_SPECIES`].
    pub fn identity(n: usize) -> Result<Self, LvError> {
        if n > MAX_SPECIES {
            return Err(LvError::TooLarge);
        }
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        Ok(Self { data, n })
    }

    /// An n by n matrix from row-major data.
    pub fn from_slice(n: usize, data: &[f64]) -> Result<Self, LvError> {
        if n > MAX_SPECIES {
            return Err(LvError::TooLarge);
        }
        if data.len() != n * n {
            return Err(LvError::Dimension);
        }
        Ok(Self {
            data: data.to_vec(),
            n,
        })
    }

    pub fn from_2d(rows: &[Vec<f64>]) -> Result<Self, LvError> {
        if rows.iter().any(|row| row.len() != rows.len()) {
            return Err(LvError::Dimension);
        }
        Self::from_slice(rows.len(), &rows.concat())
    }

    pub fn two_species(alpha_12: f64, alpha_21: f64) -> Self {
        Self {
            data: vec![1.0, alpha_12, alpha_21, 1.0],
            n: 2,
        }
    }

    pub(crate) fn empty() -> Self {
        Self {
            data: Vec::new(),
            n: 0,
        }
    }

    /// Number of species (matrix dimension).
    pub fn n(&self) -> usize {
        self.n
    }

    /// Entry `(i, j)`; NaN outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i < self.n && j < self.n {
            self.data[i * self.n + j]
        } else {
            f64::NAN
        }
    }

    /// Set entry `(i, j)`; `false`, with no change, outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, val: f64) -> bool {
        let inside = i < self.n && j < self.n;
        if inside {
            self.data[i * self.n + j] = val;
        }
        inside
    }

    /// Row `i`; empty outside the matrix.
    pub fn row(&self, i: usize) -> &[f64] {
        if i < self.n {
            &self.data[i * self.n..(i + 1) * self.n]
        } else {
            &[]
        }
    }

    /// Check if the matrix is symmetric (A = A^T).
    pub fn is_symmetric(&self) -> bool {
        self.is_symmetric_tol(1e-10)
    }

    /// Check symmetry with a tolerance.
    pub fn is_symmetric_tol(&self, tol: f64) -> bool {
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                if (self.get(i, j) - self.get(j, i)).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// The n eigenvalues, largest real part first.
    ///
    /// All are NaN when they could not be computed (an entry is not finite, or
    /// the iteration did not settle).
    pub fn eigenvalues(&self) -> Vec<ComplexEigenvalue> {
        let found = crate::eigen::eigenvalues(&self.data, self.n)
            .unwrap_or_else(|| vec![(f64::NAN, f64::NAN); self.n]);
        let mut eigs: Vec<ComplexEigenvalue> = found
            .into_iter()
            .map(|(real, imag)| ComplexEigenvalue { real, imag })
            .collect();
        eigs.sort_by(|a, b| b.real.total_cmp(&a.real).then(b.imag.total_cmp(&a.imag)));
        eigs
    }

    /// Check if all eigenvalues have the indicated sign pattern for stability.
    /// For a competition matrix to lead to stable coexistence, the matrix should
    /// be positive definite (all eigenvalues positive when considering -A).
    /// Whether every eigenvalue has a positive real part (positive definite
    /// when the matrix is symmetric).
    pub fn is_positive_definite(&self) -> bool {
        self.eigenvalues().iter().all(|e| e.real > 0.0)
    }

    /// Matrix-vector multiplication: result[i] = sum_j A[i][j] * v[j].
    pub fn mul_vec(&self, v: &[f64]) -> Vec<f64> {
        if v.len() != self.n {
            return vec![f64::NAN; self.n];
        }
        (0..self.n)
            .map(|i| {
                let row = self.row(i);
                row.iter().zip(v.iter()).map(|(a, b)| a * b).sum()
            })
            .collect()
    }
}

impl fmt::Display for InteractionMatrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.n {
            let row = self.row(i);
            let formatted: Vec<String> = row.iter().map(|v| format!("{:8.4}", v)).collect();
            writeln!(f, "[{}]", formatted.join(", "))?;
        }
        Ok(())
    }
}

/// A complex eigenvalue with real and imaginary parts.
#[derive(Clone, Debug, PartialEq)]
pub struct ComplexEigenvalue {
    pub real: f64,
    pub imag: f64,
}

impl ComplexEigenvalue {
    pub fn magnitude(&self) -> f64 {
        (self.real * self.real + self.imag * self.imag).sqrt()
    }

    pub fn is_real(&self) -> bool {
        self.imag.abs() < 1e-10
    }
}

impl fmt::Display for ComplexEigenvalue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.imag.abs() < 1e-10 {
            write!(f, "{:.6}", self.real)
        } else if self.imag >= 0.0 {
            write!(f, "{:.6} + {:.6}i", self.real, self.imag)
        } else {
            write!(f, "{:.6} - {:.6}i", self.real, -self.imag)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity_matrix() {
        let m = InteractionMatrix::identity(3).unwrap();
        assert_eq!(m.n(), 3);
        for i in 0..3 {
            for j in 0..3 {
                if i == j {
                    assert!((m.get(i, j) - 1.0).abs() < 1e-10);
                } else {
                    assert!(m.get(i, j).abs() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn test_symmetry_check() {
        let symmetric = InteractionMatrix::two_species(0.5, 0.5);
        assert!(symmetric.is_symmetric());

        let asymmetric = InteractionMatrix::two_species(0.3, 0.7);
        assert!(!asymmetric.is_symmetric());
    }

    #[test]
    fn test_eigenvalues_2x2_identity() {
        let m = InteractionMatrix::identity(2).unwrap();
        let eigs = m.eigenvalues();
        assert_eq!(eigs.len(), 2);
        assert!((eigs[0].real - 1.0).abs() < 1e-10);
        assert!((eigs[1].real - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_eigenvalues_2x2_general() {
        let m = InteractionMatrix::from_2d(&[
            vec![2.0, 1.0],
            vec![1.0, 3.0],
        ]).unwrap();
        let eigs = m.eigenvalues();
        // Eigenvalues of [[2,1],[1,3]]: trace=5, det=5, disc=5
        // (5 ± sqrt(5))/2 ≈ 3.618, 1.382
        let expected = [(5.0 + 5.0_f64.sqrt()) / 2.0, (5.0 - 5.0_f64.sqrt()) / 2.0];
        assert!((eigs[0].real - expected[0]).abs() < 1e-6);
        assert!((eigs[1].real - expected[1]).abs() < 1e-6);
    }

    #[test]
    fn test_eigenvalues_complex() {
        // Matrix with complex eigenvalues: [[0, -1], [1, 0]]
        let m = InteractionMatrix::from_2d(&[
            vec![0.0, -1.0],
            vec![1.0, 0.0],
        ]).unwrap();
        let eigs = m.eigenvalues();
        // Eigenvalues are ±i
        assert!(eigs[0].imag.abs() > 0.5); // has imaginary part
    }

    #[test]
    fn test_mul_vec() {
        let m = InteractionMatrix::from_2d(&[
            vec![1.0, 2.0],
            vec![3.0, 4.0],
        ]).unwrap();
        let v = vec![1.0, 1.0];
        let result = m.mul_vec(&v);
        assert!((result[0] - 3.0).abs() < 1e-10);
        assert!((result[1] - 7.0).abs() < 1e-10);
    }

    #[test]
    fn test_positive_definite() {
        let m = InteractionMatrix::from_2d(&[
            vec![2.0, 1.0],
            vec![1.0, 2.0],
        ]).unwrap();
        assert!(m.is_positive_definite());

        let m2 = InteractionMatrix::from_2d(&[
            vec![-1.0, 0.0],
            vec![0.0, -1.0],
        ]).unwrap();
        assert!(!m2.is_positive_definite());
    }

    #[test]
    fn test_from_slice() {
        let data = [1.0, 0.5, 0.3, 1.0];
        let m = InteractionMatrix::from_slice(2, &data).unwrap();
        assert!((m.get(0, 1) - 0.5).abs() < 1e-10);
        assert!((m.get(1, 0) - 0.3).abs() < 1e-10);
    }
}
