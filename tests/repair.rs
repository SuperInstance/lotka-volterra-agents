use lotka_volterra_agents::*;

fn rnd(x: &mut u64) -> f64 {
    *x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*x >> 11) as f64 / (1u64 << 53) as f64
}

/// Q D Q^-1 with Q a product of random shears has the eigenvalues of D.
#[test]
fn eigenvalues_of_similar_matrices() {
    let mut x = 1u64;
    for case in 0..500 {
        let n = 3 + (rnd(&mut x) * 4.0) as usize;
        let want: Vec<f64> = (0..n)
            .map(|i| i as f64 * 1.5 - 4.0 + rnd(&mut x) * 0.5)
            .collect();
        for symmetric in [true, false] {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                a[i * n + i] = want[i];
            }
            for _ in 0..3 * n {
                let i = (rnd(&mut x) * n as f64) as usize;
                let j = (i + 1 + (rnd(&mut x) * (n - 1) as f64) as usize) % n;
                let t = rnd(&mut x) - 0.5;
                let (s, c) = t.sin_cos();
                if symmetric {
                    for k in 0..n {
                        let (u, v) = (a[i * n + k], a[j * n + k]);
                        a[i * n + k] = c * u - s * v;
                        a[j * n + k] = s * u + c * v;
                    }
                    for k in 0..n {
                        let (u, v) = (a[k * n + i], a[k * n + j]);
                        a[k * n + i] = c * u - s * v;
                        a[k * n + j] = s * u + c * v;
                    }
                } else {
                    for k in 0..n {
                        a[i * n + k] += t * a[j * n + k];
                    }
                    for k in 0..n {
                        a[k * n + j] -= t * a[k * n + i];
                    }
                }
            }
            let mut got: Vec<f64> = InteractionMatrix::from_slice(n, &a)
                .unwrap()
                .eigenvalues()
                .iter()
                .map(|e| e.real)
                .collect();
            got.sort_by(f64::total_cmp);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1e-6,
                    "case {case} symmetric {symmetric}: {got:?} {want:?}"
                );
            }
        }
    }
}

#[test]
fn unstable_cycle_is_not_reported_stable() {
    // Coexistence at (1,1,1); eigenvalues -(1 + a w + b w^2), real part +0.2.
    let m = InteractionMatrix::from_2d(&[
        vec![1.0, 4.0, 0.0],
        vec![0.0, 1.0, 4.0],
        vec![4.0, 0.0, 1.0],
    ])
    .unwrap();
    let s = LVSystem::new(vec![1.0; 3], vec![5.0; 3], m).unwrap();
    let r = StabilityAnalyzer::analyze(&s);
    assert!(!r.is_stable, "{:?}", r.eigenvalues);
    assert!(
        r.eigenvalues
            .iter()
            .any(|e| (e.real - 0.2).abs() < 1e-9 && e.imag.abs() > 0.5),
        "{:?}",
        r.eigenvalues
    );
}

#[test]
fn small_equilibrium_is_not_recovered_for_free() {
    // Bistable: the coexistence point is a saddle, at populations of 0.001.
    let s = LVSystem::two_species(1.0, 1.0, 0.003, 0.003, 2.0, 2.0);
    let r = PerturbationTest::new(0.1).run(&s).unwrap();
    assert!(!r.recovered_successfully, "{r:?}");
}

#[test]
fn too_long_a_step_is_not_an_extinction() {
    let s = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
    let p = s.step_euler(&[500.0, 500.0], 1.0);
    assert!(p[0] != 0.0, "{p:?}");
}

#[test]
fn nan_is_not_an_equilibrium_or_convergence() {
    let s = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
    assert!(!EquilibriumFinder::verify_equilibrium(&s, &[f64::NAN, 1.0]));
}
