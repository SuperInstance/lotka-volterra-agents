//! Perturbation testing and resilience scoring.

use crate::equilibrium::EquilibriumFinder;
use crate::error::LvError;
use crate::lv_system::LVSystem;
use crate::timeseries::Timeseries;

/// Result of a perturbation test.
#[derive(Clone, Debug)]
pub struct PerturbationResult {
    /// The perturbed starting populations.
    pub perturbed: Vec<f64>,
    /// Populations after recovery period.
    pub recovered: Vec<f64>,
    /// Equilibrium populations (target).
    pub equilibrium: Vec<f64>,
    /// Maximum absolute deviation from equilibrium during recovery.
    pub max_deviation: f64,
    /// Time to recover within tolerance (in generations).
    pub recovery_time: Option<f64>,
    /// Resilience score (0-1, higher is better). Computed as 1/(1+recovery_time).
    pub resilience_score: f64,
    /// Whether the system recovered within the simulation window.
    pub recovered_successfully: bool,
}

/// Tests the resilience of LV equilibria to perturbations.
pub struct PerturbationTest {
    /// Perturbation magnitude as a fraction of equilibrium (default 0.1 = 10%).
    pub magnitude: f64,
    /// Integration timestep.
    pub dt: f64,
    /// Maximum simulation time for recovery.
    pub max_time: f64,
    /// Tolerance for "recovered" (fraction of equilibrium).
    pub tolerance: f64,
}

impl Default for PerturbationTest {
    fn default() -> Self {
        Self {
            magnitude: 0.1,
            dt: 0.01,
            max_time: 100.0,
            tolerance: 0.01,
        }
    }
}

impl PerturbationTest {
    pub fn new(magnitude: f64) -> Self {
        Self {
            magnitude,
            ..Default::default()
        }
    }

    /// Push the coexistence point by `magnitude` (alternating up and down) and
    /// watch whether it comes back.
    pub fn run(&self, system: &LVSystem) -> Result<PerturbationResult, LvError> {
        if !(0.0..1.0).contains(&self.magnitude) {
            return Err(LvError::BadValue);
        }
        let eq = equilibrium(system)?;
        let displacement: Vec<f64> = eq
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                e * sign * self.magnitude
            })
            .collect();
        self.follow(system, eq, &displacement)
    }

    /// The same with a given displacement. Every displaced population must
    /// stay positive.
    pub fn run_custom(
        &self,
        system: &LVSystem,
        displacement: &[f64],
    ) -> Result<PerturbationResult, LvError> {
        self.follow(system, equilibrium(system)?, displacement)
    }

    /// Deviations are relative to each equilibrium population. The system has
    /// recovered if it is within `tolerance` at `max_time`; `recovery_time` is
    /// when it last came inside.
    fn follow(
        &self,
        system: &LVSystem,
        eq: Vec<f64>,
        displacement: &[f64],
    ) -> Result<PerturbationResult, LvError> {
        if displacement.len() != eq.len() {
            return Err(LvError::Dimension);
        }
        let perturbed: Vec<f64> = eq.iter().zip(displacement).map(|(e, d)| e + d).collect();
        if !(self.tolerance > 0.0 && perturbed.iter().all(|p| p.is_finite() && *p > 0.0)) {
            return Err(LvError::BadValue);
        }
        let steps = Timeseries::new(self.dt).steps(eq.len(), self.max_time)?;
        let deviation = |p: &[f64]| {
            p.iter()
                .zip(&eq)
                .fold(0.0_f64, |m, (p, e)| m.max((p - e).abs() / e))
        };
        let mut current = perturbed.clone();
        let mut max_deviation = deviation(&current);
        let mut inside_since = (max_deviation < self.tolerance).then_some(0.0);
        for step in 1..=steps {
            current = system.step_rk4(&current, self.dt);
            if !current.iter().all(|p| p.is_finite()) {
                return Err(LvError::Diverged);
            }
            let now = deviation(&current);
            max_deviation = max_deviation.max(now);
            if now >= self.tolerance {
                inside_since = None;
            } else if inside_since.is_none() {
                inside_since = Some(step as f64 * self.dt);
            }
        }
        // A push that never left the tolerance shows nothing either way.
        let recovery_time = inside_since.filter(|_| max_deviation >= self.tolerance);
        Ok(PerturbationResult {
            perturbed,
            recovered: current,
            equilibrium: eq,
            max_deviation,
            recovery_time,
            resilience_score: recovery_time.map_or(0.0, |t| 1.0 / (1.0 + t)),
            recovered_successfully: recovery_time.is_some(),
        })
    }
}

fn equilibrium(system: &LVSystem) -> Result<Vec<f64>, LvError> {
    let found = EquilibriumFinder::find_coexistence(system);
    if found.feasible {
        Ok(found.populations)
    } else {
        Err(LvError::NoCoexistence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interaction_matrix::InteractionMatrix;

    #[test]
    fn test_single_species_recovery() {
        let sys = LVSystem::new(
            vec![1.0],
            vec![100.0],
            InteractionMatrix::identity(1).unwrap(),
        )
        .unwrap();
        let test = PerturbationTest::new(0.2);
        let result = test.run(&sys).unwrap();
        assert!(result.recovered_successfully);
        assert!(result.resilience_score > 0.0);
    }

    #[test]
    fn test_two_species_recovery() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let test = PerturbationTest::new(0.1);
        let result = test.run(&sys).unwrap();
        assert!(result.recovered_successfully);
    }

    #[test]
    fn test_perturbed_values() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let test = PerturbationTest::new(0.2);
        let result = test.run(&sys).unwrap();
        let eq = 100.0 / 1.5;
        // Species 0 gets +20%, species 1 gets -20%
        assert!((result.perturbed[0] - eq * 1.2).abs() < 1e-6);
        assert!((result.perturbed[1] - eq * 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_faster_growth_faster_recovery() {
        let sys_slow = LVSystem::two_species(0.5, 0.5, 100.0, 100.0, 0.5, 0.5);
        let sys_fast = LVSystem::two_species(2.0, 2.0, 100.0, 100.0, 0.5, 0.5);
        let test = PerturbationTest::new(0.1);
        let slow = test.run(&sys_slow).unwrap();
        let fast = test.run(&sys_fast).unwrap();
        // Faster growth should recover sooner
        assert!(fast.recovery_time.unwrap() < slow.recovery_time.unwrap());
    }

    #[test]
    fn test_custom_perturbation() {
        let sys = LVSystem::new(
            vec![1.0],
            vec![100.0],
            InteractionMatrix::identity(1).unwrap(),
        )
        .unwrap();
        let test = PerturbationTest::default();
        let result = test.run_custom(&sys, &[10.0]).unwrap();
        assert!(result.recovered_successfully);
        assert!((result.perturbed[0] - 110.0).abs() < 1e-6);
    }
}
