//! Timeseries simulation of LV dynamics.

use crate::error::{LvError, MAX_VALUES};
use crate::lv_system::LVSystem;

/// A single point in a timeseries.
#[derive(Clone, Debug)]
pub struct TimeseriesPoint {
    /// Time (in generations).
    pub t: f64,
    /// Population values at this time.
    pub populations: Vec<f64>,
}

/// Simulates LV dynamics over time.
pub struct Timeseries {
    /// Integration timestep.
    pub dt: f64,
}

impl Default for Timeseries {
    fn default() -> Self {
        Self { dt: 0.01 }
    }
}

impl Timeseries {
    pub fn new(dt: f64) -> Self {
        Self { dt }
    }

    /// Every step from 0 to `generations`; the last step is shortened to end
    /// there exactly.
    pub fn simulate(
        &self,
        system: &LVSystem,
        initial: &[f64],
        generations: f64,
    ) -> Result<Vec<TimeseriesPoint>, LvError> {
        let mut points = Vec::new();
        self.run(system, initial, generations, |_, t, populations| {
            points.push(TimeseriesPoint {
                t,
                populations: populations.to_vec(),
            });
        })?;
        Ok(points)
    }

    /// Like [`Timeseries::simulate`], keeping about one point per
    /// `sample_interval`, plus the first and last.
    pub fn simulate_sampled(
        &self,
        system: &LVSystem,
        initial: &[f64],
        generations: f64,
        sample_interval: f64,
    ) -> Result<Vec<TimeseriesPoint>, LvError> {
        if !(sample_interval.is_finite() && sample_interval > 0.0) {
            return Err(LvError::BadValue);
        }
        let every = (sample_interval / self.dt).round().max(1.0) as usize;
        let mut points = Vec::new();
        self.run(system, initial, generations, |step, t, populations| {
            if step % every == 0 || t == generations {
                points.push(TimeseriesPoint {
                    t,
                    populations: populations.to_vec(),
                });
            }
        })?;
        Ok(points)
    }

    pub fn final_populations(
        &self,
        system: &LVSystem,
        initial: &[f64],
        generations: f64,
    ) -> Result<Vec<f64>, LvError> {
        let mut last = Vec::new();
        self.run(system, initial, generations, |_, t, populations| {
            if t == generations {
                last = populations.to_vec();
            }
        })?;
        Ok(last)
    }

    /// Whether the end state is within `tolerance` of `equilibrium`
    /// (relative to the larger of 1 and each value). `false` on any error.
    pub fn converges(
        &self,
        system: &LVSystem,
        initial: &[f64],
        generations: f64,
        equilibrium: &[f64],
        tolerance: f64,
    ) -> bool {
        match self.final_populations(system, initial, generations) {
            Ok(end) => {
                end.len() == equilibrium.len()
                    && end
                        .iter()
                        .zip(equilibrium)
                        .all(|(p, e)| (p - e).abs() / e.abs().max(1.0) <= tolerance)
            }
            Err(_) => false,
        }
    }

    /// The number of steps for this request, if it is a reasonable one.
    pub(crate) fn steps(&self, species: usize, generations: f64) -> Result<usize, LvError> {
        if !(self.dt.is_finite() && self.dt > 0.0 && generations.is_finite() && generations >= 0.0)
        {
            return Err(LvError::BadValue);
        }
        let steps = (generations / self.dt - 1e-9).ceil().max(0.0);
        if (steps + 1.0) * species.max(1) as f64 > MAX_VALUES as f64 {
            return Err(LvError::TooLarge);
        }
        Ok(steps as usize)
    }

    fn run(
        &self,
        system: &LVSystem,
        initial: &[f64],
        generations: f64,
        mut visit: impl FnMut(usize, f64, &[f64]),
    ) -> Result<(), LvError> {
        if !system.sizes_match() || initial.len() != system.n() {
            return Err(LvError::Dimension);
        }
        if !initial.iter().all(|p| p.is_finite() && *p >= 0.0) {
            return Err(LvError::BadValue);
        }
        let steps = self.steps(system.n(), generations)?;
        let mut current = initial.to_vec();
        visit(0, if steps == 0 { generations } else { 0.0 }, &current);
        for step in 1..=steps {
            let t = if step == steps {
                generations
            } else {
                step as f64 * self.dt
            };
            let dt = t - (step - 1) as f64 * self.dt;
            current = system.step_rk4(&current, dt);
            if !current.iter().all(|p| p.is_finite()) {
                return Err(LvError::Diverged);
            }
            visit(step, t, &current);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::equilibrium::EquilibriumFinder;
    use crate::interaction_matrix::InteractionMatrix;

    #[test]
    fn test_single_species_converges() {
        let sys = LVSystem::new(
            vec![1.0],
            vec![100.0],
            InteractionMatrix::identity(1).unwrap(),
        )
        .unwrap();
        let ts = Timeseries::new(0.01);
        let final_pops = ts.final_populations(&sys, &[10.0], 50.0).unwrap();
        assert!((final_pops[0] - 100.0).abs() < 1.0);
    }

    #[test]
    fn test_simulate_length() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let ts = Timeseries::new(0.1);
        let points = ts.simulate(&sys, &[10.0, 10.0], 10.0).unwrap();
        // 10/0.1 = 100 steps + initial = 101 points
        assert_eq!(points.len(), 101);
    }

    #[test]
    fn test_sampled_timeseries() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let ts = Timeseries::new(0.01);
        let points = ts.simulate_sampled(&sys, &[10.0, 10.0], 10.0, 1.0).unwrap();
        // Should have ~11 points (0, 1, 2, ..., 10) plus final
        assert!(points.len() >= 10);
        assert!(points.len() <= 12);
    }

    #[test]
    fn test_converges_to_equilibrium() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let eq = EquilibriumFinder::find_coexistence(&sys);
        let ts = Timeseries::new(0.01);
        assert!(ts.converges(&sys, &[10.0, 10.0], 100.0, &eq.populations, 0.01));
    }

    #[test]
    fn test_two_species_timeseries_convergence() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let ts = Timeseries::new(0.01);
        let final_pops = ts.final_populations(&sys, &[10.0, 20.0], 100.0).unwrap();
        let expected = 100.0 / 1.5;
        assert!((final_pops[0] - expected).abs() < 1.0);
        assert!((final_pops[1] - expected).abs() < 1.0);
    }

    #[test]
    fn test_monotonic_approach_single_species() {
        let sys = LVSystem::new(
            vec![1.0],
            vec![100.0],
            InteractionMatrix::identity(1).unwrap(),
        )
        .unwrap();
        let ts = Timeseries::new(0.1);
        let points = ts.simulate(&sys, &[10.0], 20.0).unwrap();
        // Starting below K, should monotonically increase (for logistic growth)
        for i in 1..points.len() {
            assert!(points[i].populations[0] >= points[i - 1].populations[0] - 0.1);
        }
    }
}
