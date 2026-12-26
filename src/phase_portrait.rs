//! Phase portrait computation for LV systems.

use crate::error::{LvError, MAX_VALUES};
use crate::lv_system::LVSystem;
use crate::timeseries::Timeseries;

/// A phase portrait: multiple trajectories in state space.
#[derive(Clone, Debug)]
pub struct PhasePortrait {
    /// The trajectories (each is a list of state-space points).
    pub trajectories: Vec<Vec<Vec<f64>>>,
    /// The corresponding times for each trajectory.
    pub times: Vec<Vec<f64>>,
}

impl PhasePortrait {
    /// A grid of starting points for 2 species, a fixed scatter of
    /// `grid_points_per_axis` squared points otherwise, all below `max_pop`.
    pub fn from_grid(
        system: &LVSystem,
        grid_points_per_axis: usize,
        max_pop: f64,
        generations: f64,
        dt: f64,
    ) -> Result<Self, LvError> {
        let n = system.n();
        let count = grid_points_per_axis.saturating_mul(grid_points_per_axis);
        Self::check_size(system, count, generations, dt)?;
        let initial: Vec<Vec<f64>> = (0..count)
            .map(|idx| {
                (0..n)
                    .map(|dim| {
                        let fraction = if n == 2 {
                            let step = if dim == 0 {
                                idx / grid_points_per_axis
                            } else {
                                idx % grid_points_per_axis
                            };
                            (step as f64 + 0.5) / grid_points_per_axis as f64
                        } else {
                            let spot = (idx * 7 + dim * 13) % (count * n);
                            (spot as f64 + 0.5) / (count * n) as f64
                        };
                        max_pop * fraction
                    })
                    .collect()
            })
            .collect();
        Self::from_initial_conditions(system, &initial, generations, dt)
    }

    pub fn from_initial_conditions(
        system: &LVSystem,
        initial_conditions: &[Vec<f64>],
        generations: f64,
        dt: f64,
    ) -> Result<Self, LvError> {
        Self::check_size(system, initial_conditions.len(), generations, dt)?;
        let ts = Timeseries::new(dt);
        let mut trajectories = Vec::new();
        let mut times = Vec::new();
        for initial in initial_conditions {
            let points = ts.simulate(system, initial, generations)?;
            times.push(points.iter().map(|p| p.t).collect());
            trajectories.push(points.into_iter().map(|p| p.populations).collect());
        }
        Ok(PhasePortrait {
            trajectories,
            times,
        })
    }

    fn check_size(
        system: &LVSystem,
        count: usize,
        generations: f64,
        dt: f64,
    ) -> Result<(), LvError> {
        let steps = Timeseries::new(dt).steps(system.n(), generations)?;
        let values = count
            .checked_mul(steps + 1)
            .and_then(|v| v.checked_mul(system.n().max(1)));
        match values {
            Some(v) if v <= MAX_VALUES => Ok(()),
            _ => Err(LvError::TooLarge),
        }
    }

    /// Get the final points of all trajectories.
    pub fn endpoints(&self) -> Vec<Vec<f64>> {
        self.trajectories
            .iter()
            .map(|traj| traj.last().cloned().unwrap_or_default())
            .collect()
    }

    /// Get the number of trajectories.
    pub fn num_trajectories(&self) -> usize {
        self.trajectories.len()
    }

    /// Whether all trajectories end within `tolerance` of the first. `false`
    /// with fewer than two trajectories, as nothing was compared.
    pub fn all_converge(&self, tolerance: f64) -> bool {
        let ends = self.endpoints();
        let Some((first, rest)) = ends.split_first() else {
            return false;
        };
        !rest.is_empty()
            && rest.iter().all(|end| {
                end.len() == first.len()
                    && first
                        .iter()
                        .zip(end)
                        .all(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0) <= tolerance)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interaction_matrix::InteractionMatrix;

    #[test]
    fn test_phase_portrait_grid() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let portrait = PhasePortrait::from_grid(&sys, 3, 100.0, 20.0, 0.1).unwrap();
        // 3x3 grid = 9 trajectories
        assert_eq!(portrait.num_trajectories(), 9);
    }

    #[test]
    fn test_phase_portrait_convergence() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let portrait = PhasePortrait::from_grid(&sys, 3, 100.0, 100.0, 0.01).unwrap();
        // All should converge to the same equilibrium
        assert!(portrait.all_converge(1.0));
    }

    #[test]
    fn test_phase_portrait_from_initial_conditions() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let ics = vec![
            vec![10.0, 10.0],
            vec![50.0, 50.0],
            vec![90.0, 90.0],
        ];
        let portrait = PhasePortrait::from_initial_conditions(&sys, &ics, 50.0, 0.01).unwrap();
        assert_eq!(portrait.num_trajectories(), 3);
    }

    #[test]
    fn test_endpoints() {
        let sys = LVSystem::two_species(1.0, 1.0, 100.0, 100.0, 0.5, 0.5);
        let ics = vec![vec![10.0, 20.0]];
        let portrait = PhasePortrait::from_initial_conditions(&sys, &ics, 100.0, 0.01).unwrap();
        let endpoints = portrait.endpoints();
        assert_eq!(endpoints.len(), 1);
        let expected = 100.0 / 1.5;
        assert!((endpoints[0][0] - expected).abs() < 1.0);
    }

    #[test]
    fn test_3d_phase_portrait() {
        let interactions = InteractionMatrix::from_2d(&[
            vec![1.0, 0.2, 0.1],
            vec![0.1, 1.0, 0.2],
            vec![0.2, 0.1, 1.0],
        ]).unwrap();
        let sys = LVSystem::new(
            vec![1.0, 1.0, 1.0],
            vec![100.0, 100.0, 100.0],
            interactions,
        ).unwrap();
        let portrait = PhasePortrait::from_grid(&sys, 2, 100.0, 50.0, 0.1).unwrap();
        assert!(portrait.num_trajectories() > 0);
    }
}
