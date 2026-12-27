//! # lotka-volterra-agents
//!
//! Generalized Lotka-Volterra dynamics for multi-agent strategy ecology.
//!
//! This crate provides tools for modeling competitive dynamics between N agent
//! populations using the Lotka-Volterra competition equations. It supports
//! interaction matrix construction, equilibrium finding, stability analysis,
//! perturbation testing, timeseries simulation, and phase portrait computation.
//!
//! # Example
//!
//! ```
//! //! Basic example for `lotka-volterra-agents`, from the README quick-start (verified as a doctest where the crate includes it).
//! #![allow(unused_variables, unused_mut)]
//!
//! use lotka_volterra_agents::*;
//!
//! fn main() -> Result<(), LvError> {
//!     // Create a 2-species competitive system
//!     let system = LVSystem::two_species(
//!         1.0, 1.0, // growth rates
//!         100.0, 100.0, // carrying capacities
//!         0.5, 0.5, // competition coefficients (α_12, α_21)
//!     );
//!
//!     // Find the coexistence equilibrium
//!     let eq = EquilibriumFinder::find_coexistence(&system);
//!     assert!(eq.feasible);
//!     // N* = K / (1 + α) = 100 / 1.5 ≈ 66.67
//!     assert!((eq.populations[0] - 100.0 / 1.5).abs() < 1e-6);
//!
//!     // Analyze stability
//!     let stability = StabilityAnalyzer::analyze(&system);
//!     assert!(stability.is_stable);
//!
//!     // Simulate dynamics
//!     let ts = Timeseries::new(0.01);
//!     let final_pops = ts.final_populations(&system, &[10.0, 20.0], 100.0)?;
//!     assert!((final_pops[0] - 100.0 / 1.5).abs() < 1.0);
//!
//!     // Test resilience
//!     let perturbation = PerturbationTest::new(0.1);
//!     let result = perturbation.run(&system)?;
//!     assert!(result.recovered_successfully);
//!
//!     // Phase portrait
//!     let portrait = PhasePortrait::from_grid(&system, 5, 100.0, 50.0, 0.01)?;
//!     assert!(portrait.all_converge(1.0));
//!     println!("lotka-volterra-agents basic example ok");
//!     Ok(())
//! }
//! ```
//!

mod eigen;
mod equilibrium;
mod error;
mod interaction_matrix;
mod lv_system;
mod perturbation;
mod phase_portrait;
mod stability;
mod timeseries;

pub use equilibrium::{EquilibriumFinder, EquilibriumResult};
pub use error::{LvError, MAX_SPECIES, MAX_VALUES};
pub use interaction_matrix::InteractionMatrix;
pub use lv_system::LVSystem;
pub use perturbation::{PerturbationResult, PerturbationTest};
pub use phase_portrait::PhasePortrait;
pub use stability::{StabilityAnalyzer, StabilityReport};
pub use timeseries::{Timeseries, TimeseriesPoint};

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
