//! # lotka-volterra-agents
//!
//! Generalized Lotka-Volterra dynamics for multi-agent strategy ecology.
//!
//! This crate provides tools for modeling competitive dynamics between N agent
//! populations using the Lotka-Volterra competition equations. It supports
//! interaction matrix construction, equilibrium finding, stability analysis,
//! perturbation testing, timeseries simulation, and phase portrait computation.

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
