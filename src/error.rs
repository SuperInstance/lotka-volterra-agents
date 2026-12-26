/// Largest number of species.
pub const MAX_SPECIES: usize = 256;
/// Most values (species times time points) one simulation call will compute.
pub const MAX_VALUES: usize = 10_000_000;

/// Why a call was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LvError {
    /// Vectors and matrices do not have matching sizes.
    Dimension,
    /// A value is not finite, or is negative where it cannot be.
    BadValue,
    /// More than [`MAX_SPECIES`] species or [`MAX_VALUES`] values.
    TooLarge,
    /// The integration left the finite, non-negative range: use a smaller step.
    Diverged,
    /// There is no verified positive equilibrium to perturb.
    NoCoexistence,
}

impl std::fmt::Display for LvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LvError::Dimension => "sizes do not match",
            LvError::BadValue => "value is not finite or is out of range",
            LvError::TooLarge => "too many species or time steps",
            LvError::Diverged => "integration diverged; use a smaller step",
            LvError::NoCoexistence => "no positive coexistence equilibrium",
        })
    }
}

impl std::error::Error for LvError {}
