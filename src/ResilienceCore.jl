"""
    ResilienceCore

Resilience and stability metrics that dispatch on what a matrix *means*. The same numbers can be
the Jacobian of a flow at an equilibrium, the Jacobian of a map at a fixed point, a
density-independent projection matrix or generator, the period map of a seasonal model, or a
Markov kernel. Each metric has methods only for the objects on which it is defined, so asking
for, say, the growth rate of an equilibrium Jacobian is a `MethodError` rather than a number
without meaning. [`applicable_metrics`](@ref) lists what can be computed for an object.

Time semantics reuse `DiscreteTime` and `ContinuousTime` from StructuredPopulationCore, the
shared core of the ecorecipes projection-model packages.
"""
module ResilienceCore

using Dates: Dates, DateTime, @dateformat_str
using EcologicalInterfaces: EcologicalInterfaces
using LinearAlgebra: I, Diagonal, Symmetric, dot, eigen, eigmax, eigvals, inv, issuccess,
                     kron, lu, mul!, norm, opnorm,
                     svdvals, sylvester, tr
using Random: Random, AbstractRNG
using StructuredPopulationCore: AbstractTimeSemantics, ContinuousTime, DiscreteTime,
                                ContinuousDomain, DiscreteDomain,
                                ProductDomain, step_size, n_states, meshweights
import StructuredPopulationCore: elasticity, period, attenuation_envelope,
                                 first_step_amplification,
                                 first_step_attenuation, max_attenuation, upper_inertia,
                                 lower_inertia,
                                 case_attenuation, case_inertia, transient_summary

export AbstractTimeSemantics, ContinuousTime, DiscreteTime
export LinearisedDynamics, EquilibriumJacobian, ContinuousJacobian, DiscreteJacobian,
       ProjectionOperator,
       ProjectionMatrix, Generator, PeriodicOperator, MarkovKernel
export timesemantics, operator, monodromy, period
export growth_rate, resilience, isstable, reactivity, amplification_envelope,
       max_amplification, propagator
export attenuation_envelope, first_step_amplification, first_step_attenuation,
       max_attenuation,
       upper_inertia, lower_inertia, case_attenuation, case_inertia, transient_summary
export RecoveryDebtResult, RecoveryTrajectory, recovery_debt, resistance_index,
       recovery_rate, recovery_time
export pulse_covariance, median_reactivity, median_displacement, median_max_amplification,
       median_resilience
export sensitivity_matrix, press_sensitivity, total_sensitivity, stochastic_invariability,
       growth_sensitivity,
       elasticity
export stationary_distribution, mixing_time
export SignPattern, quasi_sign_stability, press_sign_determinacy
export applicable_metrics
export state, present_species, with_mortality, without_species, jacobian, richness,
       abundances, linearise
export mesh_weights, affine_equilibrium, periodic_generator
export PerturbationOptions, global_mortality_tolerance, local_mortality_tolerances,
       press_response, removal_responses,
       extinction_tolerance, global_press_response, local_press_responses
export jacobian_profile, stability_profile
export DERIVATION_LEDGER_SCHEMA, VALID_VERIFICATION_TIERS
export DerivationEvent, ModelLedger, derivation_events, derivation_ledger, record_event,
       merge_ledgers, total_error_bound, verification_summary, ledger_dict, ledger_markdown
export NaturalityStep, NaturalityCase, NaturalityReport, naturality_steps, check_naturality
export kronecker_spectrum, stratified_growth_rate, stratified_resilience
export tuljapurkar_growth_rate, furstenberg_kesten
export LumpingBound, lumping_matrices, coarsen_operator, kemeny_snell_defect,
       bauer_fike_bound, lumping_error
export VALID_COARSENING_METRICS, CoarseningBound, coarsening_bound, compose_bounds

include("operators.jl")
include("spectral.jl")
include("transient.jl")
include("recovery.jl")
include("median.jl")
include("press.jl")
include("markov.jl")
include("signs.jl")
include("applicable.jl")
include("community.jl")
include("linearise.jl")
include("profile.jl")
include("audit.jl")
include("naturality.jl")
include("lumping.jl")
include("surrogate.jl")
include("ecological_interfaces.jl")

end
