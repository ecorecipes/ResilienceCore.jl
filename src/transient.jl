# Transient metrics: reactivity, amplification, attenuation and inertia, on the operator
# standardised so that its asymptotic behaviour is neutral (equilibria as they are; projections
# relative to their growth).

default_norm(::EquilibriumJacobian) = 2   # Euclidean, as Neubert & Caswell (1997)
default_norm(::ProjectionOperator) = 1    # population size, as Stott et al. (2011)

# The matrix whose powers or exponential describe transients: J for an equilibrium; A/λ for a
# projection matrix; Q − s I for a generator.
base(op::EquilibriumJacobian) = op.J
base(op::ProjectionOperator{DiscreteTime}) = op.A ./ growth_rate(op)
base(op::ProjectionOperator{ContinuousTime}) = op.A - growth_rate(op) * I

function norm_weights(w, p)
    p == 1 && return w
    p == 2 && return sqrt.(w)
    p == Inf && return one.(w)
    return throw(ArgumentError("p must be 1, 2 or Inf, got $p"))
end

# `base` in coordinates where the weighted p-norm is the plain p-norm
function standardised(op::LinearisedDynamics, p)
    d = norm_weights(weights(op), p)
    all(==(first(d)), d) && return base(op)
    return Diagonal(d) * base(op) * Diagonal(1 ./ d)
end

# logarithmic norm μ_p(M), the initial growth rate of ‖exp(M t)‖_p
function lognorm(M, p)
    p == 2 && return eigmax(Symmetric((M + M') / 2))
    n = size(M, 1)
    p == 1 && return maximum(
        M[j, j] + sum(abs(M[i, j]) for i in 1:n if i != j; init = 0.0)
            for j in 1:n
    )
    p == Inf && return maximum(
        M[i, i] + sum(abs(M[i, j]) for j in 1:n if j != i; init = 0.0)
            for i in 1:n
    )
    return throw(ArgumentError("p must be 1, 2 or Inf, got $p"))
end

"""
    reactivity(op; p = 2 for equilibria, 1 for projections)

The largest initial rate at which a perturbation can grow, per unit time or per step:

- continuous time: the logarithmic norm `μ_p` of `J` (for p = 2, the largest eigenvalue of
  `(J + Jᵀ)/2`; Neubert & Caswell 1997), or of `Q − s I` for a generator;
- discrete time: `ln ‖J‖_p`, or `ln ‖A/λ‖_p` for a projection matrix (Stott et al. 2011 use
  the 1-norm, the total population, without the logarithm).

Positive means some perturbation grows at first (the system is *reactive*).
"""
function reactivity(op::LinearisedDynamics{ContinuousTime}; p = default_norm(op))
    return lognorm(standardised(op, p), p)
end
function reactivity(op::LinearisedDynamics{DiscreteTime}; p = default_norm(op))
    return log(opnorm(standardised(op, p), p))
end

"""
    propagator(op, t; p)

The standardised propagator: `exp(M t)` in continuous time, `Mᵗ` (integer `t`) in discrete time,
with `M` the operator relative to its asymptotic growth, in weighted coordinates.
"""
function propagator(op::LinearisedDynamics{ContinuousTime}, t::Real; p = default_norm(op))
    return exp(standardised(op, p) * t)
end
function propagator(op::LinearisedDynamics{DiscreteTime}, t::Integer; p = default_norm(op))
    return standardised(op, p)^t
end

"""
    amplification_envelope(op, t; p)

`‖propagator(op, t)‖_p`: the largest factor by which any perturbation is amplified at time `t`
(Neubert & Caswell 1997), relative to asymptotic growth for a projection.
"""
function amplification_envelope(op::LinearisedDynamics, t; p = default_norm(op))
    return opnorm(propagator(op, t; p = p), p)
end

# Spectral projector onto the dominant eigenspace of `M` (for projections: λ = 1 in discrete
# time or Re λ = 0 in continuous time; for equilibria: the slowest-decaying / fastest-growing
# eigenmode(s)). Handles simple, complex-conjugate, and higher-multiplicity dominant modes.
function dominant_projector(op::LinearisedDynamics, M::Matrix{Float64})
    F = eigen(M)
    vals = F.values
    dom_idx = if op isa ProjectionOperator
        s = maximum(real, vals)
        tol = 1.0e-10 * max(1.0, abs(s))
        findall(v -> abs(v - s) <= tol, vals)
    elseif op isa EquilibriumJacobian{ContinuousTime}
        s = maximum(real, vals)
        tol = 1.0e-10 * max(1.0, abs(s))
        findall(v -> abs(real(v) - s) <= tol, vals)
    else
        r = maximum(abs, vals)
        tol = 1.0e-10 * max(1.0, r)
        findall(v -> abs(abs(v) - r) <= tol, vals)
    end

    if length(dom_idx) == 1 && abs(imag(vals[dom_idx[1]])) <= 1.0e-12
        G = eigen(Matrix(M'))
        ir = dom_idx[1]
        il = argmin(abs.(G.values .- conj(vals[ir])))
        r = real.(F.vectors[:, ir])
        l = real.(G.vectors[:, il])
        P1 = r * l' ./ (l' * r)
        if op isa ProjectionOperator
            P1 .= ifelse.(abs.(P1) .< 1.0e-12, 0.0, P1)
        end
        return P1
    end

    V = F.vectors
    luV = lu(V; check = false)
    if issuccess(luV)
        Vinv = inv(luV)
        P1 = real.(V[:, dom_idx] * Vinv[dom_idx, :])
        if op isa ProjectionOperator
            P1 .= ifelse.(abs.(P1) .< 1.0e-12, 0.0, P1)
        end
        return P1
    end

    # Defective fallback
    G = eigen(Matrix(M'))
    r = real.(F.vectors[:, argmax(real.(F.values))])
    l = real.(G.vectors[:, argmax(real.(G.values))])
    return r * l' ./ (l' * r)
end

# the limit of the standardised propagator: 0 for a stable equilibrium, the projector onto the
# dominant mode for a projection
asymptote(op::EquilibriumJacobian, M) = zero(M)
asymptote(op::ProjectionOperator, M) = dominant_projector(op, Matrix{Float64}(M))

"""
    max_amplification(op; p, dt = 0.1, tmax = 1e4, settle = 1e-8)

`(Amax, tmax)`: the maximum of [`amplification_envelope`](@ref) and when it is reached, on a time
grid of step `dt` (continuous time) or over integer steps (discrete time). If the operator is
not reactive in the chosen norm, the envelope never exceeds its initial value of 1 and the
result is `(1.0, 0)`. Otherwise the scan stops when the propagator is within `settle` of its
limit (zero for an equilibrium; the dominant-mode projector for a projection, whose norm is the
asymptotic amplification) or at `tmax`.

The amplification of an unstable equilibrium is unbounded, so the result is `(Inf, Inf)`. The
same is returned if the propagator overflows during the scan.
"""
function max_amplification(
        op::LinearisedDynamics{ContinuousTime}; p = default_norm(op),
        dt::Real = 0.1,
        tmax::Real = 1.0e4, settle::Real = 1.0e-8
    )
    op isa EquilibriumJacobian && !isstable(op) && return (Inf, Inf)
    reactivity(op; p = p) ≤ 0 && return (1.0, 0.0)
    M = standardised(op, p)
    return scan(op, M, exp(M * dt), dt, floor(Int, tmax / dt), p, settle)
end
function max_amplification(
        op::LinearisedDynamics{DiscreteTime}; p = default_norm(op),
        tmax::Integer = 10^4,
        settle::Real = 1.0e-8
    )
    op isa EquilibriumJacobian && !isstable(op) && return (Inf, Inf)
    reactivity(op; p = p) ≤ 0 && return (1.0, 0)
    M = standardised(op, p)
    best, k = scan(op, M, M, 1, tmax, p, settle)
    return isfinite(best) ? (best, round(Int, k)) : (Inf, Inf)
end

function scan(op, M, step, dt, nmax, p, settle)
    limit = asymptote(op, M)
    lim_norm = opnorm(limit, p)
    Φ = Matrix(step)
    best, tbest = 1.0, 0.0
    converged = false
    for k in 1:nmax
        all(isfinite, Φ) || return (Inf, Inf)
        A = opnorm(Φ, p)
        A > best && ((best, tbest) = (A, k * dt))
        if opnorm(Φ - limit, p) < settle * max(1.0, lim_norm)
            converged = true
            break
        end
        op isa EquilibriumJacobian && A < 1 && tbest > 0 && break
        Φ = Φ * step
    end
    if converged && op isa ProjectionOperator && lim_norm > best
        best = lim_norm
    end
    return (best, round(tbest; digits = 10))
end

# --- Transient attenuation and inertia (Stott et al. 2011; continuous & discrete) ---

# Minimum factor by which `Φ` maps a unit-norm initial vector:
# - for a non-negative `ProjectionOperator` in the 1-norm, over the non-negative simplex Δ
#   (minimum column sum of `Φ`, exact per Stott et al. 2011);
# - for p = 2, the smallest singular value σ_min(Φ);
# - for p = 1 or Inf on general signed operators, 1 / ‖Φ⁻¹‖_p (0 if singular).
function _min_propagator_norm(op::LinearisedDynamics, Φ::AbstractMatrix, p)
    if op isa ProjectionOperator && p == 1
        return max(0.0, Float64(minimum(sum(Φ; dims = 1))))
    elseif p == 2
        return Float64(minimum(svdvals(Φ)))
    else
        F = lu(Matrix{Float64}(Φ); check = false)
        issuccess(F) || return 0.0
        invΦ = inv(F)
        all(isfinite, invΦ) || return 0.0
        ninv = opnorm(invΦ, p)
        return ninv > 0 ? 1.0 / ninv : 0.0
    end
end

"""
    attenuation_envelope(op::LinearisedDynamics, t; p = default_norm(op))

The lower transient envelope ``\\underline{\\rho}(t)`` at time `t >= 0`:

- for a [`ProjectionOperator`](@ref) with `p = 1` (default), the minimum column sum of
  `propagator(op, t; p = 1)`, equal to the smallest possible standardised population size
  over all non-negative initial distributions (Stott et al. 2011);
- for an [`EquilibriumJacobian`](@ref) with `p = 2` (default), the smallest singular value
  ``\\sigma_{\\min}(\\Phi(t))``, the minimum perturbation magnitude at time `t` over all
  unit-norm perturbations.
"""
function attenuation_envelope(
        op::LinearisedDynamics{ContinuousTime}, t::Real;
        p = default_norm(op)
    )
    t >= 0 || throw(ArgumentError("t must be non-negative, got $t"))
    t == 0 && return 1.0
    return _min_propagator_norm(op, propagator(op, t; p = p), p)
end

function attenuation_envelope(
        op::LinearisedDynamics{DiscreteTime}, t::Integer;
        p = default_norm(op)
    )
    t >= 0 || throw(ArgumentError("t must be non-negative, got $t"))
    t == 0 && return 1.0
    return _min_propagator_norm(op, propagator(op, t; p = p), p)
end

"""
    first_step_amplification(op::LinearisedDynamics; p = default_norm(op), t = 1.0)

Upper first-step transient bound ``\\overline{\\rho}_1``: `‖propagator(op, 1)‖_p` in discrete
time (equal to `exp(reactivity(op))`), or `amplification_envelope(op, t; p = p)` at unit horizon
`t = 1.0` in continuous time.
"""
function first_step_amplification(op::LinearisedDynamics{DiscreteTime}; p = default_norm(op))
    return opnorm(standardised(op, p), p)
end

function first_step_amplification(
        op::LinearisedDynamics{ContinuousTime}; t::Real = 1.0,
        p = default_norm(op)
    )
    return amplification_envelope(op, t; p = p)
end

"""
    first_step_attenuation(op::LinearisedDynamics; p = default_norm(op), t = 1.0)

First-step transient attenuation ``\\underline{\\rho}_1``: the worst-case initial dip at step 1
(`attenuation_envelope(op, 1; p = p)`) in discrete time, or at horizon `t = 1.0`
(`attenuation_envelope(op, t; p = p)`) in continuous time.
"""
function first_step_attenuation(op::LinearisedDynamics{DiscreteTime}; p = default_norm(op))
    return attenuation_envelope(op, 1; p = p)
end

function first_step_attenuation(
        op::LinearisedDynamics{ContinuousTime}; t::Real = 1.0,
        p = default_norm(op)
    )
    return attenuation_envelope(op, t; p = p)
end

"""
    upper_inertia(op::LinearisedDynamics; p = default_norm(op))

Asymptotic upper bound on transient inertia ``\\overline{\\rho}_\\infty``: the `p`-norm of the
dominant-mode spectral projector ``P_1``. For a [`ProjectionOperator`](@ref) with `p = 1` this
equals ``\\max_j v_j`` (Stott et al. 2011); for an [`EquilibriumJacobian`](@ref) with `p = 2`
it is the spectral condition number ``\\|P_1\\|_2 \\ge 1`` measuring non-normal amplification of
the slowest-decaying mode.
"""
function upper_inertia(op::LinearisedDynamics; p = default_norm(op))
    M = standardised(op, p)
    return opnorm(dominant_projector(op, Matrix{Float64}(M)), p)
end

"""
    lower_inertia(op::LinearisedDynamics; p = default_norm(op))

Asymptotic lower bound on transient inertia ``\\underline{\\rho}_\\infty``: the minimum
`p`-norm factor of the dominant-mode spectral projector ``P_1`` (over the non-negative simplex
for a [`ProjectionOperator`](@ref) with `p = 1`, where it equals ``\\min_j v_j``; over all unit
vectors for an [`EquilibriumJacobian`](@ref), where it is `0` whenever `rank(P_1) < n`).
"""
function lower_inertia(op::LinearisedDynamics; p = default_norm(op))
    M = standardised(op, p)
    P1 = dominant_projector(op, Matrix{Float64}(M))
    return max(0.0, _min_propagator_norm(op, P1, p))
end

function _scan_attenuation(op::LinearisedDynamics, M, step, dt, nmax, p, settle)
    limit = asymptote(op, M)
    lim_scale = max(1.0, opnorm(limit, p))
    lim_val = op isa ProjectionOperator ? max(0.0, _min_propagator_norm(op, limit, p)) : 0.0
    Φ = Matrix(step)
    best, tbest = 1.0, 0.0
    converged = false
    for k in 1:nmax
        all(isfinite, Φ) || break
        val = _min_propagator_norm(op, Φ, p)
        if val < best
            best = val
            tbest = k * dt
        end
        if opnorm(Φ - limit, p) < settle * lim_scale
            converged = true
            break
        end
        if op isa EquilibriumJacobian && !isstable(op) && val > max(1.0, best) / settle
            break
        end
        Φ = Φ * step
    end
    if converged && lim_val < best
        best = lim_val
    end
    return max(0.0, best), round(tbest; digits = 10)
end

"""
    max_attenuation(op::LinearisedDynamics; p = default_norm(op),
                    dt = 0.1, tmax = 1e4, settle = 1e-8, return_time = false)

Maximum transient attenuation ``\\underline{\\rho}_{\\max}``: the minimum of
[`attenuation_envelope`](@ref) over ``t \\ge 0`` (discrete integer steps or continuous grid
with step `dt`).

Returns a scalar `Float64` by default, or `(value, t_min)` when `return_time = true`.
For any [`ProjectionOperator`](@ref) with `p = 1`, satisfies
``0 \\le \\underline{\\rho}_{\\max} \\le \\underline{\\rho}_1 \\le 1`` and
``\\underline{\\rho}_{\\max} \\le \\underline{\\rho}_\\infty``.
"""
function max_attenuation(
        op::LinearisedDynamics{DiscreteTime}; p = default_norm(op),
        tmax::Integer = 10^4, settle::Real = 1.0e-8,
        return_time::Bool = false
    )
    tmax >= 1 || throw(ArgumentError("tmax must be at least 1, got $tmax"))
    M = standardised(op, p)
    best, tbest = _scan_attenuation(op, M, M, 1, tmax, p, settle)
    return return_time ? (best, round(Int, tbest)) : best
end

function max_attenuation(
        op::LinearisedDynamics{ContinuousTime}; p = default_norm(op),
        dt::Real = 0.1, tmax::Real = 1.0e4, settle::Real = 1.0e-8,
        return_time::Bool = false
    )
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    tmax > 0 || throw(ArgumentError("tmax must be positive, got $tmax"))
    M = standardised(op, p)
    nmax = max(1, floor(Int, tmax / dt))
    best, tbest = _scan_attenuation(op, M, exp(M * dt), dt, nmax, p, settle)
    return return_time ? (best, tbest) : best
end

function _weighted_initial(op::LinearisedDynamics, x0::AbstractVector, p)
    n = size(operator(op), 1)
    length(x0) == n ||
        throw(DimensionMismatch("initial vector has $(length(x0)) entries for a $n × $n operator"))
    y0 = norm_weights(weights(op), p) .* Float64.(x0)
    ny = norm(y0, p)
    ny > 0 || throw(ArgumentError("initial vector must have positive norm"))
    return y0 ./ ny
end

"""
    case_inertia(op::LinearisedDynamics, x0::AbstractVector; p = default_norm(op))

Case-specific asymptotic transient inertia ``\\rho_\\infty(x_0)`` for an initial state or
perturbation `x0`: ``\\|P_1 \\hat{x}_0\\|_p``, where ``P_1`` is the dominant-mode spectral
projector in weighted coordinates.

Satisfies ``\\underline{\\rho}_\\infty \\le \\rho_\\infty(x_0) \\le \\overline{\\rho}_\\infty``.
"""
function case_inertia(op::LinearisedDynamics, x0::AbstractVector; p = default_norm(op))
    y0 = _weighted_initial(op, x0, p)
    M = standardised(op, p)
    P1 = dominant_projector(op, Matrix{Float64}(M))
    return norm(P1 * y0, p)
end

function _scan_case_attenuation(op::LinearisedDynamics, M, step, y0, dt, nmax, p, settle)
    limit = asymptote(op, M)
    y_lim = limit * y0
    lim_val = norm(y_lim, p)
    lim_scale = max(1.0, lim_val)
    y = copy(y0)
    best, tbest = 1.0, 0.0
    converged = false
    for k in 1:nmax
        y = step * y
        all(isfinite, y) || break
        val = norm(y, p)
        if val < best
            best = val
            tbest = k * dt
        end
        if norm(y - y_lim, p) < settle * lim_scale
            converged = true
            break
        end
        if op isa EquilibriumJacobian && !isstable(op) && val > max(1.0, best) / settle
            break
        end
    end
    if converged && lim_val < best
        best = lim_val
    end
    return max(0.0, best), round(tbest; digits = 10)
end

"""
    case_attenuation(op::LinearisedDynamics, x0::AbstractVector;
                     p = default_norm(op), dt = 0.1, tmax = 1e4,
                     settle = 1e-8, return_time = false)

Case-specific maximum transient attenuation for an initial vector `x0`: the smallest
normalised magnitude ``\\min_{t \\ge 0} \\|\\Phi(t) \\hat{x}_0\\|_p`` along the trajectory.

Returns a scalar `Float64` by default, or `(value, t_min)` when `return_time = true`.
"""
function case_attenuation(
        op::LinearisedDynamics{DiscreteTime}, x0::AbstractVector;
        p = default_norm(op), tmax::Integer = 10^4,
        settle::Real = 1.0e-8, return_time::Bool = false
    )
    tmax >= 1 || throw(ArgumentError("tmax must be at least 1, got $tmax"))
    y0 = _weighted_initial(op, x0, p)
    M = standardised(op, p)
    best, tbest = _scan_case_attenuation(op, M, M, y0, 1, tmax, p, settle)
    return return_time ? (best, round(Int, tbest)) : best
end

function case_attenuation(
        op::LinearisedDynamics{ContinuousTime}, x0::AbstractVector;
        p = default_norm(op), dt::Real = 0.1, tmax::Real = 1.0e4,
        settle::Real = 1.0e-8, return_time::Bool = false
    )
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    tmax > 0 || throw(ArgumentError("tmax must be positive, got $tmax"))
    y0 = _weighted_initial(op, x0, p)
    M = standardised(op, p)
    nmax = max(1, floor(Int, tmax / dt))
    best, tbest = _scan_case_attenuation(op, M, exp(M * dt), y0, dt, nmax, p, settle)
    return return_time ? (best, tbest) : best
end

"""
    transient_summary(op::LinearisedDynamics, x0 = nothing;
                      p = default_norm(op), kwargs...)

Summarise transient amplification, attenuation, and inertia metrics for `op` as a
`NamedTuple` with fields `first_step_amplification`, `max_amplification`,
`max_amplification_time`, `first_step_attenuation`, `max_attenuation`,
`max_attenuation_time`, `upper_inertia`, and `lower_inertia` (plus `case_attenuation`,
`case_attenuation_time`, and `case_inertia` when `x0` is provided).
"""
function transient_summary(
        op::LinearisedDynamics,
        x0::Union{AbstractVector, Nothing} = nothing;
        p = default_norm(op), kwargs...
    )
    amp_max, amp_t = max_amplification(op; p = p, kwargs...)
    att_max, att_t = max_attenuation(op; p = p, return_time = true, kwargs...)
    base_nt = (
        first_step_amplification = first_step_amplification(op; p = p),
        max_amplification = amp_max,
        max_amplification_time = amp_t,
        first_step_attenuation = first_step_attenuation(op; p = p),
        max_attenuation = att_max,
        max_attenuation_time = att_t,
        upper_inertia = upper_inertia(op; p = p),
        lower_inertia = lower_inertia(op; p = p),
    )
    x0 === nothing && return base_nt
    c_att, c_t = case_attenuation(op, x0; p = p, return_time = true, kwargs...)
    c_in = case_inertia(op, x0; p = p)
    return merge(
        base_nt,
        (
            case_attenuation = c_att,
            case_attenuation_time = c_t,
            case_inertia = c_in,
        )
    )
end

# --- Non-normality, optimal transient perturbation directions, and Kreiss constant ---

function _orient_unit(v::AbstractVector{<:Real})
    u = Float64.(collect(v))
    nv = norm(u)
    nv > 0.0 || return u
    u ./= nv
    idx = argmax(abs.(u))
    u[idx] < 0.0 && (u .= -u)
    return u
end

function _unstandardise_direction(op::LinearisedDynamics, v::AbstractVector{<:Real}, p)
    d = norm_weights(weights(op), p)
    x = Float64.(v) ./ d
    return _orient_unit(x)
end

"""
    henrici_departure(M::AbstractMatrix; normalized = false)
    henrici_departure(op::LinearisedDynamics; p = default_norm(op), normalized = false)

Henrici's departure from normality (Trefethen & Embree 2005):

```math
d_F(M) = \\sqrt{\\max\\!\\left(0, \\|M\\|_F^2 - \\sum_{i=1}^n |\\lambda_i(M)|^2\\right)}.
```

Equals `0.0` if and only if `M` is normal (`M'M = MM'`). When `normalized = true`, returns
``d_F(M) / \\|M\\|_F`` in `[0, 1]` (or `0.0` when `M == 0`). For a [`LinearisedDynamics`](@ref)
operator, evaluates on `standardised(op, p)`.
"""
function henrici_departure(M::AbstractMatrix{<:Real}; normalized::Bool = false)
    checksquare(M, "M")
    Mf = Matrix{Float64}(M)
    frob2 = sum(abs2, Mf)
    frob2 == 0.0 && return 0.0
    eig2 = sum(abs2, eigvals(Mf))
    df = sqrt(max(0.0, frob2 - eig2))
    return normalized ? df / sqrt(frob2) : df
end

function henrici_departure(
        op::LinearisedDynamics; p = default_norm(op), normalized::Bool = false
    )
    return henrici_departure(standardised(op, p); normalized = normalized)
end

"""
    optimal_reactivity_direction(op::LinearisedDynamics; p = default_norm(op))
        -> (value, direction)

Compute both [`reactivity`](@ref) and a unit-norm initial perturbation `direction` (in the
original state coordinates of `op`) that achieves the maximal initial amplification rate.

- For continuous time with `p = 2`, `direction` is obtained from the dominant eigenvector of
  the Hermitian part ``(M + M^\\top)/2`` (Neubert & Caswell 1997).
- For discrete time with `p = 2`, `direction` is obtained from the leading right singular
  vector of `M`.
- For `p = 1` or `p = Inf`, returns an extremal coordinate/sign vector achieving the matrix
  norm or logarithmic norm.
"""
function optimal_reactivity_direction(
        op::LinearisedDynamics{ContinuousTime}; p = default_norm(op)
    )
    M = standardised(op, p)
    n = size(M, 1)
    if p == 2
        F = eigen(Symmetric(0.5 .* (M .+ M')))
        idx = argmax(F.values)
        val = Float64(F.values[idx])
        dir = _unstandardise_direction(op, F.vectors[:, idx], p)
        return (value = val, direction = dir)
    elseif p == 1
        scores = [
            M[j, j] + sum(abs(M[i, j]) for i in 1:n if i != j; init = 0.0)
                for j in 1:n
        ]
        jstar = argmax(scores)
        e = zeros(Float64, n)
        e[jstar] = 1.0
        return (value = Float64(scores[jstar]), direction = _unstandardise_direction(op, e, p))
    elseif p == Inf
        scores = [
            M[i, i] + sum(abs(M[i, j]) for j in 1:n if j != i; init = 0.0)
                for i in 1:n
        ]
        istar = argmax(scores)
        v = [j == istar ? 1.0 : (M[istar, j] >= 0.0 ? 1.0 : -1.0) for j in 1:n]
        return (value = Float64(scores[istar]), direction = _unstandardise_direction(op, v, p))
    else
        throw(ArgumentError("p must be 1, 2 or Inf, got $p"))
    end
end

function optimal_reactivity_direction(
        op::LinearisedDynamics{DiscreteTime}; p = default_norm(op)
    )
    M = standardised(op, p)
    n = size(M, 1)
    if p == 2
        F = svd(M)
        val = log(Float64(F.S[1]))
        dir = _unstandardise_direction(op, F.V[:, 1], p)
        return (value = val, direction = dir)
    elseif p == 1
        col_norms = [sum(abs, view(M, :, j)) for j in 1:n]
        jstar = argmax(col_norms)
        e = zeros(Float64, n)
        e[jstar] = 1.0
        return (value = log(Float64(col_norms[jstar])), direction = _unstandardise_direction(op, e, p))
    elseif p == Inf
        row_norms = [sum(abs, view(M, i, :)) for i in 1:n]
        istar = argmax(row_norms)
        v = [M[istar, j] >= 0.0 ? 1.0 : -1.0 for j in 1:n]
        return (value = log(Float64(row_norms[istar])), direction = _unstandardise_direction(op, v, p))
    else
        throw(ArgumentError("p must be 1, 2 or Inf, got $p"))
    end
end

"""
    optimal_amplification_direction(op::LinearisedDynamics, t; p = default_norm(op))
        -> (value, direction, response)
    optimal_amplification_direction(op::LinearisedDynamics; p = default_norm(op), kwargs...)
        -> (value, time, direction, response)

Compute the optimal unit initial perturbation `direction` (in original state coordinates)
and normalised response `response` that achieve [`amplification_envelope`](@ref)`(op, t; p)`
at horizon `t` (via leading singular vectors of `propagator(op, t; p)` for `p = 2`, or
extremal column/row directions for `p = 1, Inf`).

When `t` is omitted, evaluates at the peak time returned by [`max_amplification`](@ref).
"""
function optimal_amplification_direction(
        op::LinearisedDynamics, t; p = default_norm(op)
    )
    Φ = propagator(op, t; p = p)
    n = size(Φ, 1)
    if p == 2
        F = svd(Φ)
        val = Float64(F.S[1])
        v = _unstandardise_direction(op, F.V[:, 1], p)
        u = _unstandardise_direction(op, F.U[:, 1], p)
        return (value = val, direction = v, response = u)
    elseif p == 1
        col_norms = [sum(abs, view(Φ, :, j)) for j in 1:n]
        jstar = argmax(col_norms)
        e = zeros(Float64, n)
        e[jstar] = 1.0
        resp = _unstandardise_direction(op, Φ[:, jstar], p)
        return (value = Float64(col_norms[jstar]), direction = _unstandardise_direction(op, e, p), response = resp)
    elseif p == Inf
        row_norms = [sum(abs, view(Φ, i, :)) for i in 1:n]
        istar = argmax(row_norms)
        v_std = [Φ[istar, j] >= 0.0 ? 1.0 : -1.0 for j in 1:n]
        resp = _unstandardise_direction(op, Φ * v_std, p)
        return (value = Float64(row_norms[istar]), direction = _unstandardise_direction(op, v_std, p), response = resp)
    else
        throw(ArgumentError("p must be 1, 2 or Inf, got $p"))
    end
end

function optimal_amplification_direction(
        op::LinearisedDynamics{ContinuousTime}; p = default_norm(op), kwargs...
    )
    val, tmax = max_amplification(op; p = p, kwargs...)
    if !isfinite(val)
        n = size(operator(op), 1)
        return (value = Inf, time = Inf, direction = fill(NaN, n), response = fill(NaN, n))
    end
    res = optimal_amplification_direction(op, tmax; p = p)
    return (value = res.value, time = tmax, direction = res.direction, response = res.response)
end

function optimal_amplification_direction(
        op::LinearisedDynamics{DiscreteTime}; p = default_norm(op), kwargs...
    )
    val, tmax = max_amplification(op; p = p, kwargs...)
    if !isfinite(val)
        n = size(operator(op), 1)
        return (value = Inf, time = Inf, direction = fill(NaN, n), response = fill(NaN, n))
    end
    res = optimal_amplification_direction(op, Int(tmax); p = p)
    return (value = res.value, time = Int(tmax), direction = res.direction, response = res.response)
end

"""
    kreiss_constant(op::LinearisedDynamics; n_omega = 120, n_r = 40)
        -> (value, z_opt, lower_bound_amplification)

Compute a numerical lower-bound estimate of the Euclidean Kreiss constant ``\\mathcal{K}(M)``
of `M = standardised(op, 2)` (Trefethen & Embree 2005):

- Continuous time (stable `M`):
  ``\\mathcal{K}(M) = \\sup_{\\operatorname{Re}(z) > 0} \\operatorname{Re}(z)\\,\\|(zI - M)^{-1}\\|_2``.
- Discrete time (stable `M`):
  ``\\mathcal{K}(M) = \\sup_{|z| > 1} (|z| - 1)\\,\\|(zI - M)^{-1}\\|_2``.

By the Kreiss Matrix Theorem, ``\\mathcal{K}(M) \\le \\sup_{t \\ge 0} \\|\\Phi(t)\\|_2``
(so `lower_bound_amplification == value`) and ``\\mathcal{K}(M) = 1`` for any normal matrix.
Returns `value = Inf` for unstable equilibria.
"""
function kreiss_constant(
        op::LinearisedDynamics{ContinuousTime};
        n_omega::Integer = 120, n_r::Integer = 40
    )
    op isa EquilibriumJacobian && !isstable(op) &&
        return (value = Inf, z_opt = ComplexF64(NaN, NaN), lower_bound_amplification = Inf)
    M = standardised(op, 2)
    n = size(M, 1)
    scale = max(opnorm(M, 2), 1.0)
    ev = eigvals(M)
    xs = [scale * 10.0^e for e in range(-4.0, 2.0; length = max(8, Int(n_r)))]
    wmax = max(2.0 * scale, 2.0 * maximum(abs ∘ imag, ev; init = 0.0))
    omegas_base = collect(range(-wmax, wmax; length = max(16, Int(n_omega))))
    omegas = sort!(unique(vcat(omegas_base, 0.0, imag.(ev))))

    In = Matrix{ComplexF64}(I, n, n)
    Mc = Matrix{ComplexF64}(M)
    best_val = 1.0
    best_z = ComplexF64(Inf, 0.0)
    for x in xs
        for ω in omegas
            z = ComplexF64(x, ω)
            smin = minimum(svdvals(z .* In .- Mc))
            val = smin > 0.0 ? x / smin : Inf
            if val > best_val
                best_val = val
                best_z = z
            end
        end
    end
    # Coordinate-refinement polish around best_z
    if isfinite(best_val) && isfinite(real(best_z))
        dx = max(0.25 * real(best_z), 1.0e-5 * scale)
        dw = max(0.25 * max(abs(imag(best_z)), scale / n_omega), 1.0e-5 * scale)
        cx, cw = real(best_z), imag(best_z)
        for _ in 1:18
            improved = false
            for (sx, sw) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
                nx = cx + sx * dx
                nx > 0.0 || continue
                nw = cw + sw * dw
                z = ComplexF64(nx, nw)
                smin = minimum(svdvals(z .* In .- Mc))
                val = smin > 0.0 ? nx / smin : Inf
                if val > best_val
                    best_val = val
                    best_z = z
                    cx, cw = nx, nw
                    improved = true
                end
            end
            if !improved
                dx *= 0.5
                dw *= 0.5
            end
        end
    end
    return (value = best_val, z_opt = best_z, lower_bound_amplification = best_val)
end

function kreiss_constant(
        op::LinearisedDynamics{DiscreteTime};
        n_omega::Integer = 120, n_r::Integer = 40
    )
    op isa EquilibriumJacobian && !isstable(op) &&
        return (value = Inf, z_opt = ComplexF64(NaN, NaN), lower_bound_amplification = Inf)
    M = standardised(op, 2)
    n = size(M, 1)
    ev = eigvals(M)
    dr_grid = [10.0^e for e in range(-4.0, 1.5; length = max(8, Int(n_r)))]
    thetas_base = collect(range(0.0, 2.0 * Float64(pi); length = max(16, Int(n_omega)) + 1))[1:(end - 1)]
    thetas = sort!(unique(vcat(thetas_base, angle.(ev))))

    In = Matrix{ComplexF64}(I, n, n)
    Mc = Matrix{ComplexF64}(M)
    best_val = 1.0
    best_z = ComplexF64(Inf, 0.0)
    best_dr = Inf
    best_th = 0.0
    for dr in dr_grid
        r = 1.0 + dr
        for θ in thetas
            z = r * cis(θ)
            smin = minimum(svdvals(z .* In .- Mc))
            val = smin > 0.0 ? dr / smin : Inf
            if val > best_val
                best_val = val
                best_z = z
                best_dr = dr
                best_th = θ
            end
        end
    end
    if isfinite(best_val) && isfinite(best_dr)
        ddr = max(0.25 * best_dr, 1.0e-5)
        dth = Float64(pi) / max(16, Int(n_omega))
        for _ in 1:18
            improved = false
            for (sr, st) in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
                ndr = best_dr + sr * ddr
                ndr > 0.0 || continue
                nth = best_th + st * dth
                z = (1.0 + ndr) * cis(nth)
                smin = minimum(svdvals(z .* In .- Mc))
                val = smin > 0.0 ? ndr / smin : Inf
                if val > best_val
                    best_val = val
                    best_z = z
                    best_dr = ndr
                    best_th = nth
                    improved = true
                end
            end
            if !improved
                ddr *= 0.5
                dth *= 0.5
            end
        end
    end
    return (value = best_val, z_opt = best_z, lower_bound_amplification = best_val)
end
