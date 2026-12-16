# Recovery debt and trajectory-based resilience metrics following Moreno-Mateos et al. (2017)
# and Hillebrand & Kunze (2020).

"""
    RecoveryDebtResult{T<:Real}

Summary of integrated functional or abundance loss during post-disturbance recovery
(Moreno-Mateos et al. 2017).

# Fields
- `absolute`: Integrated (or summed, for discrete series) deficit over the recovery horizon
- `mean`: Mean deficit per unit time (or per discrete step), `absolute / duration`
- `fractional`: Fractional recovery debt, `absolute` divided by the integrated baseline
- `duration`: Total recovery horizon length (`t[end] - t[1]`, or `length(y)` for discrete)
- `method`: Quadrature rule used (`:trapezoidal`, `:simpson`, or `:discrete`)
"""
struct RecoveryDebtResult{T <: Real}
    absolute::T
    mean::T
    fractional::T
    duration::T
    method::Symbol
end

"""
    RecoveryTrajectory(t::AbstractVector, y::AbstractVector, baseline)
    RecoveryTrajectory(y::AbstractVector, baseline)

Typed wrapper for a post-disturbance recovery trajectory `y` (optionally with
strictly increasing timestamps `t`) and baseline/control reference `baseline`
(scalar constant, matching vector, or callable `t -> baseline(t)`).

Supports [`recovery_debt`](@ref), [`resistance_index`](@ref),
[`recovery_rate`](@ref), [`recovery_time`](@ref), and
`EcologicalInterfaces.evaluate_resilience(RecoveryDebtResilience(...), traj)`.
"""
struct RecoveryTrajectory{T, Y <: AbstractVector{<:Real}, R}
    t::T
    y::Y
    baseline::R
    function RecoveryTrajectory(
            t::AbstractVector{<:Real}, y::AbstractVector{<:Real},
            baseline
        )
        _validate_time_series(t, y)
        return new{typeof(t), typeof(y), typeof(baseline)}(t, y, baseline)
    end
    function RecoveryTrajectory(y::AbstractVector{<:Real}, baseline)
        isempty(y) && throw(ArgumentError("trajectory must be non-empty"))
        return new{Nothing, typeof(y), typeof(baseline)}(nothing, y, baseline)
    end
end

function recovery_debt(traj::RecoveryTrajectory{Nothing}; clamp_deficit::Bool = true)
    return recovery_debt(traj.y, traj.baseline; clamp_deficit = clamp_deficit)
end

function recovery_debt(
        traj::RecoveryTrajectory; method::Symbol = :trapezoidal,
        clamp_deficit::Bool = true
    )
    return recovery_debt(
        traj.t, traj.y, traj.baseline; method = method,
        clamp_deficit = clamp_deficit
    )
end

function resistance_index(
        traj::RecoveryTrajectory; method::Symbol = :ratio,
        at::Symbol = :minimum
    )
    return resistance_index(traj.y, traj.baseline; method = method, at = at)
end

function recovery_rate(
        traj::RecoveryTrajectory{Nothing}; method::Symbol = :exponential,
        tol::Real = 1.0e-12
    )
    return recovery_rate(traj.y, traj.baseline; method = method, tol = tol)
end

function recovery_rate(
        traj::RecoveryTrajectory; method::Symbol = :exponential,
        tol::Real = 1.0e-12
    )
    return recovery_rate(traj.t, traj.y, traj.baseline; method = method, tol = tol)
end

function recovery_time(
        traj::RecoveryTrajectory{Nothing}; tol::Real = 0.05,
        sustained::Bool = false
    )
    return recovery_time(traj.y, traj.baseline; tol = tol, sustained = sustained)
end

function recovery_time(traj::RecoveryTrajectory; tol::Real = 0.05, sustained::Bool = false)
    return recovery_time(traj.t, traj.y, traj.baseline; tol = tol, sustained = sustained)
end

function _resolve_reference(t::AbstractVector{<:Real}, ref)
    n = length(t)
    if ref isa Real
        return fill(Float64(ref), n)
    elseif ref isa AbstractVector{<:Real}
        length(ref) == n ||
            throw(DimensionMismatch("reference length ($(length(ref))) must match trajectory length ($n)"))
        return Float64.(ref)
    elseif ref isa Function
        return [Float64(ref(ti)) for ti in t]
    else
        throw(ArgumentError("reference must be a Real, AbstractVector, or Function, got $(typeof(ref))"))
    end
end

function _integrate_trapezoidal(t::AbstractVector{Float64}, f::AbstractVector{Float64})
    acc = 0.0
    @inbounds for i in 1:(length(t) - 1)
        acc += 0.5 * (f[i] + f[i + 1]) * (t[i + 1] - t[i])
    end
    return acc
end

# Composite Simpson's rule for arbitrary strictly increasing grids (reduces to classical
# h/3 * (f_0 + 4 f_1 + f_2) on uniform grids; uses exact quadratic integration on non-uniform
# triples and a final trapezoid if the number of subintervals is odd).
function _integrate_simpson(t::AbstractVector{Float64}, f::AbstractVector{Float64})
    n = length(t)
    n == 2 && return _integrate_trapezoidal(t, f)
    acc = 0.0
    i = 1
    @inbounds while i + 2 <= n
        h0 = t[i + 1] - t[i]
        h1 = t[i + 2] - t[i + 1]
        hsum = h0 + h1
        acc += (hsum / 6.0) * (
            (2.0 - h1 / h0) * f[i] +
                (hsum^2 / (h0 * h1)) * f[i + 1] +
                (2.0 - h0 / h1) * f[i + 2]
        )
        i += 2
    end
    if i == n - 1
        @inbounds acc += 0.5 * (f[n - 1] + f[n]) * (t[n] - t[n - 1])
    end
    return acc
end

function _validate_time_series(t::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    length(t) == length(y) ||
        throw(DimensionMismatch("time vector length ($(length(t))) must match trajectory length ($(length(y)))"))
    length(t) >= 2 || throw(ArgumentError("at least 2 time points are required"))
    tf = Float64.(t)
    for i in 1:(length(tf) - 1)
        tf[i + 1] > tf[i] || throw(ArgumentError("time points must be strictly increasing"))
    end
    return tf, Float64.(y)
end

"""
    recovery_debt(t::AbstractVector, y::AbstractVector, ref;
                  method = :trapezoidal, clamp_deficit = true) -> RecoveryDebtResult
    recovery_debt(y::AbstractVector, ref; clamp_deficit = true) -> RecoveryDebtResult

Compute the recovery debt (Moreno-Mateos et al. 2017) of a recovering trajectory `y`
relative to a baseline or control reference `ref` (scalar constant, vector of matching
length, or callable `t -> ref(t)`).

- With explicit timestamps `t`, integrates the instantaneous deficit `ref(t) - y(t)` over
  `[t[1], t[end]]` using `:trapezoidal` (default) or `:simpson` quadrature.
- Without timestamps, computes the discrete sum over all steps (`method = :discrete`).
- When `clamp_deficit = true` (default), overshoots above `ref` contribute zero deficit
  (`max(0, ref - y)`); set `clamp_deficit = false` for signed net deviation.

Returns a [`RecoveryDebtResult`](@ref) with `absolute`, `mean` (per unit time / step),
`fractional` (relative to integrated baseline), `duration`, and `method`.
"""
function recovery_debt(
        t::AbstractVector{<:Real}, y::AbstractVector{<:Real}, ref;
        method::Symbol = :trapezoidal, clamp_deficit::Bool = true
    )
    method in (:trapezoidal, :simpson) ||
        throw(ArgumentError("method must be :trapezoidal or :simpson, got :$method"))
    tf, yf = _validate_time_series(t, y)
    rf = _resolve_reference(tf, ref)
    deficit = clamp_deficit ? max.(0.0, rf .- yf) : (rf .- yf)

    integrator = method == :simpson ? _integrate_simpson : _integrate_trapezoidal
    abs_debt = integrator(tf, deficit)
    ref_int = integrator(tf, rf)
    duration = tf[end] - tf[1]
    mean_debt = abs_debt / duration
    frac_debt = abs(ref_int) > eps(Float64) ? abs_debt / ref_int : NaN

    return RecoveryDebtResult{Float64}(abs_debt, mean_debt, frac_debt, duration, method)
end

function recovery_debt(y::AbstractVector{<:Real}, ref; clamp_deficit::Bool = true)
    n = length(y)
    n >= 1 || throw(ArgumentError("trajectory must be non-empty"))
    yf = Float64.(y)
    t_idx = collect(1.0:Float64(n))
    rf = _resolve_reference(t_idx, ref)
    deficit = clamp_deficit ? max.(0.0, rf .- yf) : (rf .- yf)

    abs_debt = sum(deficit)
    ref_sum = sum(rf)
    duration = Float64(n)
    mean_debt = abs_debt / duration
    frac_debt = abs(ref_sum) > eps(Float64) ? abs_debt / ref_sum : NaN

    return RecoveryDebtResult{Float64}(abs_debt, mean_debt, frac_debt, duration, :discrete)
end

"""
    resistance_index(y_disturbed::Real, y_ref::Real; method = :ratio)
    resistance_index(y::AbstractVector, ref; method = :ratio, at = :minimum)

Measure immediate ecological resistance to a disturbance (Orwin & Wardle 2004; Hillebrand &
Kunze 2020):

- `method = :ratio` (default): `y_disturbed / y_ref` (`1` = full resistance, `0` = total loss)
- `method = :log_ratio`: `log(y_disturbed / y_ref)` (`0` = full resistance, negative = decline)
- `method = :orwin_wardle`: ``1 - \\frac{2 |y_{\\text{ref}} - y_{\\text{dist}}|}{|y_{\\text{ref}}| + |y_{\\text{ref}} - y_{\\text{dist}}|}``
  (bounded in `[-1, 1]`, equal to `1` at zero deflection and `0` at 100% deflection)

When passed a trajectory `y`, evaluates at the point of largest absolute deviation from `ref`
(`at = :minimum`, default) or at the first post-disturbance observation (`at = :initial`).
"""
function resistance_index(y_disturbed::Real, y_ref::Real; method::Symbol = :ratio)
    yd = Float64(y_disturbed)
    yr = Float64(y_ref)
    if method == :ratio
        abs(yr) > 0 || throw(ArgumentError("y_ref must be non-zero for :ratio resistance"))
        return yd / yr
    elseif method == :log_ratio
        yd > 0 && yr > 0 ||
            throw(ArgumentError("y_disturbed and y_ref must be positive for :log_ratio resistance"))
        return log(yd / yr)
    elseif method == :orwin_wardle
        denom = abs(yr) + abs(yr - yd)
        denom > 0 || return 1.0
        return 1.0 - 2.0 * abs(yr - yd) / denom
    else
        throw(ArgumentError("method must be :ratio, :log_ratio, or :orwin_wardle, got :$method"))
    end
end

function resistance_index(
        y::AbstractVector{<:Real}, ref;
        method::Symbol = :ratio, at::Symbol = :minimum
    )
    isempty(y) && throw(ArgumentError("trajectory must be non-empty"))
    at in (:minimum, :initial) ||
        throw(ArgumentError("at must be :minimum or :initial, got :$at"))
    yf = Float64.(y)
    rf = _resolve_reference(collect(1.0:Float64(length(y))), ref)
    idx = at == :initial ? 1 : argmax(abs.(rf .- yf))
    return resistance_index(yf[idx], rf[idx]; method = method)
end

function _ols_slope(x::AbstractVector{Float64}, y::AbstractVector{Float64})
    n = length(x)
    n >= 2 || return NaN
    mx = sum(x) / n
    my = sum(y) / n
    num = 0.0
    den = 0.0
    @inbounds for i in 1:n
        dx = x[i] - mx
        num += dx * (y[i] - my)
        den += dx * dx
    end
    return den > 0 ? num / den : NaN
end

"""
    recovery_rate(t::AbstractVector, y::AbstractVector, ref;
                  method = :exponential, tol = 1e-12)
    recovery_rate(y::AbstractVector, ref; method = :exponential, tol = 1e-12)

Estimate the rate of post-disturbance recovery toward reference `ref` (Hillebrand & Kunze 2020):

- `method = :exponential` (default): exponential decay rate `r` of the absolute deficit
  ``|y_{\\text{ref}}(t) - y(t)| \\propto e^{-r t}``, fitted by ordinary least squares of
  ``\\ln |y_{\\text{ref}} - y|`` against `t` over points where the deficit exceeds `tol`.
  Positive values indicate convergence toward the baseline; exact for exponential recovery.
- `method = :linear`: OLS slope of ``y(t) - y_{\\text{ref}}(t)`` against `t`.
- `method = :log_linear`: OLS slope of ``\\ln(y(t) / y_{\\text{ref}}(t))`` against `t`
  (Hillebrand & Kunze 2020).
"""
function recovery_rate(
        t::AbstractVector{<:Real}, y::AbstractVector{<:Real}, ref;
        method::Symbol = :exponential, tol::Real = 1.0e-12
    )
    tf, yf = _validate_time_series(t, y)
    rf = _resolve_reference(tf, ref)

    if method == :exponential
        idx = findall(i -> abs(rf[i] - yf[i]) > tol, eachindex(tf))
        length(idx) >= 2 || return NaN
        ts = tf[idx]
        ls = [log(abs(rf[i] - yf[i])) for i in idx]
        return -_ols_slope(ts, ls)
    elseif method == :linear
        return _ols_slope(tf, yf .- rf)
    elseif method == :log_linear
        all(>(0.0), yf) && all(>(0.0), rf) ||
            throw(ArgumentError("y and ref must be strictly positive for :log_linear recovery_rate"))
        return _ols_slope(tf, log.(yf ./ rf))
    else
        throw(ArgumentError("method must be :exponential, :linear, or :log_linear, got :$method"))
    end
end

function recovery_rate(
        y::AbstractVector{<:Real}, ref;
        method::Symbol = :exponential, tol::Real = 1.0e-12
    )
    t = collect(0.0:Float64(length(y) - 1))
    return recovery_rate(t, y, ref; method = method, tol = tol)
end

"""
    recovery_time(t::AbstractVector, y::AbstractVector, ref;
                  tol = 0.05, sustained = false)
    recovery_time(y::AbstractVector, ref; tol = 0.05, sustained = false)

Elapsed time from `t[1]` until the trajectory `y` returns within relative tolerance `tol`
of the reference `ref`: ``|y(t) - y_{\\text{ref}}(t)| \\le \\text{tol} \\cdot |y_{\\text{ref}}(t)|``.

Uses linear interpolation between grid samples at the threshold crossing. Returns `0.0` if
already recovered at `t[1]`, and `Inf` if recovery is not achieved within the observed window.
When `sustained = true`, requires the trajectory to remain within `tol` for all subsequent
observations.
"""
function recovery_time(
        t::AbstractVector{<:Real}, y::AbstractVector{<:Real}, ref;
        tol::Real = 0.05, sustained::Bool = false
    )
    tol >= 0 || throw(ArgumentError("tol must be non-negative, got $tol"))
    tf, yf = _validate_time_series(t, y)
    rf = _resolve_reference(tf, ref)
    n = length(tf)

    rel_err = [abs(yf[i] - rf[i]) / max(abs(rf[i]), eps(Float64)) for i in 1:n]

    k = if sustained
        rel_err[n] <= tol || return Inf
        idx = n
        while idx > 1 && rel_err[idx - 1] <= tol
            idx -= 1
        end
        idx
    else
        findfirst(e -> e <= tol, rel_err)
    end

    k === nothing && return Inf
    k == 1 && return 0.0

    e_prev = rel_err[k - 1]
    e_curr = rel_err[k]
    denom = e_prev - e_curr
    frac = denom > 0 ? clamp((e_prev - tol) / denom, 0.0, 1.0) : 1.0
    t_cross = tf[k - 1] + frac * (tf[k] - tf[k - 1])
    return t_cross - tf[1]
end

function recovery_time(
        y::AbstractVector{<:Real}, ref;
        tol::Real = 0.05, sustained::Bool = false
    )
    t = collect(0.0:Float64(length(y) - 1))
    return recovery_time(t, y, ref; tol = tol, sustained = sustained)
end

"""
    MultivariateRecoveryDebtResult

Summary of multivariate post-disturbance recovery debt across multiple state variables, with
explicit non-recovery / tipping truncation diagnostics.

# Fields
- `per_variable::Vector{RecoveryDebtResult{Float64}}`: per-variable recovery debt results
- `total_absolute::Float64`: weighted sum of absolute recovery debts across variables
- `mean_fractional::Float64`: unweighted arithmetic mean of finite per-variable fractional debts
- `weighted_fractional::Float64`: weighted mean of finite per-variable fractional debts
- `recovered::BitVector`: whether each variable returned within `recovery_tol` of its reference
- `all_recovered::Bool`: `all(recovered)`
- `truncated::Bool`: `!all_recovered` (warns that finite-horizon debt is truncated by slow
  transients, saddle-node ghosts, or tipping to an alternative attractor)
- `final_relative_error::Vector{Float64}`: `|y_i(t_end) - ref_i(t_end)| / max(|ref_i(t_end)|, eps)`
- `duration::Float64`: horizon length `t[end] - t[1]`
- `method::Symbol`: quadrature rule (`:trapezoidal` or `:simpson`)
"""
struct MultivariateRecoveryDebtResult
    per_variable::Vector{RecoveryDebtResult{Float64}}
    total_absolute::Float64
    mean_fractional::Float64
    weighted_fractional::Float64
    recovered::BitVector
    all_recovered::Bool
    truncated::Bool
    final_relative_error::Vector{Float64}
    duration::Float64
    method::Symbol
end

"""
    multivariate_recovery_debt(t::AbstractVector, U::AbstractMatrix, ref::AbstractVector;
                               weights = nothing, method = :trapezoidal,
                               clamp_deficit = true, recovery_tol = 0.05,
                               sustained = true) -> MultivariateRecoveryDebtResult
    multivariate_recovery_debt(t::AbstractVector, u_series::AbstractVector{<:AbstractVector},
                               ref::AbstractVector; kwargs...) -> MultivariateRecoveryDebtResult

Compute multivariate [`recovery_debt`](@ref) across `m` state variables over timestamps `t`,
where `U` is `m × length(t)` (rows are state variables, columns are time points) or
`u_series` is a vector of state vectors (e.g. SciML `sol.u` or `DynamicalResilience.recovery`
trajectories).

In addition to per-variable and aggregated debts, checks whether each variable actually
returned within relative tolerance `recovery_tol` of `ref` (setting `truncated = true` when
any variable fails to recover within the simulation window, e.g. under tipping or ghost
transients).
"""
function multivariate_recovery_debt(
        t::AbstractVector{<:Real}, U::AbstractMatrix{<:Real}, ref::AbstractVector;
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        method::Symbol = :trapezoidal, clamp_deficit::Bool = true,
        recovery_tol::Real = 0.05, sustained::Bool = true
    )
    m, n = size(U)
    m >= 1 || throw(ArgumentError("U must have at least one variable row"))
    length(t) == n ||
        throw(DimensionMismatch("U has $n columns for $(length(t)) time points"))
    length(ref) == m ||
        throw(DimensionMismatch("ref has $(length(ref)) entries for $m variables"))
    w = if weights === nothing
        ones(Float64, m)
    else
        length(weights) == m && all(>(0), weights) ||
            throw(ArgumentError("weights must be $m positive numbers"))
        Float64.(collect(weights))
    end
    w_norm = w ./ sum(w)

    tf = Float64.(t)
    per_var = Vector{RecoveryDebtResult{Float64}}(undef, m)
    rec = BitVector(undef, m)
    final_err = Vector{Float64}(undef, m)
    for i in 1:m
        yi = Float64.(view(U, i, :))
        ri = ref[i]
        per_var[i] = recovery_debt(tf, yi, ri; method = method, clamp_deficit = clamp_deficit)
        rt = recovery_time(tf, yi, ri; tol = recovery_tol, sustained = sustained)
        rec[i] = isfinite(rt)
        r_vec = _resolve_reference(tf, ri)
        final_err[i] = abs(yi[end] - r_vec[end]) / max(abs(r_vec[end]), eps(Float64))
    end

    total_abs = sum(w[i] * per_var[i].absolute for i in 1:m)
    fin_idx = findall(i -> isfinite(per_var[i].fractional), 1:m)
    mean_frac = isempty(fin_idx) ? NaN :
        sum(per_var[i].fractional for i in fin_idx) / length(fin_idx)
    w_fin = sum(w_norm[i] for i in fin_idx; init = 0.0)
    weighted_frac = w_fin > 0.0 ?
        sum(w_norm[i] * per_var[i].fractional for i in fin_idx) / w_fin : NaN
    all_rec = all(rec)

    return MultivariateRecoveryDebtResult(
        per_var, total_abs, mean_frac, weighted_frac, rec, all_rec, !all_rec,
        final_err, tf[end] - tf[1], method
    )
end

function multivariate_recovery_debt(
        t::AbstractVector{<:Real},
        u_series::AbstractVector{<:AbstractVector{<:Real}},
        ref::AbstractVector; kwargs...
    )
    isempty(u_series) && throw(ArgumentError("u_series must be non-empty"))
    m = length(first(u_series))
    n = length(u_series)
    U = Matrix{Float64}(undef, m, n)
    for k in 1:n
        uk = u_series[k]
        length(uk) == m ||
            throw(DimensionMismatch("u_series[$k] has length $(length(uk)), expected $m"))
        @inbounds for i in 1:m
            U[i, k] = Float64(uk[i])
        end
    end
    return multivariate_recovery_debt(t, U, ref; kwargs...)
end
