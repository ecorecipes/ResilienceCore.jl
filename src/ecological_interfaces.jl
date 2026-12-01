# EcologicalInterfaces.jl pluggable resilience adapter for ResilienceCore.jl.

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  op::LinearisedDynamics)
    val = resilience(op)
    meta = (;
            timesemantics=timesemantics(op) isa ContinuousTime ? :continuous : :discrete,
            is_projection=op isa ProjectionOperator,)
    return EcologicalInterfaces.ResilienceEstimate(val, def, :asymptotic_return_rate;
                                                   metadata=meta)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  op::PeriodicOperator)
    val = resilience(op)
    return EcologicalInterfaces.ResilienceEstimate(val, def, :asymptotic_return_rate;
                                                   metadata=(; period=period(op),
                                                             timesemantics=:discrete))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.AsymptoticResilience,
                                                  op::MarkovKernel)
    val = resilience(op)
    return EcologicalInterfaces.ResilienceEstimate(val, def, :asymptotic_return_rate;
                                                   metadata=(; timesemantics=:discrete))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientReactivity,
                                                  op::LinearisedDynamics;
                                                  p=default_norm(op))
    val = reactivity(op; p=p)
    return EcologicalInterfaces.ResilienceEstimate(val, def, :transient_reactivity;
                                                   metadata=(; p=p,
                                                             first_step_amplification=first_step_amplification(op;
                                                                                                               p=p)))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientAttenuation,
                                                  op::LinearisedDynamics;
                                                  p=default_norm(op),
                                                  kwargs...)
    rho1 = first_step_attenuation(op; p=p)
    rmax, t_att = max_attenuation(op; p=p, return_time=true, kwargs...)
    return EcologicalInterfaces.ResilienceEstimate(rho1, def, :transient_attenuation;
                                                   metadata=(; p=p, max_attenuation=rmax,
                                                             max_attenuation_time=t_att))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.TransientInertia,
                                                  op::LinearisedDynamics;
                                                  x0::Union{AbstractVector,Nothing}=nothing,
                                                  p=default_norm(op))
    if def.mode == :upper
        return EcologicalInterfaces.ResilienceEstimate(upper_inertia(op; p=p), def,
                                                       :transient_inertia_upper;
                                                       metadata=(; p=p, mode=:upper))
    elseif def.mode == :lower
        return EcologicalInterfaces.ResilienceEstimate(lower_inertia(op; p=p), def,
                                                       :transient_inertia_lower;
                                                       metadata=(; p=p, mode=:lower))
    else
        x0 === nothing &&
            throw(ArgumentError("TransientInertia(; mode = :case) requires keyword argument `x0`"))
        return EcologicalInterfaces.ResilienceEstimate(case_inertia(op, x0; p=p), def,
                                                       :transient_inertia_case;
                                                       metadata=(; p=p, mode=:case))
    end
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.StochasticInvariability,
                                                  op::EquilibriumJacobian; kwargs...)
    val = stochastic_invariability(op; kwargs...)
    return EcologicalInterfaces.ResilienceEstimate(val, def, :stochastic_invariability;
                                                   metadata=(;
                                                             timesemantics=timesemantics(op) isa
                                                                           ContinuousTime ?
                                                                           :continuous :
                                                                           :discrete))
end

function _slice_continuous_horizon(t::AbstractVector{<:Real}, y::AbstractVector{<:Real},
                                   ref, horizon::Union{Nothing,Float64})
    horizon === nothing && return t, y, ref
    t_end = Float64(t[1]) + horizon
    idx = findall(ti -> Float64(ti) <= t_end + 1e-12, t)
    length(idx) >= 2 ||
        throw(ArgumentError("horizon ($horizon) contains fewer than 2 time points starting from t[1] = $(t[1])"))
    r_sliced = ref isa AbstractVector ? ref[idx] : ref
    return t[idx], y[idx], r_sliced
end

function _slice_discrete_horizon(y::AbstractVector{<:Real}, ref,
                                 horizon::Union{Nothing,Float64})
    horizon === nothing && return y, ref
    k = min(length(y), max(1, floor(Int, horizon)))
    r_sliced = ref isa AbstractVector ? ref[1:k] : ref
    return y[1:k], r_sliced
end

function _debt_estimate(def::EcologicalInterfaces.RecoveryDebtResilience,
                        rd::RecoveryDebtResult)
    val = def.normalized ? rd.mean : rd.absolute
    return EcologicalInterfaces.ResilienceEstimate(val, def, :recovery_debt;
                                                   horizon=rd.duration,
                                                   metadata=(;
                                                             absolute=rd.absolute,
                                                             mean=rd.mean,
                                                             fractional=rd.fractional,
                                                             duration=rd.duration,
                                                             normalized=def.normalized,
                                                             method=rd.method,))
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.RecoveryDebtResilience,
                                                  rd::RecoveryDebtResult)
    return _debt_estimate(def, rd)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.RecoveryDebtResilience,
                                                  traj::RecoveryTrajectory{Nothing};
                                                  clamp_deficit::Bool=true)
    y_u, r_u = _slice_discrete_horizon(traj.y, traj.baseline, def.horizon)
    rd = recovery_debt(y_u, r_u; clamp_deficit=clamp_deficit)
    return _debt_estimate(def, rd)
end

function EcologicalInterfaces.evaluate_resilience(def::EcologicalInterfaces.RecoveryDebtResilience,
                                                  traj::RecoveryTrajectory;
                                                  method::Symbol=:trapezoidal,
                                                  clamp_deficit::Bool=true)
    t_u, y_u, r_u = _slice_continuous_horizon(traj.t, traj.y, traj.baseline, def.horizon)
    rd = recovery_debt(t_u, y_u, r_u; method=method, clamp_deficit=clamp_deficit)
    return _debt_estimate(def, rd)
end
