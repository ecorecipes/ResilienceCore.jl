# Universal step-level naturality verification harness (Phase B.3).
#
# Generalises QTLSim.jl's `naturality_steps` pattern into a domain-agnostic auditing tool:
# given a sequence of steps under two semantic functors F (reference/fine) and G
# (alternative/coarse) and a comparison map α from F's state space to G's state space,
# measures the step-by-step naturality defect d(α(F_k(x)), G_k(α(x))) (or cumulative defect)
# and emits an auditable `DerivationEvent`.

function _default_naturality_metric(u::Real, v::Real)
    return Float64(abs(u - v))
end

function _default_naturality_metric(u::AbstractArray, v::AbstractArray)
    size(u) == size(v) || return Inf
    isempty(u) && return 0.0
    return Float64(maximum(abs(a - b) for (a, b) in zip(u, v)))
end

function _default_naturality_metric(u::Tuple, v::Tuple)
    length(u) == length(v) || return Inf
    isempty(u) && return 0.0
    return maximum(_default_naturality_metric(a, b) for (a, b) in zip(u, v))
end

function _default_naturality_metric(u::NamedTuple, v::NamedTuple)
    keys(u) == keys(v) || return Inf
    isempty(u) && return 0.0
    return maximum(_default_naturality_metric(getfield(u, k), getfield(v, k))
                   for k in keys(u))
end

function _default_naturality_metric(u::AbstractDict, v::AbstractDict)
    Set(keys(u)) == Set(keys(v)) || return Inf
    isempty(u) && return 0.0
    return maximum(_default_naturality_metric(u[k], v[k]) for k in keys(u))
end

function _default_naturality_metric(u, v)
    return u == v ? 0.0 : Inf
end

"""
    NaturalityStep(name, defect, tolerance, passed, lhs, rhs)

The naturality diagnostic for one step `name` in a [`NaturalityCase`](@ref): the measured
discrepancy `defect = d(lhs, rhs)` between the two sides of the naturality square, the
permitted `tolerance`, whether `passed` (`isfinite(defect) && defect <= tolerance`), and
the evaluated `lhs` (`α(F(x))`) and `rhs` (`G(α(x))`).
"""
struct NaturalityStep
    name::Symbol
    defect::Float64
    tolerance::Float64
    passed::Bool
    lhs::Any
    rhs::Any
end

function Base.show(io::IO, s::NaturalityStep)
    status = s.passed ? "PASS" : "FAIL"
    print(io, "NaturalityStep(:", s.name, ", ", status, ", defect=", s.defect,
          ", tol=", s.tolerance, ")")
    return nothing
end

"""
    NaturalityCase(name, steps, compare; metric = _default_naturality_metric,
                   tolerance = 1e-10, source_to_target = compare)

Specification of a step-by-step naturality test comparing two semantic interpretations `F`
(reference/fine) and `G` (alternative/coarse) along a sequence of named steps:

- `name::String`: human-readable case identifier.
- `steps::Vector{Pair{Symbol,Tuple{Any,Any}}}`: ordered `:step_name => (f_step, g_step)` pairs.
- `compare`: natural transformation `α` mapping `F`'s output space to `G`'s comparison space.
- `metric`: discrepancy `d(u, v) -> Real` (default: exact max-abs over scalars, arrays,
  tuples, `NamedTuple`s, and dicts; `0.0`/`Inf` fallback on `==`).
- `tolerance::Float64`: maximum acceptable nonnegative defect (default `1e-10`).
- `source_to_target`: map `α₀` lifting initial/input states from `F`'s input space to `G`'s
  input space (defaults to `compare`).
"""
struct NaturalityCase
    name::String
    steps::Vector{Pair{Symbol,Tuple{Any,Any}}}
    compare::Any
    metric::Any
    tolerance::Float64
    source_to_target::Any

    function NaturalityCase(name::AbstractString,
                            steps::AbstractVector,
                            compare;
                            metric=_default_naturality_metric,
                            tolerance::Real=1e-10,
                            source_to_target=compare)
        tol = Float64(tolerance)
        (isfinite(tol) && tol >= 0.0) ||
            throw(ArgumentError("tolerance must be a finite nonnegative number, got $tolerance"))
        parsed = Pair{Symbol,Tuple{Any,Any}}[]
        for item in steps
            item isa Pair ||
                throw(ArgumentError("each step must be `:name => (f_step, g_step)`, got $item"))
            k, fg = first(item), last(item)
            (fg isa Tuple && length(fg) == 2) ||
                throw(ArgumentError("step :$k must map to a 2-tuple `(f_step, g_step)`, got $fg"))
            push!(parsed, Symbol(k) => (fg[1], fg[2]))
        end
        return new(String(name), parsed, compare, metric, tol, source_to_target)
    end
end

"""
    NaturalityReport(case_name, passed, max_defect, worst_step, steps, event)

The aggregate result returned by [`check_naturality`](@ref), carrying step-level
[`NaturalityStep`](@ref) diagnostics, the worst-offending step, and a ready-to-log
[`DerivationEvent`](@ref) (`:naturality_check`) for attaching to a [`ModelLedger`](@ref).
"""
struct NaturalityReport
    case_name::String
    passed::Bool
    max_defect::Float64
    worst_step::Union{Nothing,Symbol}
    steps::Vector{NaturalityStep}
    event::DerivationEvent
end

function Base.show(io::IO, r::NaturalityReport)
    status = r.passed ? "PASS" : "FAIL"
    print(io, "NaturalityReport(", repr(r.case_name), ", ", status,
          ", max_defect=", r.max_defect)
    r.worst_step === nothing || print(io, ", worst_step=:", r.worst_step)
    print(io, ", ", length(r.steps), " steps)")
    return nothing
end

"""
    naturality_steps(case::NaturalityCase, x0; cumulative = false) -> Vector{NaturalityStep}

Evaluate each step of `case` starting from fine state `x0`:

- With `cumulative = false` (default — local step localization): at step `k`, checks
  `d(α(F_k(x_{k-1})), G_k(α₀(x_{k-1})))` and then advances `x_k = F_k(x_{k-1})`. This
  isolates the exact step where two semantics diverge without confounding downstream error
  accumulation.
- With `cumulative = true`: advances both trajectories independently (`x_k = F_k(x_{k-1})`,
  `y_k = G_k(y_{k-1})` from `y_0 = α₀(x_0)`) and checks `d(α(x_k), y_k)` at each step.
"""
function naturality_steps(case::NaturalityCase, x0; cumulative::Bool=false)
    results = NaturalityStep[]
    x_fine = x0
    y_coarse = cumulative ? case.source_to_target(x0) : nothing
    for (step_name, (f_step, g_step)) in case.steps
        x_next = f_step(x_fine)
        lhs = case.compare(x_next)
        if cumulative
            y_coarse = g_step(y_coarse)
            rhs = y_coarse
        else
            rhs = g_step(case.source_to_target(x_fine))
        end
        defect = Float64(case.metric(lhs, rhs))
        ok = isfinite(defect) && defect <= case.tolerance
        push!(results, NaturalityStep(step_name, defect, case.tolerance, ok, lhs, rhs))
        x_fine = x_next
    end
    return results
end

"""
    check_naturality(case::NaturalityCase, x0; cumulative = false, note = "") -> NaturalityReport
    check_naturality(name, F, G, compare, x0; step_name = :step, metric = ...,
                     tolerance = 1e-10, source_to_target = compare, note = "") -> NaturalityReport

Run [`naturality_steps`](@ref) on `case` (or a single square `α ∘ F = G ∘ α₀`) and return a
[`NaturalityReport`](@ref) containing step diagnostics, `max_defect`, `worst_step`, and an
auditable [`DerivationEvent`](@ref).
"""
function check_naturality(case::NaturalityCase, x0; cumulative::Bool=false,
                          note::AbstractString="")
    steps = naturality_steps(case, x0; cumulative=cumulative)
    if isempty(steps)
        max_def = 0.0
        worst = nothing
        ok = true
    else
        idx = argmax([isnan(s.defect) ? Inf : s.defect for s in steps])
        max_def = steps[idx].defect
        worst = steps[idx].name
        ok = all(s -> s.passed, steps)
    end
    eb = (isfinite(max_def) && max_def >= 0.0) ? max_def : nothing
    ver = ok ? :checked_runtime : :heuristic
    summary_note = isempty(note) ?
                   (ok ? "all $(length(steps)) step(s) within tolerance $(case.tolerance)" :
                    "max defect $(max_def) at step :$(worst) exceeds tolerance $(case.tolerance)") :
                   String(note)
    witness = Dict{Symbol,Any}(:cumulative => cumulative,
                               :tolerance => case.tolerance,
                               :worst_step => worst,
                               :n_steps => length(steps))
    ev = DerivationEvent(:naturality_check, Symbol(case.name);
                         inputs=Symbol[s.name for s in steps],
                         witness=witness,
                         verification=ver,
                         error_bound=eb,
                         note=summary_note)
    return NaturalityReport(case.name, ok, max_def, worst, steps, ev)
end

function check_naturality(name::AbstractString, F, G, compare, x0;
                          step_name::Symbol=:step,
                          metric=_default_naturality_metric,
                          tolerance::Real=1e-10,
                          source_to_target=compare,
                          note::AbstractString="")
    c = NaturalityCase(name, [step_name => (F, G)], compare;
                       metric=metric, tolerance=tolerance,
                       source_to_target=source_to_target)
    return check_naturality(c, x0; cumulative=false, note=note)
end
