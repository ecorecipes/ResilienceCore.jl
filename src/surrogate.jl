# Universal surrogate & model-coarsening fidelity seam (Phase D Wave 1 — Bridge 3;
# 100% Catlab-free per ADR 0009).
#
# Provides a lightweight fidelity certificate type (`CoarseningBound`) that any ecological
# model package can emit and downstream decision-analysis packages (such as
# CategoricalDecisionAnalysis.jl) can consume into `with_error` / `fidelity_bound` /
# Lean `"fidelity-chain-certificate/1"`.

const VALID_COARSENING_METRICS = (:tv, :l1, :wasserstein, :spectral)

"""
    CoarseningBound(fine_model, coarse_model, error_bound, metric, method, witness, note)

A lightweight fidelity certificate recording a nonnegative upper bound `error_bound` on the
discrepancy introduced by replacing `fine_model` with `coarse_model`:

- `fine_model::Symbol`: name of the reference / fine model.
- `coarse_model::Symbol`: name of the coarsened / surrogate model.
- `error_bound::Float64`: finite nonnegative discrepancy bound (`>= 0`).
- `metric::Symbol`: distance metric, one of `(:tv, :l1, :wasserstein, :spectral)`.
- `method::Symbol`: approximation method tag (e.g. `:lumping`, `:surrogate`, `:truncation`,
  `:aggregation`, `:chain`).
- `witness::Any`: optional structural witness (e.g. a [`LumpingBound`](@ref), validation
  summary, or chain of component [`CoarseningBound`](@ref)s).
- `note::String`: human-readable explanation.

See [`coarsening_bound`](@ref), [`compose_bounds`](@ref), [`derivation_events`](@ref), and
[`derivation_ledger`](@ref).
"""
struct CoarseningBound
    fine_model::Symbol
    coarse_model::Symbol
    error_bound::Float64
    metric::Symbol
    method::Symbol
    witness::Any
    note::String

    function CoarseningBound(fine_model::Symbol, coarse_model::Symbol,
                             error_bound::Real, metric::Symbol,
                             method::Symbol, witness, note::AbstractString)
        eb = Float64(error_bound)
        (isfinite(eb) && eb >= 0.0) ||
            throw(ArgumentError("error_bound must be a finite nonnegative number, got $error_bound"))
        metric in VALID_COARSENING_METRICS ||
            throw(ArgumentError("metric must be one of $(VALID_COARSENING_METRICS), got :$metric"))
        return new(fine_model, coarse_model, eb, metric, method, witness, String(note))
    end
end

const _COARSENING_BOUND_FIELDS = (:fine_model, :coarse_model, :error_bound, :metric,
                                  :method, :witness, :note)

function Base.:(==)(a::CoarseningBound, b::CoarseningBound)
    return all(getfield(a, f) == getfield(b, f) for f in _COARSENING_BOUND_FIELDS)
end

function Base.hash(b::CoarseningBound, h::UInt)
    for f in _COARSENING_BOUND_FIELDS
        h = hash(getfield(b, f), h)
    end
    return h
end

function Base.show(io::IO, b::CoarseningBound)
    print(io, "CoarseningBound(:", b.fine_model, " -> :", b.coarse_model,
          ", error_bound=", b.error_bound,
          ", metric=:", b.metric,
          ", method=:", b.method, ")")
    return nothing
end

"""
    coarsening_bound(fine_model::Symbol, coarse_model::Symbol, error_bound::Real;
                     metric = :tv, method = :surrogate, witness = nothing, note = "") -> CoarseningBound
    coarsening_bound(lb::LumpingBound; fine_model = :fine, coarse_model = :coarse,
                     metric = :tv, method = :lumping, note = "") -> CoarseningBound

Construct a validated [`CoarseningBound`](@ref).

When converting from a [`LumpingBound`](@ref) `lb`:

- `metric = :tv`: sets `error_bound = 0.5 * lb.kemeny_snell_defect`. For a column-stochastic
  Markov kernel analysed via `lumping_error(P, groups, weights; p = 1)`, this is the exact
  worst-case total-variation kernel distance
  `max_j TV((S P)[:, j], (P_coarse S)[:, j]) = ½ ‖S P (I − W_π S)‖₁`, directly compatible
  with `CategoricalDecisionAnalysis.with_error` and `fidelity_bound`.
- `metric = :l1` or `:wasserstein`: sets `error_bound = lb.kemeny_snell_defect`.
- `metric = :spectral`: sets `error_bound = lb.lambda_error` (the exact spectral-radius shift
  `|ρ(A_coarse) − ρ(A)|`, which vanishes under Perron–Frobenius-weighted lumping).

The original `LumpingBound` is preserved as `witness`.
"""
function coarsening_bound(fine_model::Symbol, coarse_model::Symbol, error_bound::Real;
                          metric::Symbol=:tv,
                          method::Symbol=:surrogate,
                          witness=nothing,
                          note::AbstractString="")
    return CoarseningBound(fine_model, coarse_model, error_bound, metric, method, witness,
                           note)
end

function coarsening_bound(lb::LumpingBound;
                          fine_model::Symbol=:fine,
                          coarse_model::Symbol=:coarse,
                          metric::Symbol=:tv,
                          method::Symbol=:lumping,
                          note::AbstractString="")
    metric in VALID_COARSENING_METRICS ||
        throw(ArgumentError("metric must be one of $(VALID_COARSENING_METRICS), got :$metric"))
    eb = if metric === :tv
        0.5 * lb.kemeny_snell_defect
    elseif metric === :spectral
        lb.lambda_error
    else
        lb.kemeny_snell_defect
    end
    summary_note = isempty(note) ?
                   "lumping bound ($(length(lb.weights)) -> $(length(lb.groups)) states, " *
                   "metric=:$metric, exact_pf_invariant=$(lb.exact_pf_invariant))" :
                   String(note)
    return CoarseningBound(fine_model, coarse_model, eb, metric, method, lb, summary_note)
end

function _chain_steps(b::CoarseningBound)
    return (b.method === :chain && b.witness isa Vector{CoarseningBound}) ? b.witness :
           CoarseningBound[b]
end

"""
    compose_bounds(b1::CoarseningBound, b2::CoarseningBound; method = :chain) -> CoarseningBound
    compose_bounds(b1::CoarseningBound, b2::CoarseningBound, b3::CoarseningBound, rest::CoarseningBound...;
                   method = :chain) -> CoarseningBound

Compose consecutive [`CoarseningBound`](@ref)s `b1 : A -> B` and `b2 : B -> C` by the
triangle inequality:

- Requires matching metrics (`b1.metric == b2.metric`).
- Requires chain compatibility (`b1.coarse_model == b2.fine_model`).
- Sums the error bounds (`b1.error_bound + b2.error_bound`).

Chain witnesses are flattened so composition is associative across multi-step coarsening
pipelines.
"""
function compose_bounds(b1::CoarseningBound, b2::CoarseningBound; method::Symbol=:chain)
    b1.metric === b2.metric ||
        throw(ArgumentError("cannot compose CoarseningBounds with mismatched metrics: :$(b1.metric) vs :$(b2.metric)"))
    b1.coarse_model === b2.fine_model ||
        throw(ArgumentError("cannot compose CoarseningBounds: b1.coarse_model (:$(b1.coarse_model)) != b2.fine_model (:$(b2.fine_model))"))
    steps = vcat(_chain_steps(b1), _chain_steps(b2))
    path = join(vcat([":$(steps[1].fine_model)"], [":$(s.coarse_model)" for s in steps]),
                " -> ")
    note = "composed coarsening chain ($path)"
    return CoarseningBound(b1.fine_model, b2.coarse_model,
                           b1.error_bound + b2.error_bound,
                           b1.metric, method, steps, note)
end

function compose_bounds(b1::CoarseningBound, b2::CoarseningBound, b3::CoarseningBound,
                        rest::CoarseningBound...; method::Symbol=:chain)
    acc = compose_bounds(b1, b2; method=method)
    acc = compose_bounds(acc, b3; method=method)
    for b in rest
        acc = compose_bounds(acc, b; method=method)
    end
    return acc
end

function _json_safe(b::CoarseningBound)
    d = Dict{String,Any}("fine_model" => String(b.fine_model),
                         "coarse_model" => String(b.coarse_model),
                         "error_bound" => b.error_bound,
                         "metric" => String(b.metric),
                         "method" => String(b.method),
                         "note" => b.note)
    b.witness === nothing || (d["witness"] = _json_safe(b.witness))
    return d
end

"""
    derivation_events(b::CoarseningBound; verification = :checked_runtime, certificate = nothing) -> Vector{DerivationEvent}

Emit an `:approximate` [`DerivationEvent`](@ref) recording the coarsening/surrogate fidelity
bound `b`, carrying `error_bound = b.error_bound` and `witness`.
"""
function derivation_events(b::CoarseningBound;
                           verification::Symbol=:checked_runtime,
                           certificate::Union{Nothing,AbstractString}=nothing)
    witness_payload = Dict{Symbol,Any}(:metric => b.metric,
                                       :method => b.method)
    b.witness === nothing || (witness_payload[:witness] = b.witness)
    summary_note = isempty(b.note) ?
                   "coarsening bound :$(b.fine_model) -> :$(b.coarse_model) " *
                   "(method=:$(b.method), metric=:$(b.metric), error_bound=$(b.error_bound))" :
                   b.note
    ev = DerivationEvent(:approximate, b.coarse_model;
                         inputs=Symbol[b.fine_model],
                         witness=witness_payload,
                         verification=verification,
                         error_bound=b.error_bound,
                         certificate=certificate,
                         note=summary_note)
    return DerivationEvent[ev]
end

"""
    derivation_ledger(b::CoarseningBound; verification = :checked_runtime, certificate = nothing) -> ModelLedger

Wrap [`derivation_events(b)`](@ref) in a [`ModelLedger`](@ref) for `b.coarse_model`.
"""
function derivation_ledger(b::CoarseningBound;
                           verification::Symbol=:checked_runtime,
                           certificate::Union{Nothing,AbstractString}=nothing)
    evs = derivation_events(b; verification=verification, certificate=certificate)
    meta = Dict{Symbol,Any}(:source => :coarsening_bound,
                            :fine_model => b.fine_model,
                            :coarse_model => b.coarse_model,
                            :metric => b.metric,
                            :method => b.method)
    return ModelLedger(b.coarse_model, evs, meta)
end
