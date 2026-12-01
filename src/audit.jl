# Compositional provenance & audit ledger (Phase B.2).
#
# Provides a lightweight, Catlab-free derivation protocol shared across ecorecipes packages:
# every composition, stratification, coarsening, intervention, backend lowering, or
# approximation emits an immutable `DerivationEvent` whose wall-clock timestamp is excluded
# from mathematical equality (`==` and `hash`, following BayesianNetworks SPEC §49).

const DERIVATION_LEDGER_SCHEMA = "ecorecipes.derivation-ledger/1"

const VALID_VERIFICATION_TIERS = (:proved_lean, :checked_runtime, :heuristic, :unverified)

"""
    DerivationEvent(kind, target, inputs, witness, verification, error_bound, certificate, note, time)
    DerivationEvent(kind, target; inputs = Symbol[], witness = nothing,
                    verification = :unverified, error_bound = nothing,
                    certificate = nothing, note = "", time = Dates.now())

An immutable provenance entry recording one auditable modelling or categorical step.

- `kind::Symbol`: operation tag (e.g. `:compose`, `:otimes`, `:oapply`, `:stratify`,
  `:coarsen`, `:substitute`, `:intervene`, `:lower`, `:approximate`, `:naturality_check`,
  `:parameterize`, `:derive`).
- `target::Symbol`: focal model, component, box, or variable produced or rewritten.
- `inputs::Vector{Symbol}`: upstream models, components, or parameters feeding this step.
- `witness::Any`: optional structural witness (cocone summary, partition map, pullback map,
  parameter citation, etc.).
- `verification::Symbol`: one of `:proved_lean`, `:checked_runtime`, `:heuristic`,
  `:unverified`.
- `error_bound::Union{Nothing,Float64}`: optional nonnegative finite approximation error
  bound (e.g. total-variation distance or naturality defect).
- `certificate::Union{Nothing,String}`: optional machine-checked certificate schema or path.
- `note::String`: free-text explanation.
- `time::DateTime`: wall-clock timestamp, deliberately excluded from `==` and `hash` so
  provenance timestamps never alter mathematical equality.
"""
struct DerivationEvent
    kind::Symbol
    target::Symbol
    inputs::Vector{Symbol}
    witness::Any
    verification::Symbol
    error_bound::Union{Nothing,Float64}
    certificate::Union{Nothing,String}
    note::String
    time::DateTime

    function DerivationEvent(kind::Symbol, target::Symbol, inputs::AbstractVector{Symbol},
                             witness, verification::Symbol, error_bound,
                             certificate, note::AbstractString, time::DateTime)
        verification in VALID_VERIFICATION_TIERS ||
            throw(ArgumentError("verification must be one of $(VALID_VERIFICATION_TIERS), got :$verification"))
        eb = if error_bound === nothing
            nothing
        else
            v = Float64(error_bound)
            (isfinite(v) && v >= 0.0) ||
                throw(ArgumentError("error_bound must be a finite nonnegative number or nothing, got $error_bound"))
            v
        end
        cert = certificate === nothing ? nothing : String(certificate)
        return new(kind, target, Symbol[x for x in inputs], witness, verification, eb, cert,
                   String(note), time)
    end
end

function DerivationEvent(kind::Symbol, target::Symbol;
                         inputs::AbstractVector{Symbol}=Symbol[],
                         witness=nothing,
                         verification::Symbol=:unverified,
                         error_bound::Union{Nothing,Real}=nothing,
                         certificate::Union{Nothing,AbstractString}=nothing,
                         note::AbstractString="",
                         time::DateTime=Dates.now())
    return DerivationEvent(kind, target, inputs, witness, verification, error_bound,
                           certificate, note, time)
end

const _DERIVATION_VALUE_FIELDS = (:kind, :target, :inputs, :witness, :verification,
                                  :error_bound, :certificate, :note)

function Base.:(==)(a::DerivationEvent, b::DerivationEvent)
    return all(getfield(a, f) == getfield(b, f) for f in _DERIVATION_VALUE_FIELDS)
end

function Base.hash(e::DerivationEvent, h::UInt)
    for f in _DERIVATION_VALUE_FIELDS
        h = hash(getfield(e, f), h)
    end
    return h
end

function Base.show(io::IO, e::DerivationEvent)
    print(io, "DerivationEvent(:", e.kind, ", :", e.target)
    isempty(e.inputs) || print(io, ", inputs=", e.inputs)
    print(io, ", verification=:", e.verification)
    e.error_bound === nothing || print(io, ", error_bound=", e.error_bound)
    e.certificate === nothing || print(io, ", certificate=", repr(e.certificate))
    isempty(e.note) || print(io, ", note=", repr(e.note))
    print(io, ")")
    return nothing
end

"""
    ModelLedger(model_name, events = DerivationEvent[], metadata = Dict{Symbol,Any}())

An immutable, composable audit trail for a model built from an ordered sequence of
[`DerivationEvent`](@ref)s plus free-form key-value `metadata`.
"""
struct ModelLedger
    model_name::Symbol
    events::Vector{DerivationEvent}
    metadata::Dict{Symbol,Any}

    function ModelLedger(model_name::Symbol,
                         events::AbstractVector{DerivationEvent}=DerivationEvent[],
                         metadata::AbstractDict=Dict{Symbol,Any}())
        meta = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in pairs(metadata))
        return new(model_name, collect(DerivationEvent, events), meta)
    end
end

function Base.:(==)(a::ModelLedger, b::ModelLedger)
    return a.model_name == b.model_name && a.events == b.events && a.metadata == b.metadata
end

function Base.hash(l::ModelLedger, h::UInt)
    return hash(l.metadata, hash(l.events, hash(l.model_name, h)))
end

function Base.show(io::IO, l::ModelLedger)
    print(io, "ModelLedger(:", l.model_name, ", ", length(l.events),
          length(l.events) == 1 ? " event)" : " events)")
    return nothing
end

"""
    derivation_events(x) -> Vector{DerivationEvent}

Return the ordered provenance [`DerivationEvent`](@ref)s of `x`. Domain and categorical
packages add methods for their own model types.
"""
derivation_events(l::ModelLedger) = copy(l.events)
function derivation_events(events::AbstractVector{DerivationEvent})
    return collect(DerivationEvent, events)
end

"""
    derivation_ledger(x) -> ModelLedger

Return a [`ModelLedger`](@ref) summarising the auditable derivation history of `x`. Domain
and categorical packages add methods for their own model types.
"""
derivation_ledger(l::ModelLedger) = l

"""
    record_event(ledger::ModelLedger, event::DerivationEvent) -> ModelLedger

Return a new [`ModelLedger`](@ref) with `event` appended; `ledger` is not mutated.
"""
function record_event(ledger::ModelLedger, event::DerivationEvent)
    return ModelLedger(ledger.model_name, vcat(ledger.events, [event]),
                       copy(ledger.metadata))
end

"""
    merge_ledgers(name::Symbol, ledgers::AbstractVector{ModelLedger},
                  event::DerivationEvent; metadata = Dict{Symbol,Any}()) -> ModelLedger

Compose multiple upstream [`ModelLedger`](@ref)s into a single ledger for `name` by
concatenating their events in order, merging their metadata (with `metadata` overriding),
and appending the composing `event`.
"""
function merge_ledgers(name::Symbol, ledgers::AbstractVector{ModelLedger},
                       event::DerivationEvent; metadata::AbstractDict=Dict{Symbol,Any}())
    evs = DerivationEvent[]
    meta = Dict{Symbol,Any}()
    for l in ledgers
        append!(evs, l.events)
        merge!(meta, l.metadata)
    end
    for (k, v) in pairs(metadata)
        meta[Symbol(k)] = v
    end
    push!(evs, event)
    return ModelLedger(name, evs, meta)
end

"""
    total_error_bound(ledger::ModelLedger) -> Float64

Sum all finite nonnegative `error_bound` entries recorded in `ledger` (sub-additive
composition of approximation bounds; returns `0.0` if no event carries an error bound).
"""
function total_error_bound(ledger::ModelLedger)
    return sum((e.error_bound for e in ledger.events if e.error_bound !== nothing);
               init=0.0)
end

"""
    verification_summary(ledger::ModelLedger) -> Dict{Symbol,Int}

Count the events in `ledger` by verification tier (`:proved_lean`, `:checked_runtime`,
`:heuristic`, `:unverified`).
"""
function verification_summary(ledger::ModelLedger)
    counts = Dict{Symbol,Int}(t => 0 for t in VALID_VERIFICATION_TIERS)
    for e in ledger.events
        counts[e.verification] += 1
    end
    return counts
end

_json_safe(x::Union{Nothing,Bool,Int,Float64,String}) = x
_json_safe(x::Symbol) = String(x)
_json_safe(x::Real) = Float64(x)
_json_safe(x::DateTime) = Dates.format(x, dateformat"yyyy-mm-ddTHH:MM:SS.sss")
_json_safe(x::AbstractVector) = Any[_json_safe(v) for v in x]
_json_safe(x::Tuple) = Any[_json_safe(v) for v in x]
function _json_safe(x::AbstractDict)
    return Dict{String,Any}(String(k) => _json_safe(v) for (k, v) in pairs(x))
end
function _json_safe(x::NamedTuple)
    return Dict{String,Any}(String(k) => _json_safe(v) for (k, v) in pairs(x))
end
_json_safe(x) = string(x)

"""
    ledger_dict(ledger::ModelLedger; include_timestamps = false) -> Dict{String,Any}

Convert `ledger` into a deterministic, JSON-ready dictionary under schema
`"ecorecipes.derivation-ledger/1"`. Timestamps are omitted by default so serialisation is
deterministic across runs (pass `include_timestamps = true` to include ISO-8601 timestamps).
"""
function ledger_dict(ledger::ModelLedger; include_timestamps::Bool=false)
    summary = verification_summary(ledger)
    ev_dicts = Dict{String,Any}[]
    for e in ledger.events
        d = Dict{String,Any}("kind" => String(e.kind),
                             "target" => String(e.target),
                             "inputs" => String[String(x) for x in e.inputs],
                             "verification" => String(e.verification),
                             "error_bound" => e.error_bound,
                             "certificate" => e.certificate,
                             "note" => e.note)
        e.witness === nothing || (d["witness"] = _json_safe(e.witness))
        include_timestamps && (d["time"] = _json_safe(e.time))
        push!(ev_dicts, d)
    end
    return Dict{String,Any}("schema" => DERIVATION_LEDGER_SCHEMA,
                            "model_name" => String(ledger.model_name),
                            "total_error_bound" => total_error_bound(ledger),
                            "verification_summary" => Dict{String,Int}(String(k) => v
                                                                       for (k, v) in pairs(summary)),
                            "metadata" => _json_safe(ledger.metadata),
                            "events" => ev_dicts)
end

"""
    ledger_markdown(ledger::ModelLedger) -> String

Render `ledger` as a human-readable GitHub-flavoured Markdown Model Card & Derivation Table.
"""
function ledger_markdown(ledger::ModelLedger)
    io = IOBuffer()
    summary = verification_summary(ledger)
    println(io, "# Derivation Ledger: `", ledger.model_name, "`")
    println(io)
    println(io, "- **Schema:** `", DERIVATION_LEDGER_SCHEMA, "`")
    println(io, "- **Events:** ", length(ledger.events))
    println(io, "- **Total stated error bound:** ", total_error_bound(ledger))
    println(io, "- **Verification:** ",
            summary[:proved_lean], " Lean-proved, ",
            summary[:checked_runtime], " runtime-checked, ",
            summary[:heuristic], " heuristic, ",
            summary[:unverified], " unverified")
    if !isempty(ledger.metadata)
        println(io, "- **Metadata:** ",
                join(["`$(k)` = $(repr(ledger.metadata[k]))"
                      for k in sort!(collect(keys(ledger.metadata)))], ", "))
    end
    println(io)
    if isempty(ledger.events)
        println(io, "_No derivation events recorded._")
    else
        println(io,
                "| # | Kind | Target | Inputs | Verification | Error Bound | Certificate | Note |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for (i, e) in enumerate(ledger.events)
            ins = isempty(e.inputs) ? "—" : join(["`$(x)`" for x in e.inputs], ", ")
            eb = e.error_bound === nothing ? "—" : string(e.error_bound)
            cert = e.certificate === nothing ? "—" : "`$(e.certificate)`"
            note = isempty(e.note) ? "—" : replace(e.note, "|" => "\\|")
            println(io, "| ", i, " | `:", e.kind, "` | `", e.target, "` | ", ins,
                    " | `:", e.verification, "` | ", eb, " | ", cert, " | ", note, " |")
        end
    end
    return String(take!(io))
end
