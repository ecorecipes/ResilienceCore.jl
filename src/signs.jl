# Qualitative (sign-pattern) stability: what can be said about a Jacobian when only the signs
# of its entries are known.

"""
    SignPattern(S; labels = nothing, unknown = falses(size(S)))

The sign pattern of a Jacobian: `S[i, j]` is the sign (−1, 0 or +1) of the effect of `j` on
`i`, as in a Jacobian or community matrix. `unknown[i, j]` marks a link that exists but whose
sign is not known; its entry in `S` is ignored. A zero diagonal means no self-regulation.
`labels` optionally names the variables (species, factors).

The metrics draw matrices with this pattern and magnitudes uniform on (0, 1). A link of
unknown sign is drawn as +1 or −1 with equal probability in each draw.
"""
struct SignPattern
    S::Matrix{Int8}
    unknown::BitMatrix
    labels::Union{Nothing, Vector{String}}
    function SignPattern(
            S::AbstractMatrix; labels = nothing,
            unknown::AbstractMatrix{Bool} = falses(size(S))
        )
        n = checksquare(S, "S")
        all(in((-1, 0, 1)), S) ||
            throw(ArgumentError("a sign pattern has entries −1, 0 or +1"))
        size(unknown) == size(S) ||
            throw(DimensionMismatch("unknown must have the size of S, $(size(S))"))
        labels === nothing || length(labels) == n ||
            throw(DimensionMismatch("$(length(labels)) labels for $n variables"))
        u = BitMatrix(unknown)
        s = Matrix{Int8}(S)
        s[u] .= 0
        return new(s, u, labels === nothing ? nothing : string.(collect(labels)))
    end
end

Base.size(s::SignPattern) = size(s.S)
Base.size(s::SignPattern, d) = size(s.S, d)

function Base.show(io::IO, s::SignPattern)
    print(
        io, "SignPattern(", size(s, 1), " variables, ",
        count(!iszero, s.S) + count(s.unknown), " links"
    )
    any(s.unknown) && print(io, ", ", count(s.unknown), " of unknown sign")
    return print(io, ")")
end

# A matrix with pattern `s` and magnitudes uniform on (0, 1). The magnitudes are drawn first,
# so a pattern without unknown links consumes the random stream exactly as `S .* rand(...)`.
function _draw(rng::AbstractRNG, s::SignPattern)
    M = rand(rng, size(s.S)...)
    J = s.S .* M
    if any(s.unknown)
        k = findall(s.unknown)
        J[k] .= M[k] .* ifelse.(rand(rng, Bool, length(k)), 1.0, -1.0)
    end
    return J
end

"""
    quasi_sign_stability([rng], s::SignPattern; samples = 10_000)

The fraction of matrices with sign pattern `s` and magnitudes uniform on (0, 1) that are
stable (every eigenvalue with negative real part): quasi-sign-stability (Allesina & Pascual
2008). Links of unknown sign take either sign with equal probability. Returns
`(fraction, se)`.
"""
function quasi_sign_stability(rng::AbstractRNG, s::SignPattern; samples::Integer = 10_000)
    stable = count(_ -> maximum(real, eigvals(_draw(rng, s))) < 0, 1:samples)
    p = stable / samples
    return (fraction = p, se = sqrt(p * (1 - p) / samples))
end
function quasi_sign_stability(s::SignPattern; kwargs...)
    return quasi_sign_stability(Random.default_rng(), s; kwargs...)
end

"""
    press_sign_determinacy([rng], s::SignPattern; samples = 10_000)

Qualitative press-perturbation analysis (Dambacher et al. 2003; the simulation approach of
QPress): draw matrices with sign pattern `s` and magnitudes uniform on (0, 1), keep the stable
ones, and for each compute the equilibrium response to a sustained increase in each
variable's growth, `−J⁻¹`. Returns `(sign, determinacy, stable, labels)`: the most common
sign of each response (row: responding variable, column: pressed variable; 0 when the
response is structurally zero, below 1e-10 of the largest), the fraction of stable draws with
that outcome, the fraction of draws that were stable, and the pattern's labels.
"""
function press_sign_determinacy(rng::AbstractRNG, s::SignPattern; samples::Integer = 10_000)
    n = size(s, 1)
    pos, neg, kept = zeros(Int, n, n), zeros(Int, n, n), 0
    for _ in 1:samples
        J = _draw(rng, s)
        maximum(real, eigvals(J)) < 0 || continue
        R = -inv(J)
        tol = 1.0e-10 * maximum(abs, R)
        pos .+= R .> tol
        neg .+= R .< -tol
        kept += 1
    end
    kept == 0 && return (
        sign = zeros(Int8, n, n), determinacy = fill(NaN, n, n), stable = 0.0,
        labels = s.labels,
    )
    zero_ = kept .- pos .- neg
    sgn = [
        zero_[i] ≥ max(pos[i], neg[i]) ? Int8(0) : Int8(sign(pos[i] - neg[i]))
            for i in CartesianIndices(pos)
    ]
    det = max.(pos, neg, zero_) ./ kept
    return (sign = sgn, determinacy = det, stable = kept / samples, labels = s.labels)
end
function press_sign_determinacy(s::SignPattern; kwargs...)
    return press_sign_determinacy(Random.default_rng(), s; kwargs...)
end

"""
    sign_dual_conjugacy(S1::SignPattern, S2::SignPattern)
        -> (is_dual, signs, D, flipped_indices, press_sign_map)

Test whether two sign patterns are **diagonally sign-conjugate**, i.e., whether there exists
a diagonal sign matrix ``D = \\operatorname{diag}(d_1, \\dots, d_n)`` with
``d_i \\in \\{-1, +1\\}`` such that ``D S_1 D = S_2`` (and `S1.unknown == S2.unknown`).

Diagonally sign-conjugate Jacobians share identical eigenvalues, identical
[`quasi_sign_stability`](@ref), and identical magnitude distributions of ``-J^{-1}``, but
flip the signs of press responses according to ``(-J_2^{-1})_{ij} = d_i d_j (-J_1^{-1})_{ij}``
— for instance, Holt's shared-enemy apparent competition is the exact diagonal sign-dual
(`d = [+1, +1, -1]`) of shared-resource exploitative competition, inverting every response
to pressing the shared pool.

Runs in ``O(n^2)`` time via graph 2-colouring of off-diagonal sign ratios. Returns:
- `is_dual::Bool`: whether such a `D` exists;
- `signs::Union{Nothing, Vector{Int8}}`: the sign vector `d` (with `+1` on the first node of
  each connected component), or `nothing` if not dual;
- `D::Union{Nothing, Diagonal{Int8, Vector{Int8}}}`: `Diagonal(signs)`, or `nothing`;
- `flipped_indices::Vector{Int}`: indices with `signs[i] == -1`;
- `press_sign_map::Union{Nothing, Matrix{Int8}}`: `signs * signs'` giving the entrywise
  sign multiplier between `-J_1⁻¹` and `-J_2⁻¹` (or `nothing`).
"""
function sign_dual_conjugacy(S1::SignPattern, S2::SignPattern)
    n = size(S1, 1)
    no_dual = (
        is_dual = false,
        signs = nothing,
        D = nothing,
        flipped_indices = Int[],
        press_sign_map = nothing,
    )
    size(S2) == (n, n) || return no_dual
    S1.unknown == S2.unknown || return no_dual

    A, B = S1.S, S2.S
    for i in 1:n
        A[i, i] == B[i, i] || return no_dual
    end
    for i in 1:n, j in 1:n
        (A[i, j] == 0) == (B[i, j] == 0) || return no_dual
    end

    # Build undirected edge constraints: for every nonzero (i, j) with i != j,
    # d[i] * d[j] must equal ratio = A[i, j] * B[i, j] ∈ {-1, +1}.
    d = zeros(Int8, n)
    queue = Int[]
    for start in 1:n
        d[start] != 0 && continue
        d[start] = Int8(1)
        empty!(queue)
        push!(queue, start)
        head = 1
        while head <= length(queue)
            u = queue[head]
            head += 1
            for v in 1:n
                v == u && continue
                has_uv = A[u, v] != 0
                has_vu = A[v, u] != 0
                (has_uv || has_vu) || continue
                ratio = has_uv ? Int8(A[u, v] * B[u, v]) : Int8(A[v, u] * B[v, u])
                if has_uv && has_vu && Int8(A[v, u] * B[v, u]) != ratio
                    return no_dual
                end
                expected = Int8(d[u] * ratio)
                if d[v] == 0
                    d[v] = expected
                    push!(queue, v)
                elseif d[v] != expected
                    return no_dual
                end
            end
        end
    end

    # Final exact verification
    Dmat = Diagonal(d)
    for i in 1:n, j in 1:n
        Int8(d[i]) * A[i, j] * Int8(d[j]) == B[i, j] || return no_dual
    end

    return (
        is_dual = true,
        signs = d,
        D = Dmat,
        flipped_indices = findall(==(Int8(-1)), d),
        press_sign_map = Int8.(d * d'),
    )
end
