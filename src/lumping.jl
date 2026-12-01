# Compositional spectral analysis, stochastic environments, and measure-weighted lumping
# (Phase D Wave 1 — Bridge 2; 100% Catlab-free per ADR 0009).

function _as_square_float_matrix(M::AbstractMatrix, name::AbstractString)
    checksquare(M, name)
    T = eltype(M) <: Complex ? ComplexF64 : Float64
    return Matrix{T}(M)
end

function _validate_stochastic_env(As::AbstractVector{<:AbstractMatrix},
                                  probs::AbstractVector{<:Real})
    isempty(As) && throw(ArgumentError("As must be non-empty"))
    length(As) == length(probs) ||
        throw(ArgumentError("length(As) = $(length(As)) must equal length(probs) = $(length(probs))"))
    n = checksquare(first(As), "As[1]")
    n > 0 || throw(ArgumentError("matrices in As must be non-empty"))
    mats = Vector{Matrix{Float64}}(undef, length(As))
    for (k, A) in enumerate(As)
        size(A) == (n, n) ||
            throw(ArgumentError("all matrices in As must be $n × $n; As[$k] has size $(size(A))"))
        M = Matrix{Float64}(A)
        all(isfinite, M) || throw(ArgumentError("As[$k] contains non-finite entries"))
        mats[k] = M
    end
    p = Vector{Float64}(undef, length(probs))
    for (k, pk) in enumerate(probs)
        v = Float64(pk)
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("probabilities must be finite and nonnegative, got probs[$k] = $pk"))
        p[k] = v
    end
    s = sum(p)
    isapprox(s, 1.0; atol=1e-8) ||
        throw(ArgumentError("probabilities must sum to 1, got sum(probs) = $s"))
    p ./= s
    return mats, p, n
end

function _validate_partition(groups::AbstractVector{<:AbstractVector{<:Integer}},
                             weights::AbstractVector{<:Real})
    n = length(weights)
    n > 0 || throw(ArgumentError("weights must be non-empty"))
    isempty(groups) && throw(ArgumentError("groups must be non-empty"))

    w = Vector{Float64}(undef, n)
    for (i, wi) in enumerate(weights)
        v = Float64(wi)
        (isfinite(v) && v >= 0.0) ||
            throw(ArgumentError("weights must be finite and nonnegative, got weights[$i] = $wi"))
        w[i] = v
    end

    seen = falses(n)
    parsed = Vector{Vector{Int}}(undef, length(groups))
    for (g_idx, grp) in enumerate(groups)
        isempty(grp) && throw(ArgumentError("group $g_idx is empty"))
        g_vec = Vector{Int}(undef, length(grp))
        g_weight = 0.0
        for (pos, raw_i) in enumerate(grp)
            i = Int(raw_i)
            (1 <= i <= n) ||
                throw(ArgumentError("group $g_idx contains out-of-range index $i for n = $n"))
            seen[i] &&
                throw(ArgumentError("index $i appears more than once across groups"))
            seen[i] = true
            g_vec[pos] = i
            g_weight += w[i]
        end
        g_weight > 0.0 ||
            throw(ArgumentError("group $g_idx has zero total weight"))
        parsed[g_idx] = g_vec
    end

    all(seen) ||
        throw(ArgumentError("groups must partition 1:$n; missing indices $(findall(!, seen))"))
    return parsed, w
end

# ---------------------------------------------------------------------------
# Kronecker & stratified spectra
# ---------------------------------------------------------------------------

"""
    kronecker_spectrum(A_local::AbstractMatrix, D::AbstractMatrix; continuous = false) -> Vector{ComplexF64}

Compute the exact factored spectrum of a homogeneously stratified operator without forming
the dense Kronecker matrix:

- Discrete time (`continuous = false`): eigenvalues of `kron(D, A_local)`, equal to
  `{μ * λ for μ in eigvals(D), λ in eigvals(A_local)}`.
- Continuous time (`continuous = true`): eigenvalues of the Kronecker sum
  `kron(D, I) + kron(I, A_local)`, equal to
  `{μ + λ for μ in eigvals(D), λ in eigvals(A_local)}`.

Both `A_local` and `D` must be square matrices. Exact algebraic multiplicities are preserved
via Schur triangularisation even when `A_local` or `D` is non-diagonalisable.
"""
function kronecker_spectrum(A_local::AbstractMatrix, D::AbstractMatrix;
                            continuous::Bool=false)
    A = _as_square_float_matrix(A_local, "A_local")
    Dm = _as_square_float_matrix(D, "D")
    (isempty(A) || isempty(Dm)) && return ComplexF64[]
    vals_A = ComplexF64.(eigvals(A))
    vals_D = ComplexF64.(eigvals(Dm))
    spec = Vector{ComplexF64}(undef, length(vals_D) * length(vals_A))
    idx = 0
    if continuous
        for μ in vals_D, λ in vals_A
            idx += 1
            spec[idx] = μ + λ
        end
    else
        for μ in vals_D, λ in vals_A
            idx += 1
            spec[idx] = μ * λ
        end
    end
    return spec
end

"""
    stratified_growth_rate(A_local::AbstractMatrix, D::AbstractMatrix; continuous = false) -> Float64

Exact leading asymptotic growth rate of a homogeneously stratified projection operator,
computed from the factored spectra of `A_local` and `D` and matching [`growth_rate`](@ref):

- Discrete time (`continuous = false`): spectral radius `ρ(D ⊗ A_local) = ρ(D) * ρ(A_local)`,
  matching `growth_rate(ProjectionMatrix(kron(D, A_local)))`.
- Continuous time (`continuous = true`): spectral abscissa
  `α(D ⊕ A_local) = α(D) + α(A_local)`, matching
  `growth_rate(Generator(kron(D, I) + kron(I, A_local)))`.
"""
function stratified_growth_rate(A_local::AbstractMatrix, D::AbstractMatrix;
                                continuous::Bool=false)
    A = _as_square_float_matrix(A_local, "A_local")
    Dm = _as_square_float_matrix(D, "D")
    (isempty(A) || isempty(Dm)) && throw(ArgumentError("A_local and D must be non-empty"))
    if continuous
        return Float64(spectral_abscissa(Dm) + spectral_abscissa(A))
    else
        return Float64(spectral_radius(Dm) * spectral_radius(A))
    end
end

"""
    stratified_resilience(A_local::AbstractMatrix, D::AbstractMatrix; continuous = true) -> Float64

Exact asymptotic resilience of a homogeneously stratified equilibrium Jacobian, computed
from the factored spectra of `A_local` and `D` and matching [`resilience`](@ref)'s sign
convention (larger is more resilient; negative is unstable):

- Continuous time (`continuous = true`, default): `−α(D ⊕ A_local) = −(α(D) + α(A_local))`,
  matching `resilience(ContinuousJacobian(kron(D, I) + kron(I, A_local)))`.
- Discrete time (`continuous = false`): `−log(ρ(D ⊗ A_local)) = −log(ρ(D) * ρ(A_local))`,
  matching `resilience(DiscreteJacobian(kron(D, A_local)))`.
"""
function stratified_resilience(A_local::AbstractMatrix, D::AbstractMatrix;
                               continuous::Bool=true)
    A = _as_square_float_matrix(A_local, "A_local")
    Dm = _as_square_float_matrix(D, "D")
    (isempty(A) || isempty(Dm)) && throw(ArgumentError("A_local and D must be non-empty"))
    if continuous
        return Float64(-(spectral_abscissa(Dm) + spectral_abscissa(A)))
    else
        return Float64(-log(spectral_radius(Dm) * spectral_radius(A)))
    end
end

# ---------------------------------------------------------------------------
# Stochastic environments: Tuljapurkar & Furstenberg–Kesten
# ---------------------------------------------------------------------------

"""
    tuljapurkar_growth_rate(As::AbstractVector{<:AbstractMatrix}, probs::AbstractVector{<:Real}) -> NamedTuple

Small-noise Tuljapurkar (1982) approximation to the stochastic growth rate of an i.i.d.
random environment selecting projection matrix `As[k]` with probability `probs[k]`.

Computes the mean matrix `Ā = Σ_k p_k A_k`, its positive real dominant eigenvalue `λ₀`,
dominant right and left eigenvectors `w` and `v` normalised so `vᵀ w = 1`, small-noise
environmental variance

    τ² = Σ_k p_k (vᵀ (A_k - Ā) w)²,

and the approximation `log λ_s ≈ log λ₀ − τ² / (2 λ₀²)`.

Returns a `NamedTuple` with fields `(log_lambda_0, log_lambda_tuljapurkar,
lambda_tuljapurkar, tau_squared)`.
"""
function tuljapurkar_growth_rate(As::AbstractVector{<:AbstractMatrix},
                                 probs::AbstractVector{<:Real})
    mats, p, n = _validate_stochastic_env(As, probs)
    Abar = zeros(Float64, n, n)
    for k in eachindex(mats)
        @. Abar += p[k] * mats[k]
    end

    F = eigen(Abar)
    idx_r = argmax(real.(F.values))
    λ0_raw = F.values[idx_r]
    λ0 = real(λ0_raw)
    (λ0 > 0.0 && abs(imag(λ0_raw)) <= 1e-8 * max(1.0, λ0)) ||
        throw(ArgumentError("mean matrix must have a positive real dominant eigenvalue, got $λ0_raw"))

    G = eigen(Matrix(Abar'))
    idx_l = argmin(abs.(G.values .- λ0_raw))

    w = real.(F.vectors[:, idx_r])
    v = real.(G.vectors[:, idx_l])
    if sum(w) < 0.0
        w = -w
    end
    wnorm = norm(w)
    wnorm > 0.0 && (w ./= wnorm)

    vw = dot(v, w)
    abs(vw) > 1e-12 ||
        throw(ArgumentError("dominant eigenvalue λ₀ = $λ0 is defective or nearly defective (vᵀw = $vw)"))
    v ./= vw

    Abar_w = Abar * w
    tau_sq = 0.0
    for k in eachindex(mats)
        d = dot(v, mats[k] * w .- Abar_w)
        tau_sq += p[k] * d * d
    end

    log_λ0 = log(λ0)
    log_λ_tulj = log_λ0 - tau_sq / (2.0 * λ0 * λ0)
    return (log_lambda_0=log_λ0,
            log_lambda_tuljapurkar=log_λ_tulj,
            lambda_tuljapurkar=exp(log_λ_tulj),
            tau_squared=tau_sq)
end

"""
    furstenberg_kesten([rng], As::AbstractVector{<:AbstractMatrix}, probs::AbstractVector{<:Real};
                       steps = 20_000, burnin = 1_000, batches = 20) -> NamedTuple

Monte Carlo estimator of the leading Furstenberg–Kesten Lyapunov exponent `log λ_s` of an
i.i.d. random matrix product drawing `As[k]` with probability `probs[k]`, using normalised
state-vector propagation after `burnin` relaxation steps and `batches` contiguous batch
means to estimate the standard error `se` under projective autocorrelation.

Returns a `NamedTuple` with fields `(log_lambda_s, lambda_s, se)`.
"""
function furstenberg_kesten(rng::AbstractRNG,
                            As::AbstractVector{<:AbstractMatrix},
                            probs::AbstractVector{<:Real};
                            steps::Integer=20_000,
                            burnin::Integer=1_000,
                            batches::Integer=20)
    mats, p, n = _validate_stochastic_env(As, probs)
    steps >= 1 || throw(ArgumentError("steps must be >= 1, got $steps"))
    burnin >= 0 || throw(ArgumentError("burnin must be >= 0, got $burnin"))
    batches >= 1 || throw(ArgumentError("batches must be >= 1, got $batches"))

    n_mats = length(mats)
    cdf = cumsum(p)
    cdf[end] = 1.0

    u = fill(1.0 / sqrt(Float64(n)), n)
    u_next = Vector{Float64}(undef, n)

    for _ in 1:burnin
        k = min(searchsortedfirst(cdf, rand(rng)), n_mats)
        mul!(u_next, mats[k], u)
        s = norm(u_next)
        s == 0.0 && return (log_lambda_s=-Inf, lambda_s=0.0, se=0.0)
        @. u = u_next / s
    end

    n_steps = Int(steps)
    B = min(Int(batches), n_steps)
    batch_means = Vector{Float64}(undef, B)
    total_log_growth = 0.0

    for b in 1:B
        t_start = ((b - 1) * n_steps) ÷ B + 1
        t_end = (b * n_steps) ÷ B
        batch_sum = 0.0
        for _ in t_start:t_end
            k = min(searchsortedfirst(cdf, rand(rng)), n_mats)
            mul!(u_next, mats[k], u)
            s = norm(u_next)
            s == 0.0 && return (log_lambda_s=-Inf, lambda_s=0.0, se=0.0)
            batch_sum += log(s)
            @. u = u_next / s
        end
        total_log_growth += batch_sum
        batch_means[b] = batch_sum / (t_end - t_start + 1)
    end

    log_λs = total_log_growth / n_steps
    se = if B < 2
        NaN
    else
        mean_b = sum(batch_means) / B
        var_b = sum((m - mean_b)^2 for m in batch_means) / (B - 1)
        sqrt(var_b / B)
    end
    return (log_lambda_s=log_λs,
            lambda_s=exp(log_λs),
            se=se)
end

function furstenberg_kesten(As::AbstractVector{<:AbstractMatrix},
                            probs::AbstractVector{<:Real}; kwargs...)
    return furstenberg_kesten(Random.default_rng(), As, probs; kwargs...)
end

# ---------------------------------------------------------------------------
# Measure-weighted coarsening, Perron–Frobenius invariance & lumpability bounds
# ---------------------------------------------------------------------------

"""
    LumpingBound

Diagnostic bundle returned by [`lumping_error`](@ref) for a measure-weighted state-space
lumping `A_coarse = S A W_π`:

- `coarse_matrix::Matrix{Float64}`: coarsened operator `S A W_π`.
- `fine_lambda::Float64`: spectral radius `ρ(A)` of the fine operator.
- `coarse_lambda::Float64`: spectral radius `ρ(A_coarse)` of the coarsened operator.
- `lambda_error::Float64`: `|ρ(A_coarse) − ρ(A)|`.
- `kemeny_snell_defect::Float64`: strong lumpability defect `‖S A (I − W_π S)‖_p`.
- `bauer_fike_bound::Float64`: Bauer–Fike spectral perturbation bound for the minimal
  strongly-lumpable perturbation `A_lump = A − W_π S A (I − W_π S)`.
- `exact_pf_invariant::Bool`: whether `A` is nonnegative and `weights` is a right
  Perron–Frobenius eigenvector of `A`, guaranteeing `A_coarse (S π) = λ_fine (S π)` and
  exact preservation of the spectral radius.
- `groups::Vector{Vector{Int}}`: partition of fine indices `1:n`.
- `weights::Vector{Float64}`: nonnegative state weights `π` with positive group sums.
"""
struct LumpingBound
    coarse_matrix::Matrix{Float64}
    fine_lambda::Float64
    coarse_lambda::Float64
    lambda_error::Float64
    kemeny_snell_defect::Float64
    bauer_fike_bound::Float64
    exact_pf_invariant::Bool
    groups::Vector{Vector{Int}}
    weights::Vector{Float64}
end

const _LUMPING_BOUND_FIELDS = (:coarse_matrix, :fine_lambda, :coarse_lambda, :lambda_error,
                               :kemeny_snell_defect, :bauer_fike_bound, :exact_pf_invariant,
                               :groups, :weights)

function Base.:(==)(a::LumpingBound, b::LumpingBound)
    return all(getfield(a, f) == getfield(b, f) for f in _LUMPING_BOUND_FIELDS)
end

function Base.hash(lb::LumpingBound, h::UInt)
    for f in _LUMPING_BOUND_FIELDS
        h = hash(getfield(lb, f), h)
    end
    return h
end

function Base.show(io::IO, lb::LumpingBound)
    print(io, "LumpingBound(", length(lb.weights), " -> ", length(lb.groups),
          " states, lambda_error=", lb.lambda_error,
          ", kemeny_snell_defect=", lb.kemeny_snell_defect,
          ", exact_pf_invariant=", lb.exact_pf_invariant, ")")
    return nothing
end

"""
    lumping_matrices(groups, weights) -> Tuple{Matrix{Float64}, Matrix{Float64}}

Construct the aggregation matrix `S` (`m × n`, `S[g, i] = 1` for `i ∈ groups[g]`) and
measure-weighted prolongation matrix `W_π` (`n × m`, `W_π[i, g] = π_i / Σ_{j ∈ g} π_j` for
`i ∈ groups[g]`), satisfying `S * W_π == I_m` and `W_π * S * π == π`.

`groups` must partition `1:length(weights)` into non-empty disjoint groups, and `weights`
must be finite and nonnegative with strictly positive weight in every group.
"""
function lumping_matrices(groups::AbstractVector{<:AbstractVector{<:Integer}},
                          weights::AbstractVector{<:Real})
    parsed, w = _validate_partition(groups, weights)
    m = length(parsed)
    n = length(w)
    S = zeros(Float64, m, n)
    W = zeros(Float64, n, m)
    for (g_idx, grp) in enumerate(parsed)
        z = sum(w[i] for i in grp)
        for i in grp
            S[g_idx, i] = 1.0
            W[i, g_idx] = w[i] / z
        end
    end
    return S, W
end

"""
    coarsen_operator(A::AbstractMatrix, groups, weights = ones(size(A, 1))) -> Matrix{Float64}

Return the measure-weighted coarsened operator `A_coarse = S * A * W_π`, where `(S, W_π) =
lumping_matrices(groups, weights)`.
"""
function coarsen_operator(A::AbstractMatrix,
                          groups::AbstractVector{<:AbstractVector{<:Integer}},
                          weights::AbstractVector{<:Real}=ones(size(A, 1)))
    n = checksquare(A, "A")
    length(weights) == n ||
        throw(ArgumentError("length(weights) = $(length(weights)) must match size(A, 1) = $n"))
    S, W = lumping_matrices(groups, weights)
    return S * Matrix{Float64}(A) * W
end

"""
    kemeny_snell_defect(A::AbstractMatrix, groups, weights; p = Inf) -> Float64
    kemeny_snell_defect(A::AbstractMatrix, groups; p = Inf) -> Float64

Exact Kemeny–Snell strong lumpability defect `‖S A (I − W_π S)‖_p` (induced matrix
`p`-norm) for column-acting operators `x_{t+1} = A x_t`. The defect vanishes if and only if
every column in the same group has identical lumped column sums (`S A = A_coarse S`).

The 2-argument form uses uniform weights `ones(size(A, 1))`.
"""
function kemeny_snell_defect(A::AbstractMatrix,
                             groups::AbstractVector{<:AbstractVector{<:Integer}},
                             weights::AbstractVector{<:Real};
                             p::Real=Inf)
    n = checksquare(A, "A")
    length(weights) == n ||
        throw(ArgumentError("length(weights) = $(length(weights)) must match size(A, 1) = $n"))
    S, W = lumping_matrices(groups, weights)
    SA = S * Matrix{Float64}(A)
    defect_mat = SA - (SA * W) * S
    return Float64(opnorm(defect_mat, p))
end

function kemeny_snell_defect(A::AbstractMatrix,
                             groups::AbstractVector{<:AbstractVector{<:Integer}};
                             p::Real=Inf)
    return kemeny_snell_defect(A, groups, ones(size(A, 1)); p=p)
end

"""
    bauer_fike_bound(A::AbstractMatrix, E::AbstractMatrix; p = 2) -> Float64

Bauer–Fike spectral perturbation bound `κ_p(V) * ‖E‖_p` for a diagonalisable matrix
`A = V Λ V⁻¹` perturbed to `A + E`: every eigenvalue `μ` of `A + E` lies within
`bauer_fike_bound(A, E; p)` of some eigenvalue `λ` of `A`.

Returns `Inf` when `A` is non-diagonalisable or its eigenvector matrix `V` is numerically
singular.
"""
function bauer_fike_bound(A::AbstractMatrix, E::AbstractMatrix; p::Real=2)
    n = checksquare(A, "A")
    checksquare(E, "E")
    size(E) == (n, n) ||
        throw(ArgumentError("E must have the same size as A: got $(size(E)) vs $(size(A))"))
    n == 0 && return 0.0

    A_mat = _as_square_float_matrix(A, "A")
    E_mat = _as_square_float_matrix(E, "E")
    normE = Float64(opnorm(E_mat, p))

    F = eigen(A_mat)
    V = F.vectors
    sv = svdvals(V)
    if isempty(sv) || sv[1] == 0.0
        return Inf
    end
    # Detect defective / non-diagonalisable matrices (including 2x2 and higher Jordan blocks)
    rank_tol = max(n, 1) * sqrt(eps(Float64)) * 1e-4 * sv[1]
    if sv[end] <= rank_tol
        return Inf
    end

    cond_p = if p == 2
        sv[1] / sv[end]
    else
        F_lu = lu(V; check=false)
        issuccess(F_lu) || return Inf
        Vinv = inv(F_lu)
        Float64(opnorm(V, p) * opnorm(Vinv, p))
    end
    isfinite(cond_p) || return Inf
    normE == 0.0 && return 0.0
    return Float64(cond_p * normE)
end

"""
    lumping_error(A::AbstractMatrix, groups, weights = ones(size(A, 1));
                  p = 2, pf_tol = 1e-10) -> LumpingBound

Analyse measure-weighted lumping `A_coarse = S A W_π` of a square operator `A` and return a
[`LumpingBound`](@ref):

- Computes `fine_lambda = ρ(A)`, `coarse_lambda = ρ(A_coarse)`, and
  `lambda_error = |coarse_lambda − fine_lambda|`.
- Computes `kemeny_snell_defect = ‖S A (I − W_π S)‖_p`.
- Computes `bauer_fike_bound` for the minimal strongly-lumpable perturbation
  `E = −W_π S A (I − W_π S)`, for which `A_lump = A + E` satisfies `S A_lump = A_coarse S`
  and hence `σ(A_coarse) ⊆ σ(A + E)` (vanishing identically when `A` is strongly lumpable).
- Checks `exact_pf_invariant`: whether `A` is nonnegative and `weights` is a right
  Perron–Frobenius eigenvector of `A` within `pf_tol`, which guarantees
  `A_coarse (S π) = λ_fine (S π)` and `ρ(A_coarse) == ρ(A)` identically.
"""
function lumping_error(A::AbstractMatrix,
                       groups::AbstractVector{<:AbstractVector{<:Integer}},
                       weights::AbstractVector{<:Real}=ones(size(A, 1));
                       p::Real=2,
                       pf_tol::Real=1e-10)
    n = checksquare(A, "A")
    length(weights) == n ||
        throw(ArgumentError("length(weights) = $(length(weights)) must match size(A, 1) = $n"))
    parsed, w = _validate_partition(groups, weights)
    A_mat = Matrix{Float64}(A)
    S, W = lumping_matrices(parsed, w)

    SA = S * A_mat
    A_coarse = SA * W
    defect_mat = SA - A_coarse * S
    ks_defect = Float64(opnorm(defect_mat, p))

    fine_λ = Float64(spectral_radius(A_mat))
    coarse_λ = Float64(spectral_radius(A_coarse))
    λ_err = abs(coarse_λ - fine_λ)

    # Minimal strongly-lumpable perturbation: A_lump = A - W * defect_mat satisfies
    # S * A_lump = A_coarse * S, so σ(A_coarse) ⊆ σ(A_lump) = σ(A + E_lump).
    E_lump = -(W * defect_mat)
    bf_bound = bauer_fike_bound(A_mat, E_lump; p=p)

    scale = max(1.0, fine_λ)
    w_norm = norm(w)
    pf_residual = w_norm > 0.0 ? norm(A_mat * w .- fine_λ .* w) / (scale * w_norm) : Inf
    exact_pf = all(>=(0.0), A_mat) && pf_residual <= pf_tol && λ_err <= pf_tol * scale

    return LumpingBound(A_coarse, fine_λ, coarse_λ, λ_err, ks_defect, bf_bound,
                        exact_pf, parsed, w)
end

function _json_safe(lb::LumpingBound)
    return Dict{String,Any}("fine_lambda" => lb.fine_lambda,
                            "coarse_lambda" => lb.coarse_lambda,
                            "lambda_error" => lb.lambda_error,
                            "kemeny_snell_defect" => lb.kemeny_snell_defect,
                            "bauer_fike_bound" => lb.bauer_fike_bound,
                            "exact_pf_invariant" => lb.exact_pf_invariant,
                            "groups" => _json_safe(lb.groups),
                            "weights" => _json_safe(lb.weights))
end

"""
    derivation_events(lb::LumpingBound; fine_model = :fine, coarse_model = :coarse, note = "") -> Vector{DerivationEvent}

Emit a `:coarsen` [`DerivationEvent`](@ref) recording the measure-weighted lumping `lb`,
with `error_bound = lb.kemeny_snell_defect` and full structural witness.
"""
function derivation_events(lb::LumpingBound;
                           fine_model::Symbol=:fine,
                           coarse_model::Symbol=:coarse,
                           note::AbstractString="")
    witness = Dict{Symbol,Any}(:groups => [copy(g) for g in lb.groups],
                               :weights => copy(lb.weights),
                               :fine_lambda => lb.fine_lambda,
                               :coarse_lambda => lb.coarse_lambda,
                               :lambda_error => lb.lambda_error,
                               :kemeny_snell_defect => lb.kemeny_snell_defect,
                               :bauer_fike_bound => lb.bauer_fike_bound,
                               :exact_pf_invariant => lb.exact_pf_invariant)
    summary_note = isempty(note) ?
                   "measure-weighted lumping ($(length(lb.weights)) -> $(length(lb.groups)) states; " *
                   "kemeny_snell_defect=$(lb.kemeny_snell_defect), lambda_error=$(lb.lambda_error), " *
                   "exact_pf_invariant=$(lb.exact_pf_invariant))" :
                   String(note)
    eb = (isfinite(lb.kemeny_snell_defect) && lb.kemeny_snell_defect >= 0.0) ?
         lb.kemeny_snell_defect : nothing
    ev = DerivationEvent(:coarsen, coarse_model;
                         inputs=Symbol[fine_model],
                         witness=witness,
                         verification=:checked_runtime,
                         error_bound=eb,
                         note=summary_note)
    return DerivationEvent[ev]
end

"""
    derivation_ledger(lb::LumpingBound; fine_model = :fine, coarse_model = :coarse, note = "") -> ModelLedger

Wrap [`derivation_events(lb)`](@ref) in a [`ModelLedger`](@ref) for `coarse_model`.
"""
function derivation_ledger(lb::LumpingBound;
                           fine_model::Symbol=:fine,
                           coarse_model::Symbol=:coarse,
                           note::AbstractString="")
    evs = derivation_events(lb; fine_model=fine_model, coarse_model=coarse_model, note=note)
    meta = Dict{Symbol,Any}(:source => :lumping_bound,
                            :n_fine => length(lb.weights),
                            :n_coarse => length(lb.groups),
                            :exact_pf_invariant => lb.exact_pf_invariant)
    return ModelLedger(coarse_model, evs, meta)
end
