using Random: MersenneTwister

@testset "Kronecker & stratified spectra (Bridge 2)" begin
    # Discrete-time non-symmetric local projection & spatial dispersal matrices
    A_local = [
        0.0 2.4 1.1;
        0.5 0.1 0.0;
        0.0 0.4 0.2
    ]
    D_disc = [
        0.7 0.2 0.0 0.1;
        0.2 0.6 0.2 0.0;
        0.0 0.2 0.7 0.1;
        0.1 0.0 0.1 0.8
    ]

    spec_disc = kronecker_spectrum(A_local, D_disc; continuous = false)
    dense_disc = ComplexF64.(eigvals(kron(D_disc, A_local)))
    @test spec_disc isa Vector{ComplexF64}
    @test length(spec_disc) == size(A_local, 1) * size(D_disc, 1)
    sort_key(z) = (round(real(z); digits = 10), round(imag(z); digits = 10))
    @test maximum(abs.(sort(spec_disc; by = sort_key) .- sort(dense_disc; by = sort_key))) <
        1.0e-12

    # stratified_growth_rate matches ResilienceCore.growth_rate(ProjectionMatrix(...))
    dense_proj = ProjectionMatrix(kron(D_disc, A_local))
    @test abs(
        stratified_growth_rate(A_local, D_disc; continuous = false) -
            growth_rate(dense_proj)
    ) < 1.0e-12

    # Discrete-time stratified resilience matches ResilienceCore.resilience(DiscreteJacobian(...))
    J_disc_stable = [0.4 0.2; -0.1 0.5]
    J_disc_unstable = [1.2 0.1; 0.0 0.8]
    D_sub = [0.8 0.15; 0.15 0.8]
    @test abs(
        stratified_resilience(J_disc_stable, D_sub; continuous = false) -
            resilience(DiscreteJacobian(kron(D_sub, J_disc_stable)))
    ) < 1.0e-12
    @test stratified_resilience(J_disc_stable, D_sub; continuous = false) > 0
    @test abs(
        stratified_resilience(J_disc_unstable, D_sub; continuous = false) -
            resilience(DiscreteJacobian(kron(D_sub, J_disc_unstable)))
    ) < 1.0e-12
    @test stratified_resilience(J_disc_unstable, D_sub; continuous = false) < 0

    # Continuous-time Kronecker sum: kron(D, I) + kron(I, A_local)
    Q_local = [
        -0.6 0.4 0.1;
        0.3 -0.5 0.2;
        0.0 0.3 -0.4
    ]
    D_lap = [
        -0.3 0.2 0.1 0.0;
        0.2 -0.4 0.1 0.1;
        0.1 0.1 -0.3 0.1;
        0.0 0.1 0.1 -0.2
    ]
    nA, nD = size(Q_local, 1), size(D_lap, 1)
    dense_sum = kron(D_lap, Matrix{Float64}(I, nA, nA)) +
        kron(Matrix{Float64}(I, nD, nD), Q_local)

    spec_cont = kronecker_spectrum(Q_local, D_lap; continuous = true)
    dense_cont = ComplexF64.(eigvals(dense_sum))
    @test length(spec_cont) == nA * nD
    @test maximum(abs.(sort(spec_cont; by = sort_key) .- sort(dense_cont; by = sort_key))) <
        1.0e-12

    # stratified_growth_rate matches ResilienceCore.growth_rate(Generator(...))
    @test abs(
        stratified_growth_rate(Q_local, D_lap; continuous = true) -
            growth_rate(Generator(dense_sum))
    ) < 1.0e-12

    # Continuous-time stratified resilience matches ResilienceCore.resilience(ContinuousJacobian(...))
    J_cont_stable = [-1.0 0.8 0.0; -0.5 -0.4 0.2; 0.0 -0.1 -0.7]
    J_cont_unstable = [0.3 0.2 0.0; 0.0 -0.5 0.1; 0.0 0.0 -0.4]
    dense_J_stable = kron(D_lap, Matrix{Float64}(I, 3, 3)) +
        kron(Matrix{Float64}(I, 4, 4), J_cont_stable)
    dense_J_unstable = kron(D_lap, Matrix{Float64}(I, 3, 3)) +
        kron(Matrix{Float64}(I, 4, 4), J_cont_unstable)

    @test abs(
        stratified_resilience(J_cont_stable, D_lap; continuous = true) -
            resilience(ContinuousJacobian(dense_J_stable))
    ) < 1.0e-12
    @test stratified_resilience(J_cont_stable, D_lap; continuous = true) > 0
    # Conservative Laplacian (spectral abscissa 0) preserves local resilience
    @test abs(
        stratified_resilience(J_cont_stable, D_lap; continuous = true) -
            resilience(ContinuousJacobian(J_cont_stable))
    ) < 1.0e-12
    @test abs(
        stratified_resilience(J_cont_unstable, D_lap; continuous = true) -
            resilience(ContinuousJacobian(dense_J_unstable))
    ) < 1.0e-12
    @test stratified_resilience(J_cont_unstable, D_lap; continuous = true) < 0

    # Non-diagonalisable (defective) factor matrices preserve exact algebraic multiplicities
    J_def = [2.0 1.0; 0.0 2.0]
    D_def = [0.5 1.0; 0.0 0.5]
    @test all(
        z -> isapprox(z, 1.0; atol = 1.0e-12),
        kronecker_spectrum(J_def, D_def; continuous = false)
    )
    @test all(
        z -> isapprox(z, 2.5; atol = 1.0e-12),
        kronecker_spectrum(J_def, D_def; continuous = true)
    )

    # Validation & empty edge cases
    @test isempty(kronecker_spectrum(zeros(0, 0), D_disc))
    @test_throws ArgumentError stratified_growth_rate(zeros(0, 0), D_disc)
    @test_throws ArgumentError stratified_resilience(zeros(0, 0), D_disc)
    @test_throws ArgumentError kronecker_spectrum(ones(2, 3), D_disc)
    @test_throws ArgumentError kronecker_spectrum(A_local, ones(3, 2))

    # Non-Matrix{Float64} AbstractMatrix inputs (Int, Diagonal, Symmetric, Adjoint)
    @test stratified_growth_rate([1 2; 0 3], Diagonal([2, 4]); continuous = false) ≈ 12.0 atol = 1.0e-12
    @test stratified_growth_rate(Symmetric([-1.0 0.2; 0.2 -2.0]), D_lap'; continuous = true) ≈
        maximum(real, eigvals(Symmetric([-1.0 0.2; 0.2 -2.0]))) atol = 1.0e-12
    @test stratified_resilience(Symmetric([-1.0 0.2; 0.2 -2.0]), D_lap'; continuous = true) ≈
        -maximum(real, eigvals(Symmetric([-1.0 0.2; 0.2 -2.0]))) atol = 1.0e-12
end

@testset "Stochastic environments: Tuljapurkar & Furstenberg–Kesten (Bridge 2)" begin
    A0 = [
        0.1 1.8 2.2;
        0.55 0.05 0.0;
        0.0 0.65 0.25
    ]
    λ_exact = growth_rate(ProjectionMatrix(A0))

    # Degenerate (zero-noise) environment: exact agreement between deterministic, Tuljapurkar, and FK
    tj_det = tuljapurkar_growth_rate([A0, A0], [0.35, 0.65])
    @test isapprox(tj_det.tau_squared, 0.0; atol = 1.0e-24)
    @test tj_det.log_lambda_0 ≈ log(λ_exact) atol = 1.0e-12
    @test isapprox(tj_det.log_lambda_tuljapurkar, tj_det.log_lambda_0; atol = 1.0e-15)
    @test tj_det.lambda_tuljapurkar ≈ λ_exact atol = 1.0e-12

    fk_det = furstenberg_kesten(
        MersenneTwister(7), [A0, A0], [0.35, 0.65]; steps = 2_000,
        burnin = 500
    )
    @test fk_det.log_lambda_s ≈ log(λ_exact) atol = 1.0e-12
    @test fk_det.lambda_s ≈ λ_exact atol = 1.0e-12
    @test fk_det.se < 1.0e-12

    # Scalar exact check: log λ_s = 0.5 * log(1 - σ^2) = -σ^2/2 + O(σ^4)
    σ_scalar = 0.1
    tj_1d = tuljapurkar_growth_rate(
        [
            fill(1.0 + σ_scalar, 1, 1),
            fill(1.0 - σ_scalar, 1, 1),
        ], [0.5, 0.5]
    )
    @test tj_1d.log_lambda_0 ≈ 0.0 atol = 1.0e-15
    @test tj_1d.tau_squared ≈ σ_scalar^2 atol = 1.0e-15
    @test tj_1d.log_lambda_tuljapurkar ≈ -σ_scalar^2 / 2 atol = 1.0e-15
    exact_1d = 0.5 * log(1.0 - σ_scalar^2)
    @test abs(tj_1d.log_lambda_tuljapurkar - exact_1d) < σ_scalar^4

    # Small-noise stage-structured environment: Tuljapurkar agrees with Furstenberg–Kesten to O(σ^3)
    B = [
        0.0 0.6 0.8;
        0.2 0.0 0.0;
        0.0 0.25 0.1
    ]
    for (σ, tol) in ((0.05, 5.0e-4), (0.12, 2.0e-3))
        As = [A0 .+ σ .* B, A0 .- σ .* B]
        probs = [0.5, 0.5]
        tj = tuljapurkar_growth_rate(As, probs)
        fk = furstenberg_kesten(MersenneTwister(42), As, probs; steps = 50_000, burnin = 1_000)
        @test tj.tau_squared > 0
        @test tj.log_lambda_tuljapurkar < tj.log_lambda_0
        @test fk.se > 0 && fk.se < 1.0e-2
        @test abs(fk.log_lambda_s - tj.log_lambda_tuljapurkar) < tol
        @test abs(fk.log_lambda_s - tj.log_lambda_tuljapurkar) <
            abs(fk.log_lambda_s - tj.log_lambda_0)
        @test fk.lambda_s ≈ exp(fk.log_lambda_s) atol = 1.0e-14
    end

    # Reproducibility & default-RNG overload
    As_small = [A0 .+ 0.05 .* B, A0 .- 0.05 .* B]
    fk1 = furstenberg_kesten(
        MersenneTwister(99), As_small, [0.4, 0.6]; steps = 1_000,
        burnin = 100
    )
    fk2 = furstenberg_kesten(
        MersenneTwister(99), As_small, [0.4, 0.6]; steps = 1_000,
        burnin = 100
    )
    @test fk1 == fk2
    fk_default = furstenberg_kesten(As_small, [0.4, 0.6]; steps = 500, burnin = 50)
    @test isfinite(fk_default.log_lambda_s) && fk_default.lambda_s > 0

    # Zero-matrix extinction edge case
    fk_zero = furstenberg_kesten(
        MersenneTwister(1), [zeros(2, 2)], [1.0]; steps = 100,
        burnin = 10
    )
    @test fk_zero.log_lambda_s == -Inf && fk_zero.lambda_s == 0.0 && fk_zero.se == 0.0

    # Validation guards
    @test_throws ArgumentError tuljapurkar_growth_rate(Matrix{Float64}[], Float64[])
    @test_throws ArgumentError tuljapurkar_growth_rate([A0], [0.5, 0.5])
    @test_throws ArgumentError tuljapurkar_growth_rate([A0, A0], [0.5, 0.6])
    @test_throws ArgumentError tuljapurkar_growth_rate([A0, A0], [-0.1, 1.1])
    @test_throws ArgumentError tuljapurkar_growth_rate([A0, ones(2, 2)], [0.5, 0.5])
    @test_throws ArgumentError furstenberg_kesten([A0], [1.0]; steps = 0)
    @test_throws ArgumentError furstenberg_kesten([A0], [1.0]; burnin = -1)
end

@testset "Measure-weighted lumping, PF invariance & Bauer–Fike bounds (Bridge 2)" begin
    # 1. lumping_matrices identities
    groups = [[1, 3], [2, 4]]
    weights = [0.2, 0.5, 0.6, 0.7]
    S, W = lumping_matrices(groups, weights)
    @test size(S) == (2, 4)
    @test size(W) == (4, 2)
    @test S * W ≈ Matrix{Float64}(I, 2, 2) atol = 1.0e-15
    @test W * S * weights ≈ weights atol = 1.0e-15
    # UnitRange groups also accepted
    S_r, W_r = lumping_matrices([1:2, 3:4], ones(4))
    @test S_r * W_r ≈ Matrix{Float64}(I, 2, 2) atol = 1.0e-15

    # Partition validation guards
    @test_throws ArgumentError lumping_matrices(Vector{Int}[], [1.0])
    @test_throws ArgumentError lumping_matrices([Int[], [1]], [1.0])
    @test_throws ArgumentError lumping_matrices([[1, 2], [2, 3]], ones(3))
    @test_throws ArgumentError lumping_matrices([[1, 2]], ones(3))
    @test_throws ArgumentError lumping_matrices([[1, 4]], ones(3))
    @test_throws ArgumentError lumping_matrices([[1, 2]], [-1.0, 2.0])
    @test_throws ArgumentError lumping_matrices([[1, 2], [3]], [1.0, 1.0, 0.0])

    # 2. Strongly lumpable column-stochastic Markov chain (exact lumpability: defect == 0)
    P_lump = [
        0.6 0.2 0.1 0.1;
        0.2 0.6 0.1 0.1;
        0.1 0.1 0.5 0.3;
        0.1 0.1 0.3 0.5
    ]
    grp2 = [[1, 2], [3, 4]]
    @test kemeny_snell_defect(P_lump, grp2) < 1.0e-14
    @test kemeny_snell_defect(P_lump, grp2; p = 1) < 1.0e-14
    @test kemeny_snell_defect(P_lump, grp2; p = 2) < 1.0e-14
    # Strong lumpability holds regardless of positive weighting
    @test kemeny_snell_defect(P_lump, grp2, [0.1, 0.9, 0.3, 0.7]; p = Inf) < 1.0e-14
    @test coarsen_operator(P_lump, grp2) ≈ [0.8 0.2; 0.2 0.8] atol = 1.0e-14

    lb_exact = lumping_error(P_lump, grp2)
    @test lb_exact isa LumpingBound
    @test lb_exact.kemeny_snell_defect < 1.0e-14
    @test lb_exact.lambda_error < 1.0e-14
    @test lb_exact.bauer_fike_bound < 1.0e-14
    @test lb_exact.exact_pf_invariant  # doubly stochastic: ones(4) is right PF eigenvector

    # 3. Non-lumpable column-stochastic Markov chain: defect > 0 and exact TV relation for p=1
    P_nonlump = [
        0.7 0.2 0.1 0.05;
        0.2 0.5 0.1 0.15;
        0.05 0.2 0.6 0.2;
        0.05 0.1 0.2 0.6
    ]
    @test all(c -> isapprox(sum(c), 1.0; atol = 1.0e-14), eachcol(P_nonlump))
    ks_inf = kemeny_snell_defect(P_nonlump, grp2; p = Inf)
    ks_1 = kemeny_snell_defect(P_nonlump, grp2; p = 1)
    @test ks_inf > 0.05
    @test ks_1 > 0.05
    S2, W2 = lumping_matrices(grp2, ones(4))
    P_c = S2 * P_nonlump * W2
    exact_max_tv = maximum(
        j -> 0.5 * sum(abs, (S2 * P_nonlump)[:, j] .- (P_c * S2)[:, j]),
        1:4
    )
    @test 0.5 * ks_1 ≈ exact_max_tv atol = 1.0e-14

    # 4. Exact Perron–Frobenius invariance on a NON-lumpable irreducible nonnegative matrix!
    A_leslie = [
        0.05 0.4 2.1 3.5;
        0.65 0.1 0.0 0.0;
        0.0 0.55 0.2 0.0;
        0.0 0.0 0.45 0.3
    ]
    lb_unif = lumping_error(A_leslie, grp2)
    @test lb_unif.kemeny_snell_defect > 0.1
    @test lb_unif.lambda_error > 0.01
    @test !lb_unif.exact_pf_invariant

    F_pf = eigen(A_leslie)
    idx_pf = argmax(real.(F_pf.values))
    π_pf = real.(F_pf.vectors[:, idx_pf])
    π_pf = π_pf ./ sum(π_pf)
    @test all(>(0), π_pf)
    @test norm(A_leslie * π_pf .- real(F_pf.values[idx_pf]) .* π_pf) < 1.0e-13

    lb_pf = lumping_error(A_leslie, grp2, π_pf)
    S_pf, W_pf = lumping_matrices(grp2, π_pf)
    # Exact algebraic check: A_coarse * (S * π) == λ_fine * (S * π)
    @test lb_pf.coarse_matrix * (S_pf * π_pf) ≈ lb_pf.fine_lambda * (S_pf * π_pf) atol = 1.0e-12
    @test lb_pf.lambda_error < 1.0e-12
    @test lb_pf.exact_pf_invariant
    @test lb_pf.kemeny_snell_defect > 0.1  # still not strongly lumpable!

    # Second PF invariance check with non-contiguous 5 -> 3 partition
    A5 = [
        0.2 0.8 0.0 1.4 0.3;
        0.5 0.1 0.3 0.0 0.2;
        0.1 0.4 0.3 0.2 0.0;
        0.0 0.2 0.6 0.4 0.5;
        0.3 0.0 0.1 0.3 0.4
    ]
    grp5 = [[1, 4], [2, 5], [3]]
    F5 = eigen(A5)
    π5 = real.(F5.vectors[:, argmax(real.(F5.values))])
    π5 ./= sum(π5)
    @test all(>(0), π5)
    lb5_pf = lumping_error(A5, grp5, π5)
    @test lb5_pf.lambda_error < 1.0e-12
    @test lb5_pf.exact_pf_invariant

    # 5. Bauer–Fike perturbation bound
    # Normal (symmetric) matrix: κ₂(V) = 1
    A_sym = [2.0 0.4 0.0; 0.4 1.2 0.3; 0.0 0.3 0.5]
    E_pert = [0.02 -0.01 0.03; 0.01 0.04 -0.02; -0.01 0.02 0.01]
    bf_sym = bauer_fike_bound(A_sym, E_pert; p = 2)
    @test bf_sym ≈ opnorm(E_pert, 2) atol = 1.0e-12
    vals_A = eigvals(A_sym)
    vals_AE = eigvals(A_sym + E_pert)
    max_shift_sym = maximum(μ -> minimum(abs.(μ .- vals_A)), vals_AE)
    @test bf_sym >= max_shift_sym

    # Non-normal diagonalisable matrix across p = 1, 2, Inf
    for p_norm in (1, 2, Inf)
        bf = bauer_fike_bound(
            A_leslie,
            0.02 .*
                [
                1.0 -0.5 0.2 0.1; 0.0 0.3 -0.4 0.2; 0.1 0.0 0.5 -0.2;
                -0.2 0.1 0.0 0.3
            ]; p = p_norm
        )
        E_small = 0.02 .*
            [1.0 -0.5 0.2 0.1; 0.0 0.3 -0.4 0.2; 0.1 0.0 0.5 -0.2; -0.2 0.1 0.0 0.3]
        v0 = eigvals(A_leslie)
        v1 = eigvals(A_leslie + E_small)
        actual_shift = maximum(μ -> minimum(abs.(μ .- v0)), v1)
        @test isfinite(bf) && bf >= actual_shift
    end

    # Zero perturbation on diagonalisable matrix gives 0.0
    @test bauer_fike_bound(A_leslie, zeros(4, 4); p = 2) == 0.0

    # Defective (non-diagonalisable) Jordan blocks return Inf (never NaN)
    @test bauer_fike_bound([1.0 1.0; 0.0 1.0], [0.0 0.0; 0.01 0.0]) == Inf
    @test bauer_fike_bound([1.0 1.0; 0.0 1.0], zeros(2, 2)) == Inf
    @test bauer_fike_bound([1.0 1.0 0.0; 0.0 1.0 1.0; 0.0 0.0 1.0], 0.01 .* ones(3, 3)) ==
        Inf
    @test_throws ArgumentError bauer_fike_bound(ones(2, 2), ones(3, 3))
    @test_throws ArgumentError bauer_fike_bound(ones(2, 3), ones(2, 3))
    @test_throws ArgumentError kemeny_snell_defect(P_lump, grp2, ones(3))
    @test_throws ArgumentError coarsen_operator(P_lump, grp2, ones(3))
    @test_throws ArgumentError lumping_error(P_lump, grp2, ones(3))

    # Zero-weight entry inside a positive-total-weight group (reducible PF eigenvector)
    A_red = [2.0 0.5 0.0; 0.0 0.5 0.2; 0.0 0.1 0.4]
    lb_red = lumping_error(A_red, [[1, 2], [3]], [1.0, 0.0, 1.0])
    @test lb_red.coarse_matrix ≈ [2.0 0.2; 0.0 0.4] atol = 1.0e-14
    @test lb_red.lambda_error < 1.0e-12

    # Value equality, hash & show for LumpingBound
    lb_unif_copy = lumping_error(A_leslie, grp2)
    @test lb_unif == lb_unif_copy
    @test hash(lb_unif) == hash(lb_unif_copy)
    @test occursin("LumpingBound(4 -> 2 states", sprint(show, lb_unif))

    # Inside lumping_error: Bauer–Fike bound bounds every coarse eigenvalue shift and lambda_error
    @test lb_unif.bauer_fike_bound >= lb_unif.lambda_error
    v_fine = eigvals(A_leslie)
    v_coarse = eigvals(lb_unif.coarse_matrix)
    @test maximum(μ -> minimum(abs.(μ .- v_fine)), v_coarse) <=
        lb_unif.bauer_fike_bound + 1.0e-12
    @test lb_pf.bauer_fike_bound >= lb_pf.lambda_error

    # 6. Provenance audit integration for LumpingBound
    evs_lb = derivation_events(lb_unif; fine_model = :leslie_4, coarse_model = :leslie_2)
    @test length(evs_lb) == 1
    ev_lb = only(evs_lb)
    @test ev_lb.kind == :coarsen
    @test ev_lb.target == :leslie_2
    @test ev_lb.inputs == [:leslie_4]
    @test ev_lb.error_bound == lb_unif.kemeny_snell_defect
    @test ev_lb.verification == :checked_runtime
    @test ev_lb.witness[:exact_pf_invariant] == false

    led_lb = derivation_ledger(lb_unif; fine_model = :leslie_4, coarse_model = :leslie_2)
    @test total_error_bound(led_lb) == lb_unif.kemeny_snell_defect
    d_lb = ledger_dict(led_lb)
    @test d_lb["schema"] == DERIVATION_LEDGER_SCHEMA
    @test d_lb["total_error_bound"] == lb_unif.kemeny_snell_defect
    @test occursin(":coarsen", ledger_markdown(led_lb))
end

@testset "Universal surrogate & coarsening fidelity seam (Bridge 3)" begin
    # Construction & validation
    b1 = coarsening_bound(
        :fine_ipm, :stage_mpm, 0.02;
        metric = :tv, method = :lumping,
        witness = Dict(:bins => 200, :stages => 5),
        note = "IPM-to-MPM lumping"
    )
    @test b1 isa CoarseningBound
    @test b1.fine_model == :fine_ipm
    @test b1.coarse_model == :stage_mpm
    @test b1.error_bound == 0.02
    @test b1.metric == :tv
    @test b1.method == :lumping
    @test b1.witness[:stages] == 5
    @test b1.note == "IPM-to-MPM lumping"

    # Value equality & hash
    b1_copy = coarsening_bound(
        :fine_ipm, :stage_mpm, 0.02;
        metric = :tv, method = :lumping,
        witness = Dict(:bins => 200, :stages => 5),
        note = "IPM-to-MPM lumping"
    )
    @test b1 == b1_copy
    @test hash(b1) == hash(b1_copy)

    # All valid metrics accepted
    for m in VALID_COARSENING_METRICS
        bm = coarsening_bound(:a, :b, 0.0; metric = m)
        @test bm.metric == m && bm.error_bound == 0.0
    end

    # Invalid error bounds & metrics rejected
    @test_throws ArgumentError coarsening_bound(:a, :b, -0.01)
    @test_throws ArgumentError coarsening_bound(:a, :b, Inf)
    @test_throws ArgumentError coarsening_bound(:a, :b, NaN)
    @test_throws ArgumentError coarsening_bound(:a, :b, 0.1; metric = :kl)

    # Triangle-inequality composition: additivity & associativity
    b2 = coarsening_bound(:stage_mpm, :surrogate_gp, 0.03; metric = :tv, method = :surrogate)
    b3 = coarsening_bound(
        :surrogate_gp, :table_policy, 0.01; metric = :tv,
        method = :truncation
    )

    b12 = compose_bounds(b1, b2)
    @test b12.fine_model == :fine_ipm
    @test b12.coarse_model == :surrogate_gp
    @test b12.error_bound ≈ 0.05
    @test b12.metric == :tv
    @test b12.method == :chain

    b_left = compose_bounds(compose_bounds(b1, b2), b3)
    b_right = compose_bounds(b1, compose_bounds(b2, b3))
    b_variadic = compose_bounds(b1, b2, b3)
    @test b_left.fine_model == b_right.fine_model == b_variadic.fine_model == :fine_ipm
    @test b_left.coarse_model == b_right.coarse_model == b_variadic.coarse_model ==
        :table_policy
    @test b_left.error_bound ≈ b_right.error_bound ≈ b_variadic.error_bound ≈ 0.06
    @test b_left.witness == b_right.witness == b_variadic.witness == [b1, b2, b3]
    @test b_left.note == b_right.note == b_variadic.note

    # Composition validation guards
    b_spec = coarsening_bound(:stage_mpm, :surrogate_gp, 0.03; metric = :spectral)
    @test_throws ArgumentError compose_bounds(b1, b_spec)
    b_bad_chain = coarsening_bound(:other_model, :table_policy, 0.01; metric = :tv)
    @test_throws ArgumentError compose_bounds(b1, b_bad_chain)

    # Conversion from LumpingBound
    P_nonlump = [
        0.7 0.2 0.1 0.05;
        0.2 0.5 0.1 0.15;
        0.05 0.2 0.6 0.2;
        0.05 0.1 0.2 0.6
    ]
    grp = [[1, 2], [3, 4]]
    lb_p1 = lumping_error(P_nonlump, grp; p = 1)
    cb_tv = coarsening_bound(lb_p1; fine_model = :mc4, coarse_model = :mc2, metric = :tv)
    cb_l1 = coarsening_bound(lb_p1; fine_model = :mc4, coarse_model = :mc2, metric = :l1)
    cb_w1 = coarsening_bound(lb_p1; fine_model = :mc4, coarse_model = :mc2, metric = :wasserstein)
    cb_sp = coarsening_bound(lb_p1; fine_model = :mc4, coarse_model = :mc2, metric = :spectral)
    @test cb_tv.error_bound ≈ 0.5 * lb_p1.kemeny_snell_defect atol = 1.0e-15
    @test cb_l1.error_bound ≈ lb_p1.kemeny_snell_defect atol = 1.0e-15
    @test cb_w1.error_bound ≈ lb_p1.kemeny_snell_defect atol = 1.0e-15
    @test cb_sp.error_bound ≈ lb_p1.lambda_error atol = 1.0e-15
    @test cb_tv.witness === lb_p1
    @test cb_tv.method == :lumping
    @test_throws ArgumentError coarsening_bound(lb_p1; metric = :kl)
    @test occursin("CoarseningBound(:mc4 -> :mc2", sprint(show, cb_tv))

    # Derivation events when witness is nothing
    b_nowit = coarsening_bound(:m1, :m2, 0.04; metric = :tv, method = :surrogate)
    ev_nowit = only(derivation_events(b_nowit))
    @test ev_nowit.kind == :approximate
    @test ev_nowit.error_bound == 0.04
    @test !haskey(ev_nowit.witness, :witness)
    @test total_error_bound(derivation_ledger(b_nowit)) == 0.04

    # Derivation events, ledger, and total_error_bound round-trip
    evs_cb = derivation_events(cb_tv)
    @test length(evs_cb) == 1
    ev_cb = only(evs_cb)
    @test ev_cb.kind == :approximate
    @test ev_cb.target == :mc2
    @test ev_cb.inputs == [:mc4]
    @test ev_cb.error_bound == cb_tv.error_bound
    @test ev_cb.witness[:metric] == :tv
    @test ev_cb.witness[:witness] === lb_p1

    led_cb = derivation_ledger(cb_tv)
    @test total_error_bound(led_cb) == cb_tv.error_bound
    d_cb = ledger_dict(led_cb)
    @test d_cb["schema"] == DERIVATION_LEDGER_SCHEMA
    @test d_cb["total_error_bound"] == cb_tv.error_bound
    @test d_cb["events"][1]["kind"] == "approximate"
    @test occursin(":approximate", ledger_markdown(led_cb))

    # Round-trip on composed chain (including LumpingBound inside chain witness!)
    cb_chain = compose_bounds(
        cb_tv,
        coarsening_bound(:mc2, :mc2_surrogate, 0.015; metric = :tv)
    )
    led_chain = derivation_ledger(cb_chain; certificate = "fidelity-chain-certificate/1")
    @test total_error_bound(led_chain) ≈ cb_tv.error_bound + 0.015 atol = 1.0e-15
    d_chain = ledger_dict(led_chain)
    @test d_chain["total_error_bound"] ≈ cb_chain.error_bound atol = 1.0e-15
    @test d_chain["events"][1]["certificate"] == "fidelity-chain-certificate/1"
    @test occursin("`fidelity-chain-certificate/1`", ledger_markdown(led_chain))

    # Method ambiguity audit for the whole ResilienceCore package
    @test isempty(Test.detect_ambiguities(ResilienceCore))
end
