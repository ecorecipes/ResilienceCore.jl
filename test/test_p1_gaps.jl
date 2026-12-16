using ResilienceCore
using Test
using LinearAlgebra

@testset "Priority 1 upgrades (non-normality, weights, press, multivariate debt, sign duality)" begin
    @testset "Weighted EquilibriumJacobian" begin
        J = [-1.0 4.0; 0.0 -1.0]
        eq = [10.0, 1.0]
        op_plain = ContinuousJacobian(J, eq)
        op_rel = ContinuousJacobian(J, eq; weights = 1.0 ./ eq .^ 2)

        # Scaling changes reactivity and amplification because 4.0 * (1 / 10) = 0.4
        @test reactivity(op_plain) > 0.0
        @test reactivity(op_rel) < 0.0
        @test resilience(op_plain) ≈ resilience(op_rel) atol = 1.0e-12
        @test isstable(op_rel)

        # rebuild preserves weights
        op_rebuilt = ResilienceCore.rebuild(op_rel, J .* 2.0)
        @test op_rebuilt.weights == op_rel.weights
        @test op_rebuilt.equilibrium == op_rel.equilibrium

        # invalid weights rejected
        @test_throws ArgumentError ContinuousJacobian(J, eq; weights = [-1.0, 1.0])
        @test_throws ArgumentError ContinuousJacobian(J, eq; weights = [1.0])
    end

    @testset "Henrici departure, optimal directions, Kreiss constant" begin
        # Normal symmetric matrix
        J_norm = [-2.0 0.5; 0.5 -3.0]
        op_norm = ContinuousJacobian(J_norm)
        @test henrici_departure(op_norm) ≈ 0.0 atol = 1.0e-12
        @test henrici_departure(J_norm; normalized = true) ≈ 0.0 atol = 1.0e-12
        kc_norm = kreiss_constant(op_norm)
        @test kc_norm.value ≈ 1.0 atol = 1.0e-4

        # Non-normal Jordan-like matrix: exact Henrici departure = |a|
        a = 6.0
        J_nn = [-1.0 a; 0.0 -1.0]
        op_nn = ContinuousJacobian(J_nn)
        @test henrici_departure(op_nn) ≈ a atol = 1.0e-12
        @test henrici_departure(op_nn; normalized = true) ≈ a / sqrt(2.0 + a^2) atol = 1.0e-12

        # Optimal reactivity direction achieves reactivity(op)
        ord2 = optimal_reactivity_direction(op_nn; p = 2)
        @test ord2.value ≈ reactivity(op_nn; p = 2) atol = 1.0e-12
        @test norm(ord2.direction) ≈ 1.0 atol = 1.0e-12
        @test dot(ord2.direction, 0.5 * (J_nn + J_nn') * ord2.direction) ≈ ord2.value atol = 1.0e-12

        ord1 = optimal_reactivity_direction(op_nn; p = 1)
        @test ord1.value ≈ reactivity(op_nn; p = 1) atol = 1.0e-12
        ord_inf = optimal_reactivity_direction(op_nn; p = Inf)
        @test ord_inf.value ≈ reactivity(op_nn; p = Inf) atol = 1.0e-12

        # Optimal amplification direction matches amplification_envelope & max_amplification
        oad_t = optimal_amplification_direction(op_nn, 1.0; p = 2)
        @test oad_t.value ≈ amplification_envelope(op_nn, 1.0; p = 2) atol = 1.0e-12
        @test norm(propagator(op_nn, 1.0; p = 2) * oad_t.direction) ≈ oad_t.value atol = 1.0e-12
        @test norm(oad_t.direction) ≈ 1.0 atol = 1.0e-12
        @test norm(oad_t.response) ≈ 1.0 atol = 1.0e-12

        oad_max = optimal_amplification_direction(op_nn; p = 2, dt = 0.05)
        amax, tmax = max_amplification(op_nn; p = 2, dt = 0.05)
        @test oad_max.value ≈ amax atol = 1.0e-10
        @test oad_max.time ≈ tmax atol = 1.0e-10

        # Kreiss Matrix Theorem: 1 < K(M) <= max_amplification(M) for non-normal reactive matrix
        kc = kreiss_constant(op_nn)
        @test kc.value > 1.2
        @test kc.value <= amax + 1.0e-6
        @test kc.lower_bound_amplification == kc.value

        # Discrete-time optimal directions and Kreiss constant
        Jd = [0.5 3.0; 0.0 0.5]
        op_d = DiscreteJacobian(Jd)
        @test henrici_departure(op_d) ≈ 3.0 atol = 1.0e-12
        ord_d = optimal_reactivity_direction(op_d; p = 2)
        @test ord_d.value ≈ reactivity(op_d; p = 2) atol = 1.0e-12
        oad_d = optimal_amplification_direction(op_d; p = 2)
        amax_d, tmax_d = max_amplification(op_d; p = 2)
        @test oad_d.value ≈ amax_d atol = 1.0e-10
        @test oad_d.time == tmax_d
        kc_d = kreiss_constant(op_d)
        @test kc_d.value > 1.0
        @test kc_d.value <= amax_d + 1.0e-6

        # Unstable equilibrium returns Inf
        op_u = ContinuousJacobian([0.5 1.0; 0.0 -1.0])
        @test isinf(kreiss_constant(op_u).value)
        @test isinf(optimal_amplification_direction(op_u).value)
    end

    @testset "Parameter press sensitivity & subset projection" begin
        J = [-1.0 0.0 0.8; 0.0 -0.5 0.6; -0.7 -0.5 -1.2]
        op = ContinuousJacobian(J)
        S = sensitivity_matrix(op)
        @test press_sensitivity(op; rows = 1:2, cols = 1:2) ≈
            sum(abs, sum(S[1:2, 1:2]; dims = 2)) atol = 1.0e-12
        @test total_sensitivity(op; rows = 1:2, cols = 1:2) ≈
            sum(abs, S[1:2, 1:2]) atol = 1.0e-12

        # Parameter-mapped press sensitivity (-J⁻¹ ∂f/∂θ)
        b = [0.0, 0.0, 1.0] # resource supply press
        dx = parameter_press_sensitivity(op, b)
        @test dx ≈ -J \ b atol = 1.0e-12
        @test parameter_press_sensitivity(op, b; rows = 1:2) ≈ dx[1:2] atol = 1.0e-12

        B = [1.0 0.0; 0.0 0.0; 0.0 1.0]
        dX = parameter_press_sensitivity(op, B)
        @test dX ≈ S * B atol = 1.0e-12
        @test parameter_press_sensitivity(op, B; rows = 1:2) ≈ (S * B)[1:2, :] atol = 1.0e-12
        @test_throws DimensionMismatch parameter_press_sensitivity(op, [1.0, 2.0])
    end

    @testset "Multivariate recovery debt with truncation flags" begin
        t = collect(range(0.0, 10.0; length = 201))
        ref = [1.0, 0.8]
        # Both recover cleanly
        u_rec = [[ref[1] * (1.0 - 0.5 * exp(-ti)), ref[2] * (1.0 - 0.5 * exp(-0.8 * ti))] for ti in t]
        md_rec = multivariate_recovery_debt(t, u_rec, ref; recovery_tol = 0.05)
        @test md_rec.all_recovered
        @test !md_rec.truncated
        @test all(md_rec.recovered)
        @test md_rec.per_variable[1].absolute ≈ 0.5 * (1.0 - exp(-10.0)) atol = 1.0e-3
        @test md_rec.total_absolute ≈ md_rec.per_variable[1].absolute + md_rec.per_variable[2].absolute atol = 1.0e-12

        # Variable 2 tips to 0 (non-recovery / truncation flag)
        U_tip = zeros(2, length(t))
        for (k, ti) in enumerate(t)
            U_tip[1, k] = ref[1] * (1.0 - 0.3 * exp(-ti))
            U_tip[2, k] = ref[2] * exp(-0.5 * ti) # collapses to 0
        end
        md_tip = multivariate_recovery_debt(t, U_tip, ref; weights = [1.0, 2.0], recovery_tol = 0.05)
        @test !md_tip.all_recovered
        @test md_tip.truncated
        @test md_tip.recovered == BitVector([true, false])
        @test md_tip.final_relative_error[2] > 0.95
        @test md_tip.total_absolute ≈ md_tip.per_variable[1].absolute + 2.0 * md_tip.per_variable[2].absolute atol = 1.0e-12
    end

    @testset "Sign-dual conjugacy (shared resource vs apparent competition)" begin
        # Shared resource (x1, x2, R): R -> x_i (+1), x_i -> R (-1)
        S_res = SignPattern([
            -1  0  1
             0 -1  1
            -1 -1 -1
        ]; labels = ["x1", "x2", "R"])

        # Shared enemy / apparent competition (x1, x2, P): P -> x_i (-1), x_i -> P (+1)
        S_app = SignPattern([
            -1  0 -1
             0 -1 -1
             1  1 -1
        ]; labels = ["x1", "x2", "P"])

        res = sign_dual_conjugacy(S_res, S_app)
        @test res.is_dual
        @test res.signs == Int8[1, 1, -1]
        @test res.flipped_indices == [3]
        @test Matrix(res.D) * S_res.S * Matrix(res.D) == S_app.S
        # Press response to node 3 flips sign on x1, x2
        @test res.press_sign_map[1, 3] == Int8(-1)
        @test res.press_sign_map[2, 3] == Int8(-1)
        @test res.press_sign_map[3, 3] == Int8(1)

        # Verify actual Jacobian inverse identity D (-J1⁻¹) D == -J2⁻¹
        J1 = [-1.0 0.0 0.8; 0.0 -0.9 0.7; -0.6 -0.5 -1.1]
        J2 = Matrix(res.D) * J1 * Matrix(res.D)
        @test sign.(J2) == S_app.S
        @test Matrix(res.D) * (-inv(J1)) * Matrix(res.D) ≈ -inv(J2) atol = 1.0e-12

        # Non-dual pattern: asymmetric flip of only (1, 3) breaks symmetry (1,3)/(3,1)
        S_broken = SignPattern([
            -1  0 -1
             0 -1  1
            -1 -1 -1
        ])
        @test !sign_dual_conjugacy(S_res, S_broken).is_dual

        # Non-dual pattern: diagonal sign mismatch
        S_diag = SignPattern([
            -1  0  1
             0  1  1
            -1 -1 -1
        ])
        @test !sign_dual_conjugacy(S_res, S_diag).is_dual
    end
end
