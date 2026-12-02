using EcologicalInterfaces

@testset "Transient attenuation and inertia" begin
    @testset "Discrete ProjectionMatrix (Stott et al. 2011)" begin
        A = [
            0.1 0.5 4.0;
            0.6 0.2 0.0;
            0.0 0.5 0.3
        ]
        op = ProjectionMatrix(A)

        rho1_up = first_step_amplification(op)
        rho1_lo = first_step_attenuation(op)
        rmax_up, _ = max_amplification(op)
        rmax_lo, t_lo = max_attenuation(op; return_time = true)
        up_in = upper_inertia(op)
        lo_in = lower_inertia(op)

        @test rho1_up ≈ exp(reactivity(op))
        @test rmax_lo == max_attenuation(op)
        @test 0.0 <= rmax_lo <= rho1_lo <= 1.0 <= rho1_up <= rmax_up
        @test 0.0 <= rmax_lo <= lo_in <= 1.0 <= up_in <= rmax_up
        @test attenuation_envelope(op, 0) == 1.0
        @test attenuation_envelope(op, 1) ≈ rho1_lo
        @test t_lo >= 0

        # Exact match with StructuredPopulationCore matrix methods
        @test first_step_attenuation(op) ≈
            StructuredPopulationCore.first_step_attenuation(A)
        @test max_attenuation(op) ≈ StructuredPopulationCore.max_attenuation(A)
        @test upper_inertia(op) ≈ StructuredPopulationCore.upper_inertia(A)
        @test lower_inertia(op) ≈ StructuredPopulationCore.lower_inertia(A)

        # Case-specific attenuation & inertia
        for n0 in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.5, 0.3])
            ci = case_inertia(op, n0)
            ca = case_attenuation(op, n0)
            @test lo_in - 1.0e-12 <= ci <= up_in + 1.0e-12
            @test rmax_lo - 1.0e-12 <= ca <= 1.0 + 1.0e-12
            @test ci ≈ StructuredPopulationCore.case_inertia(A, n0)
            @test ca ≈ StructuredPopulationCore.case_attenuation(A, n0)
        end

        ts = transient_summary(op, [1.0, 0.0, 0.0])
        @test ts.first_step_attenuation ≈ rho1_lo
        @test ts.upper_inertia ≈ up_in
        @test ts.lower_inertia ≈ lo_in
        @test ts.case_inertia ≈ case_inertia(op, [1.0, 0.0, 0.0])
    end

    @testset "Continuous Generator and discrete-continuous consistency" begin
        Q = [
            -0.5 0.4 0.1;
            0.3 -0.6 0.2;
            0.0 0.5 -0.1
        ]
        gen = Generator(Q)
        Δt = 0.1
        step_op = ProjectionMatrix(exp(Q * Δt))

        @test upper_inertia(gen) ≈ upper_inertia(step_op) atol = 1.0e-10
        @test lower_inertia(gen) ≈ lower_inertia(step_op) atol = 1.0e-10
        @test case_inertia(gen, [1.0, 0.0, 0.0]) ≈ case_inertia(step_op, [1.0, 0.0, 0.0]) atol = 1.0e-10
        @test first_step_attenuation(gen; t = Δt) ≈ first_step_attenuation(step_op) atol = 1.0e-10
        @test max_attenuation(gen; dt = Δt) ≈ max_attenuation(step_op) atol = 1.0e-8
        @test max_attenuation(gen) <= first_step_attenuation(gen) <= 1.0 <=
            first_step_amplification(gen)
        @test lower_inertia(gen) <= 1.0 <= upper_inertia(gen)
        @test case_attenuation(gen, [1.0, 0.0, 0.0]) >= max_attenuation(gen) - 1.0e-10
    end

    @testset "EquilibriumJacobian (continuous and discrete linear systems)" begin
        # Non-normal stable continuous Jacobian: J = [-1 4; 0 -2]
        # Exact dominant projector P1 = [1 4; 0 0], ‖P1‖_2 = sqrt(17)
        J = [-1.0 4.0; 0.0 -2.0]
        eq = ContinuousJacobian(J, [1.0, 1.0])

        @test upper_inertia(eq) ≈ sqrt(17.0) atol = 1.0e-10
        @test lower_inertia(eq) ≈ 0.0 atol = 1.0e-12
        # Initial vector along fast mode [4, -1] has zero projection onto dominant mode
        @test case_inertia(eq, [4.0, -1.0]) ≈ 0.0 atol = 1.0e-10
        # Initial vector along dominant mode [1, 0] has unit inertia
        @test case_inertia(eq, [1.0, 0.0]) ≈ 1.0 atol = 1.0e-10
        # Initial vector [1, 4] achieves upper inertia sqrt(17)
        @test case_inertia(eq, [1.0, 4.0]) ≈ sqrt(17.0) atol = 1.0e-10
        @test 0.0 <= first_step_attenuation(eq) <= 1.0
        @test 0.0 <= max_attenuation(eq) <= first_step_attenuation(eq)
        @test case_attenuation(eq, [1.0, 0.0]; tmax = 20.0) <= 1.0

        # Discrete Jacobian
        Jd = exp(J * 0.25)
        eq_d = DiscreteJacobian(Jd, [1.0, 1.0])
        @test upper_inertia(eq_d) ≈ sqrt(17.0) atol = 1.0e-10
        @test lower_inertia(eq_d) ≈ 0.0 atol = 1.0e-12
        @test first_step_attenuation(eq_d) ≈ minimum(svdvals(Jd)) atol = 1.0e-10
        @test max_attenuation(eq_d) <= first_step_attenuation(eq_d)
    end

    @testset "ProductDomain mesh_weights" begin
        d1 = StructuredPopulationCore.ContinuousDomain(0.0, 4.0, 4)
        d2 = StructuredPopulationCore.ContinuousDomain(0.0, 6.0, 3)
        pd = StructuredPopulationCore.ProductDomain(d1, d2)
        w = mesh_weights(pd)
        @test length(w) == 12
        @test all(x -> x ≈ 2.0, w)
    end
end

@testset "Recovery debt and recovery metrics (Moreno-Mateos 2017; Hillebrand & Kunze 2020)" begin
    # Exact exponential recovery: y(t) = y_ref * (1 - δ * exp(-r * t))
    y_ref = 100.0
    δ = 0.6
    r = 0.25
    T = 20.0
    t = collect(range(0.0, T; length = 201))
    y = @. y_ref * (1.0 - δ * exp(-r * t))

    exact_abs = (y_ref * δ / r) * (1.0 - exp(-r * T))
    exact_mean = exact_abs / T
    exact_frac = exact_abs / (y_ref * T)

    rd_trap = recovery_debt(t, y, y_ref; method = :trapezoidal)
    rd_simp = recovery_debt(t, y, y_ref; method = :simpson)
    @test rd_trap isa RecoveryDebtResult
    @test rd_trap.method == :trapezoidal
    @test rd_simp.method == :simpson
    @test rd_trap.absolute ≈ exact_abs rtol = 1.0e-3
    @test rd_simp.absolute ≈ exact_abs rtol = 1.0e-7
    @test rd_simp.mean ≈ exact_mean rtol = 1.0e-7
    @test rd_simp.fractional ≈ exact_frac rtol = 1.0e-7
    @test rd_simp.duration ≈ T

    # Non-uniform grid Simpson exactness on quadratic deficit d(t) = (T - t)^2
    t_nu = [0.0, 0.3, 1.0, 2.2, 4.0]
    ref_fn(ti) = 20.0
    y_quad = [20.0 - (4.0 - ti)^2 for ti in t_nu]
    rd_nu = recovery_debt(t_nu, y_quad, ref_fn; method = :simpson)
    @test rd_nu.absolute ≈ 4.0^3 / 3.0 atol = 1.0e-10

    # Time-varying vector reference & signed vs clamped overshoot
    y_over = [80.0, 95.0, 110.0, 100.0]
    t_small = [0.0, 1.0, 2.0, 3.0]
    rd_clamped = recovery_debt(t_small, y_over, 100.0; clamp_deficit = true)
    rd_signed = recovery_debt(t_small, y_over, 100.0; clamp_deficit = false)
    @test rd_clamped.absolute > rd_signed.absolute

    # Discrete time series
    y_disc = [40.0, 60.0, 80.0, 100.0]
    rd_disc = recovery_debt(y_disc, 100.0)
    @test rd_disc.method == :discrete
    @test rd_disc.absolute ≈ 120.0
    @test rd_disc.mean ≈ 30.0
    @test rd_disc.fractional ≈ 0.3
    @test rd_disc.duration == 4.0

    # Resistance index
    @test resistance_index(40.0, 100.0) ≈ 0.4
    @test resistance_index(40.0, 100.0; method = :log_ratio) ≈ log(0.4)
    @test resistance_index(40.0, 100.0; method = :orwin_wardle) ≈ 1.0 - 120.0 / 160.0
    @test resistance_index(100.0, 100.0; method = :orwin_wardle) ≈ 1.0
    @test resistance_index(0.0, 100.0; method = :orwin_wardle) ≈ 0.0
    @test resistance_index(y, y_ref) ≈ 1.0 - δ

    # Recovery rate
    @test recovery_rate(t, y, y_ref; method = :exponential) ≈ r atol = 1.0e-10
    @test recovery_rate(t, y, y_ref; method = :linear) > 0.0
    @test recovery_rate(t, y, y_ref; method = :log_linear) > 0.0
    @test recovery_rate(y_disc, 100.0; method = :linear) ≈ 20.0

    # Recovery time (exact analytic: t* = log(δ / tol) / r)
    tol_rec = 0.05
    exact_t_rec = log(δ / tol_rec) / r
    @test recovery_time(t, y, y_ref; tol = tol_rec) ≈ exact_t_rec atol = 1.0e-2
    @test recovery_time(t, y, y_ref; tol = tol_rec, sustained = true) ≈ exact_t_rec atol = 1.0e-2
    @test recovery_time(t, fill(y_ref, length(t)), y_ref) == 0.0
    @test recovery_time(t, fill(0.5 * y_ref, length(t)), y_ref; tol = 0.05) == Inf

    # Damped oscillation: first crossing vs sustained recovery
    t_osc = [0.0, 1.0, 2.0, 3.0, 4.0]
    y_osc = [50.0, 98.0, 80.0, 97.0, 99.0]
    @test recovery_time(t_osc, y_osc, 100.0; tol = 0.05, sustained = false) < 1.0
    @test recovery_time(t_osc, y_osc, 100.0; tol = 0.05, sustained = true) > 2.0
end

@testset "EcologicalInterfaces.evaluate_resilience in ResilienceCore" begin
    A = [0.1 0.5 4.0; 0.6 0.2 0.0; 0.0 0.5 0.3]
    proj = ProjectionMatrix(A)
    J = [-1.0 4.0; 0.0 -2.0]
    eq = ContinuousJacobian(J, [1.0, 1.0])

    r_asym_eq = evaluate_resilience(AsymptoticResilience(), eq)
    @test r_asym_eq isa ResilienceEstimate
    @test r_asym_eq.value ≈ resilience(eq)
    @test r_asym_eq.endpoint == :asymptotic_return_rate

    r_asym_p = evaluate_resilience(AsymptoticResilience(), proj)
    @test r_asym_p.value ≈ resilience(proj)

    r_reac = evaluate_resilience(TransientReactivity(), proj)
    @test r_reac.value ≈ reactivity(proj)
    @test r_reac.metadata.first_step_amplification ≈ first_step_amplification(proj)

    r_att = evaluate_resilience(TransientAttenuation(), proj)
    @test r_att.value ≈ first_step_attenuation(proj)
    @test r_att.metadata.max_attenuation ≈ max_attenuation(proj)

    r_in_u = evaluate_resilience(TransientInertia(; mode = :upper), proj)
    r_in_l = evaluate_resilience(TransientInertia(; mode = :lower), proj)
    r_in_c = evaluate_resilience(TransientInertia(; mode = :case), proj; x0 = [1.0, 0.0, 0.0])
    @test r_in_u.value ≈ upper_inertia(proj)
    @test r_in_l.value ≈ lower_inertia(proj)
    @test r_in_c.value ≈ case_inertia(proj, [1.0, 0.0, 0.0])
    @test r_in_l.value <= r_in_c.value <= r_in_u.value
    @test_throws ArgumentError evaluate_resilience(TransientInertia(; mode = :case), proj)

    r_inv = evaluate_resilience(StochasticInvariability(), eq)
    @test r_inv.value ≈ stochastic_invariability(eq)

    # RecoveryDebtResilience
    t = collect(0.0:0.5:10.0)
    y = @. 10.0 * (1.0 - 0.5 * exp(-0.3 * t))
    traj = RecoveryTrajectory(t, y, 10.0)
    r_rd_abs = evaluate_resilience(RecoveryDebtResilience(), traj)
    r_rd_norm = evaluate_resilience(RecoveryDebtResilience(; normalized = true), traj)
    r_rd_hor = evaluate_resilience(RecoveryDebtResilience(; horizon = 4.0), traj)
    @test r_rd_abs.value ≈ recovery_debt(t, y, 10.0).absolute
    @test r_rd_norm.value ≈ recovery_debt(t, y, 10.0).mean
    @test r_rd_hor.horizon ≈ 4.0
    @test r_rd_hor.value < r_rd_abs.value

    r_rd_res = evaluate_resilience(RecoveryDebtResilience(), recovery_debt(traj))
    @test r_rd_res.value ≈ r_rd_abs.value
    r_rd_disc = evaluate_resilience(
        RecoveryDebtResilience(),
        RecoveryTrajectory([5.0, 8.0, 10.0], 10.0)
    )
    @test r_rd_disc.value ≈ 7.0
end
