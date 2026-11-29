@testset "Naturality harness (NaturalityCase & naturality_steps)" begin
    # Exact lumpability square: 4-state Markov/projection matrix lumped to 2 states
    P_fine = [0.6 0.2 0.1 0.1;
              0.2 0.6 0.1 0.1;
              0.1 0.1 0.5 0.3;
              0.1 0.1 0.3 0.5]
    # Lumping map α([x1, x2, x3, x4]) = [x1 + x2, x3 + x4]
    α(x) = [x[1] + x[2], x[3] + x[4]]
    P_coarse = [0.8 0.2;
                0.2 0.8]

    # Single-step exact naturality check
    rep = check_naturality("exact_lumping", x -> P_fine * x, y -> P_coarse * y, α,
                           [1.0, 3.0, 2.0, 5.0]; tolerance = 1e-12)
    @test rep.passed
    @test rep.max_defect <= 1e-12
    @test rep.worst_step == :step
    @test rep.event.kind == :naturality_check
    @test rep.event.verification == :checked_runtime
    @test rep.event.error_bound <= 1e-12

    # Multi-step local localization: step 1 exact, step 2 deliberately broken, step 3 exact
    P_bad_coarse = [0.7 0.2;
                    0.3 0.8]
    c = NaturalityCase("three_step_lifecycle",
                       [:survive => (x -> P_fine * x, y -> P_coarse * y),
                        :reproduce => (x -> P_fine * x, y -> P_bad_coarse * y),
                        :disperse => (x -> P_fine * x, y -> P_coarse * y)],
                       α; tolerance = 1e-12)

    local_rep = check_naturality(c, [1.0, 2.0, 3.0, 4.0]; cumulative = false)
    @test !local_rep.passed
    @test local_rep.steps[1].passed
    @test !local_rep.steps[2].passed
    @test local_rep.steps[3].passed           # local step localization isolates step 2!
    @test local_rep.worst_step == :reproduce
    @test local_rep.event.verification == :heuristic
    @test local_rep.event.error_bound == local_rep.max_defect

    cum_rep = check_naturality(c, [1.0, 2.0, 3.0, 4.0]; cumulative = true)
    @test !cum_rep.passed
    @test cum_rep.steps[1].passed
    @test !cum_rep.steps[2].passed
    @test !cum_rep.steps[3].passed            # cumulative defect carries forward into step 3!

    # NamedTuple / Tuple / Dict default metric support
    nt_rep = check_naturality("namedtuple_stats",
                              x -> (mean = sum(x) / 2, total = sum(x)),
                              y -> (mean = y / 2, total = y),
                              s -> s,
                              [2.0, 4.0];
                              source_to_target = sum,
                              tolerance = 1e-12)
    @test nt_rep.passed && nt_rep.max_defect == 0.0

    # Attaches seamlessly to a ModelLedger
    ledger = record_event(ModelLedger(:lumped_model), rep.event)
    @test length(ledger.events) == 1
    @test verification_summary(ledger)[:checked_runtime] == 1

    # Validation
    @test_throws ArgumentError NaturalityCase("bad", [], identity; tolerance = -1.0)
    @test_throws ArgumentError NaturalityCase("bad", [:a => (identity,)], identity)
end
