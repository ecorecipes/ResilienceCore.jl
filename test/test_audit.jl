using ResilienceCore.Dates: DateTime

@testset "Provenance ledger (DerivationEvent & ModelLedger)" begin
    t1 = DateTime(2026, 11, 29, 8, 0, 0)
    t2 = DateTime(2026, 11, 29, 9, 30, 0)

    e1 = DerivationEvent(:coarsen, :coarse_ipm;
                         inputs = [:fine_ipm],
                         witness = Dict(:partition => [1, 1, 2, 2]),
                         verification = :checked_runtime,
                         error_bound = 0.025,
                         note = "SSD-weighted lumping",
                         time = t1)
    e1_later = DerivationEvent(:coarsen, :coarse_ipm;
                               inputs = [:fine_ipm],
                               witness = Dict(:partition => [1, 1, 2, 2]),
                               verification = :checked_runtime,
                               error_bound = 0.025,
                               note = "SSD-weighted lumping",
                               time = t2)

    # Wall-clock timestamps do not affect mathematical equality or hash (SPEC §49)
    @test e1 == e1_later
    @test hash(e1) == hash(e1_later)
    @test e1.time != e1_later.time

    # Validation guards
    @test_throws ArgumentError DerivationEvent(:compose, :x; verification = :bogus)
    @test_throws ArgumentError DerivationEvent(:approximate, :x; error_bound = -0.1)
    @test_throws ArgumentError DerivationEvent(:approximate, :x; error_bound = Inf)
    @test_throws ArgumentError DerivationEvent(:approximate, :x; error_bound = NaN)

    # Immutable ledger recording & merging
    l_a = ModelLedger(:species_a, [DerivationEvent(:parameterize, :species_a;
                                                   verification = :proved_lean,
                                                   certificate = "fidelity-chain-certificate/1",
                                                   time = t1)],
                      Dict(:domain => "marine"))
    l_b = record_event(ModelLedger(:species_b), e1)
    @test length(derivation_events(l_b)) == 1
    @test derivation_ledger(l_b) === l_b

    comp_ev = DerivationEvent(:compose, :community;
                              inputs = [:species_a, :species_b],
                              verification = :checked_runtime,
                              error_bound = 0.01,
                              note = "UWD pool wiring",
                              time = t2)
    merged = merge_ledgers(:community, [l_a, l_b], comp_ev; metadata = Dict(:stage => "Phase B"))
    @test length(merged.events) == 3
    @test merged.metadata[:domain] == "marine"
    @test merged.metadata[:stage] == "Phase B"
    @test total_error_bound(merged) ≈ 0.035

    vs = verification_summary(merged)
    @test vs[:proved_lean] == 1
    @test vs[:checked_runtime] == 2
    @test vs[:heuristic] == 0
    @test vs[:unverified] == 0

    # Deterministic JSON-ready dict (omits timestamps by default)
    d1 = ledger_dict(merged)
    d2 = ledger_dict(merge_ledgers(:community, [l_a, record_event(ModelLedger(:species_b), e1_later)],
                                   DerivationEvent(:compose, :community;
                                                   inputs = [:species_a, :species_b],
                                                   verification = :checked_runtime,
                                                   error_bound = 0.01,
                                                   note = "UWD pool wiring",
                                                   time = t1);
                                   metadata = Dict(:stage => "Phase B")))
    @test d1 == d2
    @test d1["schema"] == DERIVATION_LEDGER_SCHEMA
    @test d1["total_error_bound"] ≈ 0.035
    @test !haskey(d1["events"][1], "time")
    @test haskey(ledger_dict(merged; include_timestamps = true)["events"][1], "time")

    # Markdown model card rendering
    md = ledger_markdown(merged)
    @test occursin("# Derivation Ledger: `community`", md)
    @test occursin(DERIVATION_LEDGER_SCHEMA, md)
    @test occursin("`fidelity-chain-certificate/1`", md)
    @test occursin("SSD-weighted lumping", md)
end
