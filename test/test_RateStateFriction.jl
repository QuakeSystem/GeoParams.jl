using Test
using GeoParams
const RateStateFriction = GeoParams.RateStateFriction
const update_Ω = GeoParams.update_Ω

@testset "RateStateFriction law" begin
    rs = RateStateFriction(0, 0.5, 4.0e-9, 0.011, 0.015, 0.0047, 0, 500)
    @test rs isa RateStateFriction
    @test isbits(rs)
    @test isvolumetric(rs) == false

    # RheologyCalculator reference values, including the Θ floor.
    @test isfinite(update_Ω(rs; ε = Inf, Ω_old = 0.0, dt = 1.0))
    @test isfinite(update_Ω(rs; ε = 0.0, Ω_old = -800.0, dt = 0.0))
    @test update_Ω(rs; ε = 1.0e-12, Ω_old = 2.0, dt = 1.0e3) ≈ 1.9999024186269614
    @test update_Ω(rs; ε = 1.0e-6, Ω_old = 2.0, dt = 1.0e3) ≈ -12.429216196844383

    # ε(τ) and τ(ε) invert above cohesion, and the derivative matches a difference.
    P, Ω = 5.0e7, -2.0
    τ0 = 5.0e6
    ε = compute_εII(rs, τ0; P = P, Ω_old = Ω)
    @test ε > 0
    @test compute_τII(rs, ε; P = P, Ω_old = Ω) ≈ τ0 rtol = 1.0e-10
    δ = 1.0e3
    d_fd = (compute_εII(rs, τ0 + δ; P = P, Ω_old = Ω) - compute_εII(rs, τ0 - δ; P = P, Ω_old = Ω)) / (2δ)
    @test dεII_dτII(rs, τ0; P = P, Ω_old = Ω) ≈ d_fd rtol = 1.0e-4
    # Locked below cohesion.
    @test compute_εII(rs, 0.0; P = P, Ω_old = Ω) == 0.0
    @test dεII_dτII(rs, 0.0; P = P, Ω_old = Ω) == 0.0

    # Keyword override of b changes the rate.
    ε_b = compute_εII(rs, τ0; P = P, Ω_old = Ω, b = 0.02)
    @test ε_b != ε
end

@testset "series composite vs RheologyCalculator" begin
    # SeriesModel(IncompressibleElasticity(3e10), RateStateFriction(...))
    # at ε = 1e-9, P = 5e7, Ω = -5, dt = 1e6. Deviatoric elasticity depends only on G.
    rs = RateStateFriction(0.0, 0.2, 4.0e-9, 0.011, 0.017, 0.05, 0.0, 625.0)
    el = ConstantElasticity(; G = 3.0e10, ν = 0.25)
    c = CompositeRheology((rs, el))
    args = (; dt = 1.0e6, τII_old = 0.0, P = 5.0e7, Ω_old = -5.0)
    τ_ref = 8.822062639363287e6
    τ = compute_τII(c, 1.0e-9, args)
    @test isfinite(τ)
    @test τ ≈ τ_ref rtol = 1.0e-8

    # A seed far from the root stays finite and lands on the same stress.
    # Undamped Newton from this neighbourhood produces a residual ~1e36.
    @test compute_τII(c, 1.0e-9, args; τ_initial = 0.7 * τ_ref) ≈ τ_ref rtol = 1.0e-8
    @test compute_τII(c, 1.0e-9, args; τ_initial = 1.0e8) ≈ τ_ref rtol = 1.0e-8
    @test isfinite(compute_τII(c, 1.0e-9, args; τ_initial = 1.0e3))

    # Explicit state: the solve does not advance Ω. The driver calls update_Ω after.
    ε_rsf = compute_εII(rs, τ; P = args.P, Ω_old = args.Ω_old)
    @test 0 < ε_rsf < 1.0e-9
    Ω1 = update_Ω(rs; ε = ε_rsf, Ω_old = args.Ω_old, dt = args.dt)
    @test isfinite(Ω1)
    @test Ω1 != args.Ω_old
end

@testset "Maxwell creep viscosity" begin
    rs = RateStateFriction(0.0, 0.2, 4.0e-9, 0.011, 0.017, 0.01, 0.0, 500.0)
    η0 = 5.0e26
    G = 3.0e10
    el = ConstantElasticity(; G = G, ν = 0.25)
    c = CompositeRheology((LinearViscous(; η = η0), rs, el))
    dt = 500.0
    # Trial rate of a still-elastic simple shear. Friction is far above this stress, so
    # the equivalent creep viscosity stays on the linear dashpot.
    DII = 4.0e-9 / 150.0e3 + 0.0
    args = (; dt = dt, τII_old = 0.0, P = 5.0e6, Ω_old = 40.0)
    η = maxwell_creep_viscosity(c, DII, args)
    @test isfinite(η)
    @test η ≈ η0 rtol = 1.0e-6

    # Same composite, state that slips at this rate: creep viscosity drops below the dashpot.
    args_slip = (; dt = dt, τII_old = 0.0, P = 5.0e6, Ω_old = -5.0)
    η_slip = maxwell_creep_viscosity(c, DII, args_slip)
    @test isfinite(η_slip)
    @test η_slip < η0

    Gdt = G * dt
    η_ve = inv(inv(η_slip) + inv(Gdt))
    τ = compute_τII(c, DII, args_slip)
    @test η_ve ≈ τ / (2 * DII) rtol = 1.0e-6
end
