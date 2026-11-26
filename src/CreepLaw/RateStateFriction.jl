# Rate-and-state friction as a viscous creep law (Herrendörfer et al., 2018).
#
# This is the scalar law from RheologyCalculator `RateStateFriction`, explicit state:
# the solve reads a frozen `Ω_old`, and `update_Ω` is called by the driver after the
# time step. In a `CompositeRheology` it sits in series (same stress, rates add).

export RateStateFriction, update_Ω, maxwell_creep_viscosity, has_rate_state_friction,
    solve_series_τII, rate_state_element, shear_modulus_of, poisson_ratio_of,
    background_linear_viscosity

"""
    RateStateFriction(; λ=0, μ₀=0.6, V₀=1e-9, a=0.011, b=0.015, L=0.01, C=0, D=1)
    RateStateFriction(λ, μ₀, V₀, a, b, L, C, D)

Rate-and-state frictional viscosity (aging law). Not a plastic yield surface: the
element returns a viscous strain rate at a given stress.

# Fields
- `λ`  fluid-pressure ratio
- `μ₀` reference friction at slip rate `V₀`
- `V₀` reference slip velocity
- `a`, `b` rate and state parameters
- `L`  characteristic slip distance (LaMEM `D_rs`)
- `C`  cohesion
- `D`  fault width (LaMEM `Wf`); `Vp = 2 D ε`

Keywords `a`, `b`, and `D` on the compute functions override the stored values, so one
phase can carry a spatial `b(x)`. The state is not stored on the law: pass `Ω_old`.
`state_update` is explicit. The state is advanced only by [`update_Ω`](@ref).
"""
struct RateStateFriction{T, Uλ, Uμ, UV, Ua, Ub, UL, UC, UD} <: AbstractCreepLaw{T}
    λ::GeoUnit{T, Uλ}
    μ₀::GeoUnit{T, Uμ}
    V₀::GeoUnit{T, UV}
    a::GeoUnit{T, Ua}
    b::GeoUnit{T, Ub}
    L::GeoUnit{T, UL}
    C::GeoUnit{T, UC}
    D::GeoUnit{T, UD}
end

function RateStateFriction(;
        λ = 0.0,
        μ₀ = 0.6,
        V₀ = 1.0e-9,
        a = 0.011,
        b = 0.015,
        L = 0.01,
        C = 0.0,
        D = 1.0,
    )
    gu = _rsf_geounit.((λ, μ₀, V₀, a, b, L, C, D))
    T = mapreduce(g -> typeof(g.val), promote_type, gu)
    gu = map(g -> GeoUnit{T, typeof(g.unit)}(T(g.val), g.unit, g.isdimensional), gu)
    a_val = gu[4].val
    L_val = gu[6].val
    D_val = gu[8].val
    V_val = gu[3].val
    a_val > 0 || throw(ArgumentError("RateStateFriction: a must be > 0, got $a_val"))
    L_val > 0 || throw(ArgumentError("RateStateFriction: L must be > 0, got $L_val"))
    D_val > 0 || throw(ArgumentError("RateStateFriction: D must be > 0, got $D_val"))
    V_val > 0 || throw(ArgumentError("RateStateFriction: V₀ must be > 0, got $V_val"))
    return RateStateFriction{T, map(g -> typeof(g.unit), gu)...}(gu...)
end

RateStateFriction(λ, μ₀, V₀, a, b, L, C, D) =
    RateStateFriction(; λ = λ, μ₀ = μ₀, V₀ = V₀, a = a, b = b, L = L, C = C, D = D)

_rsf_geounit(x::GeoUnit) = x
_rsf_geounit(x::Quantity) = GeoUnit(x)
_rsf_geounit(x::Number) = GeoUnit(float(x) * NoUnits)

function param_info(::RateStateFriction)
    return MaterialParamsInfo(;
        Equation = L"\dot\varepsilon = V_0 \sinh\left(\frac{\max(\tau-C,0)}{a P(1-\lambda)}\right) \exp\left(-\frac{\mu_0 + b \Omega}{a}\right) / D",
    )
end

function show(io::IO, r::RateStateFriction)
    return print(
        io,
        "Rate-and-state friction: μ₀=$(r.μ₀.val), V₀=$(r.V₀.val), a=$(r.a.val), b=$(r.b.val), L=$(r.L.val), D=$(r.D.val)",
    )
end

# ---- coefficient helpers -------------------------------------------------

@inline _rsfT(::Type{T}, x::GeoUnit) where {T} = T(x.val)
@inline _rsfT(::Type{T}, x::Number) where {T} = T(float(x))
@inline _rsfT(::Type{T}, x::Quantity) where {T} = T(float(ustrip(x)))

@inline function _rsf_pick(::Type{T}, override, stored::GeoUnit) where {T}
    return override === nothing ? T(stored.val) : _rsfT(T, override)
end

@inline function _rsf_coeffs(r::RateStateFriction, ::Type{T}; a = nothing, b = nothing, D = nothing) where {T}
    return (
        T(r.λ.val),
        T(r.μ₀.val),
        T(r.V₀.val),
        _rsf_pick(T, a, r.a),
        _rsf_pick(T, b, r.b),
        T(r.L.val),
        T(r.C.val),
        _rsf_pick(T, D, r.D),
    )
end

"""Effective pressure `P (1-λ)`, floored so a zero pressure does not divide."""
@inline function _rsf_Peff(P, λ)
    Peff = P * (1 - λ)
    return Peff > 0 ? Peff : max(abs(Peff), eps(one(Peff)))
end

# sinh(u) * exp(k) without overflowing the product for large u.
@inline function _sinh_exp(u, k)
    u == 0 && return zero(promote_type(typeof(u), typeof(k)))
    if u > 40
        return exp(u + k - 0.6931471805599453) # 0.5*exp(u+k), ln2
    end
    s = sinh(u) * exp(k)
    return isfinite(s) ? s : exp(u + k - 0.6931471805599453)
end

@inline function _cosh_exp(u, k)
    if u > 40
        return exp(u + k - 0.6931471805599453)
    end
    s = cosh(u) * exp(k)
    return isfinite(s) ? s : exp(u + k - 0.6931471805599453)
end

@inline function _rsf_u_k(τ, C, a, Peff, μ₀, b, Ω)
    excess = τ > C ? (τ - C) : zero(τ)
    u = excess / (a * Peff)
    k = -(μ₀ + b * Ω) / a
    return u, k, excess
end

"""
    compute_εII(r::RateStateFriction, τ; P, Ω_old, a, b, D)

Slip-rate strain rate at frozen state. `Vp = 2 V₀ sinh(u) exp(-(μ₀ + b Ω)/a)`, `ε = Vp / (2 D)`.
"""
@inline function compute_εII(
        r::RateStateFriction, τ::Number;
        P = 0, Ω_old = 0, a = nothing, b = nothing, D = nothing, kwargs...,
    )
    T = typeof(float(τ))
    τ, P, Ω = T(float(τ)), _rsfT(T, P), _rsfT(T, Ω_old)
    λ, μ₀, V₀, aa, bb, _, C, DD = _rsf_coeffs(r, T; a = a, b = b, D = D)
    Peff = _rsf_Peff(P, λ)
    u, k, excess = _rsf_u_k(τ, C, aa, Peff, μ₀, bb, Ω)
    excess == 0 && return zero(T)
    Vp = 2 * V₀ * _sinh_exp(u, k)
    return Vp / (2 * DD)
end

@inline function dεII_dτII(
        r::RateStateFriction, τ::Number;
        P = 0, Ω_old = 0, a = nothing, b = nothing, D = nothing, kwargs...,
    )
    T = typeof(float(τ))
    τ, P, Ω = T(float(τ)), _rsfT(T, P), _rsfT(T, Ω_old)
    λ, μ₀, V₀, aa, bb, _, C, DD = _rsf_coeffs(r, T; a = a, b = b, D = D)
    Peff = _rsf_Peff(P, λ)
    u, k, excess = _rsf_u_k(τ, C, aa, Peff, μ₀, bb, Ω)
    excess == 0 && return zero(T)
    # dε/dτ = V₀ cosh(u) exp(k) / (D a Peff)
    return V₀ * _cosh_exp(u, k) / (DD * aa * Peff)
end

"""
    compute_τII(r::RateStateFriction, ε; P, Ω_old, a, b, D)

Closed-form stress of this element alone (asinh). The series composite uses
[`solve_series_τII`](@ref) instead, because elasticity and other dashpots share the stress.
"""
@inline function compute_τII(
        r::RateStateFriction, ε::Number;
        P = 0, Ω_old = 0, a = nothing, b = nothing, D = nothing, kwargs...,
    )
    T = typeof(float(ε))
    ε, P, Ω = T(float(ε)), _rsfT(T, P), _rsfT(T, Ω_old)
    λ, μ₀, V₀, aa, bb, _, C, DD = _rsf_coeffs(r, T; a = a, b = b, D = D)
    Peff = _rsf_Peff(P, λ)
    ε_pos = ε > 0 ? ε : zero(T)
    ek = (μ₀ + bb * Ω) / aa
    # asinh(z) ~ ln(2z) once z would overflow
    if ek > 700
        μd = aa * (log(2 * DD * max(ε_pos, eps(T)) / V₀) + ek)
    else
        z = (DD * ε_pos / V₀) * exp(ek)
        μd = aa * asinh(z)
    end
    return Peff * μd + C
end

@inline function dτII_dεII(r::RateStateFriction, ε::Number; kwargs...)
    dε = dεII_dτII(r, compute_τII(r, ε; kwargs...); kwargs...)
    return dε > 0 ? inv(dε) : typeof(float(ε))(Inf)
end

"""
    update_Ω(r::RateStateFriction; ε, Ω_old, dt, Vp=nothing)

Aging law. `Θ = exp(Ω)` is integrated exactly over the step and floored before the log.
Pass `Vp` to override `Vp = 2 D ε` (used when the slip rate was already clamped).
"""
@inline function update_Ω(
        r::RateStateFriction; ε = 0, Ω_old = 0, dt = 0, Vp = nothing,
        a = nothing, b = nothing, D = nothing, kwargs...,
    )
    T = typeof(float(Ω_old))
    Ω_old, dt = _rsfT(T, Ω_old), _rsfT(T, dt)
    _, _, V₀, _, _, L, _, DD = _rsf_coeffs(r, T; a = a, b = b, D = D)
    Vp_ = Vp === nothing ? 2 * DD * _rsfT(T, ε) : _rsfT(T, Vp)
    Vp_ < 0 && (Vp_ = zero(T))
    if Vp_ * dt / L <= 1.0e-6
        Θ = exp(Ω_old) * (1 - Vp_ * dt / L) + V₀ * dt / L
    else
        Θ = V₀ / Vp_ + (exp(Ω_old) - V₀ / Vp_) * exp(-Vp_ * dt / L)
    end
    Θ_use = isfinite(Θ) ? Θ : zero(T)
    return log(max(Θ_use, T(1.0e-300)))
end

# The composite walkers live in CompositeRheologies/RateStateSeries.jl,
# which is included after Parallel and CompositeRheology exist.
@inline has_rate_state_friction(::RateStateFriction) = true
