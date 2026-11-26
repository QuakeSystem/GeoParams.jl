# Series solver and grid helpers for RateStateFriction.
# Included after Parallel, CompositeRheology, ConstantElasticity and LinearViscous.

import GeoParams: AbstractMaterialParamsStruct

# ---- walking a composite -------------------------------------------------

@inline has_rate_state_friction(p::Parallel) = has_rate_state_friction(p.elements)
@inline has_rate_state_friction(::Any) = false
@inline has_rate_state_friction(::Tuple{}) = false
@inline has_rate_state_friction(t::Tuple) = has_rate_state_friction(t[1]) || has_rate_state_friction(Base.tail(t))
@inline has_rate_state_friction(c::CompositeRheology) = has_rate_state_friction(c.elements)
@inline has_rate_state_friction(r::AbstractMaterialParamsStruct) = has_rate_state_friction(r.CompositeRheology[1])

@inline _rsf_law(r::RateStateFriction, rest...) = r
@inline _rsf_law(p::Parallel, rest...) = _rsf_law(p.elements..., rest...)
@inline _rsf_law(::Any, rest...) = _rsf_law(rest...)
@inline _rsf_law() = nothing

"""The `RateStateFriction` element inside a series composite."""
@inline rate_state_element(c::CompositeRheology) = _rsf_law(c.elements...)
@inline rate_state_element(r::AbstractMaterialParamsStruct) = rate_state_element(r.CompositeRheology[1])

@inline _G_val(e::ConstantElasticity) = float(e.G.val)
@inline _G_val(::Any) = 0.0
@inline _G_sum(::Tuple{}) = 0.0
@inline _G_sum(t::Tuple) = _G_val(t[1]) + _G_sum(Base.tail(t))
@inline shear_modulus_of(c::CompositeRheology) = _G_sum(c.elements)
@inline shear_modulus_of(r::AbstractMaterialParamsStruct) = shear_modulus_of(r.CompositeRheology[1])

@inline _ν_val(e::ConstantElasticity) = float(e.ν.val)
@inline _ν_val(::Any) = nothing
@inline _ν_find(::Tuple{}) = 0.25
@inline function _ν_find(t::Tuple)
    ν = _ν_val(t[1])
    return ν === nothing ? _ν_find(Base.tail(t)) : ν
end
@inline poisson_ratio_of(c::CompositeRheology) = _ν_find(c.elements)
@inline poisson_ratio_of(r::AbstractMaterialParamsStruct) = poisson_ratio_of(r.CompositeRheology[1])

@inline _invη(v::LinearViscous) = inv(float(v.η.val))
@inline _invη(::Any) = 0.0
@inline _invη_sum(::Tuple{}) = 0.0
@inline _invη_sum(t::Tuple) = _invη(t[1]) + _invη_sum(Base.tail(t))

"""Harmonic background of the `LinearViscous` elements. `Inf` when there is none."""
@inline function background_linear_viscosity(c::CompositeRheology)
    invη = _invη_sum(c.elements)
    return invη > 0 ? inv(invη) : Inf
end

# ---- safeguarded series solve ------------------------------------------

@inline function _series_residual(v, τ, εII, args)
    return εII - compute_εII(v, τ, args)
end

function _friction_scale(v::CompositeRheology, args)
    r = rate_state_element(v)
    r === nothing && return one(float(get(args, :P, 1.0)))
    T = Float64
    P = _rsfT(T, get(args, :P, 0.0))
    Ω = _rsfT(T, get(args, :Ω_old, 0.0))
    aa = haskey(args, :a) && args.a !== nothing ? _rsfT(T, args.a) : T(r.a.val)
    bb = haskey(args, :b) && args.b !== nothing ? _rsfT(T, args.b) : T(r.b.val)
    λ = T(r.λ.val)
    μ₀ = T(r.μ₀.val)
    C = T(r.C.val)
    Peff = _rsf_Peff(P, λ)
    return Peff * (abs(μ₀) + abs(bb * Ω) + 10 * abs(aa)) + abs(C) + one(Peff)
end

function _bisect_series_τII(v, εII, args; tol = 1.0e-12, max_iter = 80)
    T = typeof(float(εII))
    lo = zero(T)
    hi = T(max(4 * shear_modulus_of(v) * float(get(args, :dt, 1.0)) * max(εII, zero(T)), _friction_scale(v, args), one(T)))
    flo = _series_residual(v, lo, εII, args)
    fhi = _series_residual(v, hi, εII, args)
    for _ in 1:24
        (isfinite(fhi) && fhi <= 0) && break
        hi *= 10
        fhi = _series_residual(v, hi, εII, args)
    end
    scale = max(abs(εII), T(1.0e-30))
    best = isfinite(flo) && abs(flo) <= abs(fhi) ? lo : hi
    best_f = isfinite(flo) && abs(flo) <= abs(fhi) ? flo : fhi
    for _ in 1:max_iter
        mid = (lo + hi) / 2
        (hi - lo) <= tol * max(abs(hi), one(T)) && return mid
        fm = _series_residual(v, mid, εII, args)
        if !isfinite(fm)
            hi = mid
            continue
        end
        if abs(fm) < abs(best_f)
            best = mid
            best_f = fm
        end
        abs(fm) <= tol * scale && return mid
        if isfinite(flo) && flo * fm > 0
            lo = mid
            flo = fm
        else
            hi = mid
        end
    end
    return isfinite(best) ? best : (lo + hi) / 2
end

"""
    τ = solve_series_τII(v::CompositeRheology, εII, args; τ_initial=nothing, tol=1e-6)

Newton solve of `εII = Σ ε_i(τ)` with a line search, then bisection if a step is
non-finite or does not shrink the residual. Used for composites that contain
[`RateStateFriction`](@ref). The undamped Newton in `local_iterations_εII` can
jump to a residual of 1e36 on this law.
"""
function solve_series_τII(
        v::CompositeRheology, εII, args;
        tol = 1.0e-6, verbose = false, max_iter = 40, τ_initial = nothing,
    )
    T = typeof(float(εII))
    εII = T(εII)
    εII <= 0 && return zero(T)
    tol_use = min(T(tol), T(1.0e-14))
    scale = max(abs(εII), T(1.0e-30))
    τ = if τ_initial === nothing
        compute_τII_harmonic(v, εII, args)
    else
        T(τ_initial)
    end
    (!isfinite(τ) || τ < 0) && (τ = T(_friction_scale(v, args)))
    f = _series_residual(v, τ, εII, args)
    abs(f) <= tol_use * scale && return τ
    τ_cap = T(_friction_scale(v, args))
    for _ in 1:max_iter
        dε = dεII_dτII(v, τ, args)
        (isfinite(dε) && dε > 0) || break
        Δ = f / dε
        cap = max(abs(τ), τ_cap)
        abs(Δ) > cap && (Δ = copysign(cap, Δ))
        step = Δ
        accepted = false
        τ_try = τ
        f_try = f
        for _ls in 1:30
            τ_new = τ + step
            τ_new < 0 && (τ_new = zero(T))
            if !isfinite(τ_new)
                step *= T(0.5)
                continue
            end
            f_new = _series_residual(v, τ_new, εII, args)
            if isfinite(f_new) && abs(f_new) < abs(f)
                τ_try = τ_new
                f_try = f_new
                accepted = true
                break
            end
            step *= T(0.5)
            abs(step) <= eps(T) * cap && break
        end
        accepted || break
        rel = abs(τ_try - τ) / max(abs(τ_try), one(T))
        τ = τ_try
        f = f_try
        (abs(f) <= tol_use * scale && rel <= tol_use) && return τ
        abs(f) <= tol_use * scale && return τ
    end
    return _bisect_series_τII(v, εII, args; tol = tol_use)
end

"""
    η = maxwell_creep_viscosity(v::CompositeRheology, DII, args)

Creep viscosity whose Maxwell combination with elasticity reproduces the series stress
at trial rate `DII`. `DII` already contains `τ_old / (2 G dt)`, so `args.τII_old` must be 0.

```
η_ve = τ / (2 DII) = 1 / (1/η + 1/(G dt))
```

When the response is elastic (the fault is locked) the inversion is singular and the
background `LinearViscous` viscosity is returned.
"""
function maxwell_creep_viscosity(v::CompositeRheology, DII, args)
    T = typeof(float(DII))
    DII_use = T(DII)
    η_bg = background_linear_viscosity(v)
    G = shear_modulus_of(v)
    dt = float(get(args, :dt, 1.0))
    Gdt = G * dt
    if !(DII_use > 0) || !isfinite(DII_use)
        return isfinite(η_bg) ? η_bg : (Gdt > 0 ? Gdt * 1.0e6 : T(1.0e30))
    end
    τ = compute_τII(v, DII_use, args)
    τ = float(first(τ))
    (!isfinite(τ) || τ < 0) && return isfinite(η_bg) ? η_bg : T(1.0e30)
    η_ve = τ / (2 * DII_use)
    η_ve0 = if isfinite(η_bg) && Gdt > 0
        inv(inv(η_bg) + inv(Gdt))
    elseif Gdt > 0
        Gdt
    else
        η_bg
    end
    if !isfinite(η_ve) || (isfinite(η_ve0) && η_ve >= η_ve0 * (1 - 1.0e-8))
        return isfinite(η_bg) ? η_bg : η_ve0
    end
    if !(Gdt > 0)
        return η_ve
    end
    inv_c = inv(η_ve) - inv(Gdt)
    if !(inv_c > 0) || !isfinite(inv_c)
        return isfinite(η_bg) ? η_bg : η_ve
    end
    return inv(inv_c)
end
