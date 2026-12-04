### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ ac552774-8faa-11ef-257f-ad04db824377
using Unitful

# ╔═╡ 2c98922d-4d5f-421f-bd6b-58b420e7536b
using Plots

# ╔═╡ 2ebbb9e5-c7ec-41fb-8178-b306f97a1698
begin
	using Random
	using PlutoUI
	using LinearAlgebra
	using Distributions: Uniform, Bernoulli
end

# ╔═╡ efdd6d2d-2f5b-49a6-910b-098899bc59e3
md"""
# Exersice 1: Methods of solving ODE

Open this notebook in Pluto with Julia 1.10 or newer. On first open, Pluto resolves compatible package versions. Keep `resonance.dat` beside the notebook.
"""

# ╔═╡ 33699dc6-4d43-480f-905e-2674db611b22
md"""
### Simulation Parameters

#### Charge and Mass
**Charge**: ``q`` = $(@bind q_e Slider(-5.0:0.1:5.0, default=-1.0, show_value=true)) elementary charges

**Mass**: ``m`` = $(@bind m Slider([0.00051099895u"GeV/c^2"; 0.1u"GeV/c^2":0.1u"GeV/c^2":20.0u"GeV/c^2"], default=0.00051099895u"GeV/c^2", show_value=true))

**Relativistic propagation**: $(@bind relativistic CheckBox(default=false)) (required for Task 3; use nonrelativistic dynamics for Task 1 only when v ≪ c).

#### Electric Field

``E_x`` = $(@bind Ex Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=10.0u"V/m", show_value=true))

``E_y`` = $(@bind Ey Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=0.0u"V/m", show_value=true))

``E_z`` = $(@bind Ez Slider(0.0u"V/m":0.1u"V/m":10.0u"V/m", default=0.0u"V/m", show_value=true))

#### Magnetic Field

``B_x`` = $(@bind Bx Slider(0.0u"T":0.1u"T":10.0u"T", default=0.0u"T", show_value=true))

``B_y`` = $(@bind By Slider(0.0u"T":0.1u"T":10.0u"T", default=0.0u"T", show_value=true))

``B_z`` = $(@bind Bz Slider([0.0u"T"; 0.001u"T"; 0.1u"T":0.1u"T":10.0u"T"], default=0.001u"T", show_value=true))

#### Initial Conditions

``t_0`` = $(@bind t0 Slider(0.0u"ns":0.1u"ns":10.0u"ns", default=0.0u"ns", show_value=true))

``x_0`` = $(@bind x0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``y_0`` = $(@bind y0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``z_0`` = $(@bind z0 Slider(0.0u"m":0.1u"m":10.0u"m", default=0.0u"m", show_value=true))

``p_{x_0}`` = $(@bind px0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

``p_{y_0}`` = $(@bind py0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

``p_{z_0}`` = $(@bind pz0 Slider(0.0u"GeV/c":0.1u"GeV/c":10.0u"GeV/c", default=0.0u"GeV/c", show_value=true))

#### Simulation Time and Time Step
``t_{\text{max}}`` = $(@bind tmax Slider(0.0u"ns":1.0u"ns":50.0u"ns", default=10.0u"ns", show_value=true))

``Δt`` = $(@bind dt Slider(0.01u"ns":0.01u"ns":1.0u"ns", default=0.01u"ns", show_value=true))
"""

# ╔═╡ cc9d7ea9-91ce-472c-abfe-a67d8d55403e
begin
	const GeV_to_J = 1.60218e-10u"J/GeV"
	const c = 299792458.0u"m/s"
	const c_1 = 1.0u"c"
end


# ╔═╡ 0aee2d4a-42fb-4569-b199-d7535d811baa
# Equations of motion

function eom(r, par)
    # Unpack the variables from the state vector u
    # r = [t, x, y, z, E, px, py, pz]
    t, x, y, z = r[1], r[2], r[3], r[4]
    En, px, py, pz = r[5], r[6], r[7], r[8]

    # Unpack parameters
    q, m_GeV, E, B = par

    m = m_GeV * GeV_to_J * c_1^2 / c^2
    px_si = px * GeV_to_J * c_1 / c
    py_si = py * GeV_to_J * c_1 / c
    pz_si = pz * GeV_to_J * c_1 / c

    # Recompute the mass-shell energy at every integration stage.
    m > zero(m) || throw(ArgumentError("Mass must be positive"))
    energy_si = sqrt((px_si^2 + py_si^2 + pz_si^2)*c^2 + m^2*c^4)
    use_relativistic = length(par) > 4 ? par[5] : false
    vx = use_relativistic ? px_si*c^2 / energy_si : px_si / m
    vy = use_relativistic ? py_si*c^2 / energy_si : py_si / m
    vz = use_relativistic ? pz_si*c^2 / energy_si : pz_si / m
    !use_relativistic && vx^2 + vy^2 + vz^2 >= c^2 &&
        throw(ArgumentError("Nonrelativistic velocity reaches c; enable relativistic propagation"))
    Ex, Ey, Ez = E[1], E[2], E[3]
    Bx, By, Bz = B[1], B[2], B[3]

    # Lorentz force in SI units (momentum derivatives) using F = q * (E + v × B)
    dpx = q * (Ex + vy * Bz - vz * By)
    dpy = q * (Ey + vz * Bx - vx * Bz)
    dpz = q * (Ez + vx * By - vy * Bx)

    # Convert the force back to GeV/c for updating momentum
    dpx_GeV = dpx / (GeV_to_J * c_1 / c)
    dpy_GeV = dpy / (GeV_to_J * c_1 / c)
    dpz_GeV = dpz / (GeV_to_J * c_1 / c)


    # Return derivatives: [dt/dt, dx/dt, dy/dt, dz/dt, dEn/dt, dpx/dt, dpy/dt, dpz/dt]
    return [1.0u"s/s", vx, vy, vz, uconvert(u"GeV/s", q*(Ex*vx + Ey*vy + Ez*vz)), dpx_GeV, dpy_GeV, dpz_GeV]
end


# ╔═╡ 096a3b73-bdce-4a38-9ce0-bb186601c2e4
# To keep state vector in the right dimension
function dimensions(r)
	r[1] = uconvert(u"ns",    r[1])
	r[2] = uconvert(u"m",     r[2])
	r[3] = uconvert(u"m",     r[3])
	r[4] = uconvert(u"m",     r[4])
	r[5] = uconvert(u"GeV",   r[5])
	r[6] = uconvert(u"GeV/c", r[6])
	r[7] = uconvert(u"GeV/c", r[7])
	r[8] = uconvert(u"GeV/c", r[8])
    return r
end


# ╔═╡ 884fc9f1-139a-49c4-bb0e-735715db0e84
# Euler method
function euler(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
        dimensions(r)
    	push!(rs, copy(r))

r = r .+ dt .* f(r, par)
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end


# ╔═╡ 4173869b-55f8-458f-8789-af44d022ebfd
# Predictor-corrector method
function predictor_corrector(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
        dimensions(r)
   		push!(rs, copy(r))

		r_pred = r .+ dt * f(r, par)

        r = r .+ (dt / 2) .* (f(r, par) .+ f(r_pred, par))
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end


# ╔═╡ acf9c865-02a4-488c-b0b2-11c9adbe4f83
# Runge-Kutta (RK4) method
function runge_kutta_4(f, r0, par, tmax, dt)
    dt > zero(dt) || throw(ArgumentError("Time step must be positive"))
    tmax >= r0[1] || throw(ArgumentError("Final time must not precede initial time"))
    ts = (r0[1]+dt):dt:tmax  # Time steps
    n = length(ts)   # Number of steps
    r = copy(r0)     # Initial condition
    rs = []          # To store the trajectory
	m = par[2]

    # Iterate through each time step
    for t in ts
		dimensions(r)
        push!(rs, copy(r))

        k1 = dt * f(r, par)
        k2 = dt * f(r .+ 0.5 .* k1, par)
        k3 = dt * f(r .+ 0.5 .* k2, par)
        k4 = dt * f(r .+ k3, par)

               r = r .+ (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
    end

	dimensions(r)
    push!(rs, copy(r))
    return rs
end


# ╔═╡ 01ffa2e0-d25d-4694-aed7-537b4535e1ab
begin
	E = [Ex, Ey, Ez]
	B = [Bx, By, Bz]
	e = 1.60217663e-19u"C"
	q = q_e*e
	par = [q, m, E, B, relativistic]
	
	# Define the initial conditions
	r0 = [t0, x0, y0, z0, 0.0u"GeV", px0, py0, pz0] # (t,x,y,z,En,px,py,pz)
	r0[5] = relativistic ? sqrt(c_1^2*(r0[6]^2 + r0[7]^2 + r0[8]^2) + c_1^4*m^2) : m*c_1^2 + (r0[6]^2 + r0[7]^2 + r0[8]^2)/(2m)
end


# ╔═╡ f51c7da5-9596-4eeb-bbdd-3bb15396e8be
let
    rstart = copy(r0)
    rstart[6] = 4.0e-6u"GeV/c"
    rstart[5] = sqrt(
        c_1^2 * (rstart[6]^2 + rstart[7]^2 + rstart[8]^2) +
        c_1^4 * par[2]^2
    )

    par_plot = [
        par[1], par[2],
        [10.0u"V/m", 0.0u"V/m", 0.0u"V/m"],
        [0.0u"T", 0.0u"T", 0.01u"T"],
        false
    ]

    panels = plot(layout=(1, 3), size=(1400, 400))
    step = 0.01u"ns"

    for (name, solver) in (
        ("Euler", euler),
        ("Predictor-corrector", predictor_corrector),
        ("RK4", runge_kutta_4)
    )
        trajectory = solver(eom, rstart, par_plot, 20.0u"ns", step)
        times = [ustrip(u"ns", r[1]) for r in trajectory]
        xs = [ustrip(u"mm", r[2]) for r in trajectory]
        ys = [ustrip(u"mm", r[3]) for r in trajectory]

        plot!(panels[1], times, xs; label=name)
        plot!(panels[2], times, ys; label=name)
        plot!(panels[3], xs, ys; label=name)
    end

    plot!(panels[1]; title="x(t), Δt = 0.01 ns",
          xlabel="Time (ns)", ylabel="x (mm)")
    plot!(panels[2]; title="y(t), Δt = 0.01 ns",
          xlabel="Time (ns)", ylabel="y (mm)")
    plot!(panels[3]; title="Trajectory, Δt = 0.01 ns",
          xlabel="x (mm)", ylabel="y (mm)", aspect_ratio=:equal)

    panels
end

# ╔═╡ ae80b23a-9c61-453d-a0f9-8e479fdd4168
let
    rstart = copy(r0)
    rstart[6] = 4.0e-6u"GeV/c"
    rstart[5] = sqrt(
        c_1^2 * (rstart[6]^2 + rstart[7]^2 + rstart[8]^2) +
        c_1^4 * par[2]^2
    )

    par_plot = [
        par[1], par[2],
        [10.0u"V/m", 0.0u"V/m", 0.0u"V/m"],
        [0.0u"T", 0.0u"T", 0.01u"T"],
        false
    ]

    panels = plot(layout=(1, 3), size=(1400, 400))
    step = 0.04u"ns"

    for (name, solver) in (
        ("Euler", euler),
        ("Predictor-corrector", predictor_corrector),
        ("RK4", runge_kutta_4)
    )
        trajectory = solver(eom, rstart, par_plot, 20.0u"ns", step)
        times = [ustrip(u"ns", r[1]) for r in trajectory]
        xs = [ustrip(u"mm", r[2]) for r in trajectory]
        ys = [ustrip(u"mm", r[3]) for r in trajectory]

        plot!(panels[1], times, xs; label=name)
        plot!(panels[2], times, ys; label=name)
        plot!(panels[3], xs, ys; label=name)
    end

    plot!(panels[1]; title="x(t), Δt = 0.04 ns",
          xlabel="Time (ns)", ylabel="x (mm)")
    plot!(panels[2]; title="y(t), Δt = 0.04 ns",
          xlabel="Time (ns)", ylabel="y (mm)")
    plot!(panels[3]; title="Trajectory, Δt = 0.04 ns",
          xlabel="x (mm)", ylabel="y (mm)", aspect_ratio=:equal)

    panels
end

# ╔═╡ 34a7d0ef-8b12-4b91-99e9-965201cebf39
let
    rstart = copy(r0)
    rstart[6] = 4.0e-6u"GeV/c"
    rstart[5] = sqrt(
        c_1^2 * (rstart[6]^2 + rstart[7]^2 + rstart[8]^2) +
        c_1^4 * par[2]^2
    )

    par_plot = [
        par[1], par[2],
        [10.0u"V/m", 0.0u"V/m", 0.0u"V/m"],
        [0.0u"T", 0.0u"T", 0.01u"T"],
        false
    ]

    panels = plot(layout=(1, 3), size=(1400, 400))
    step = 0.04u"ns"

    for (name, solver) in (
        ("Euler", euler),
        ("Predictor-corrector", predictor_corrector),
        ("RK4", runge_kutta_4)
    )
        trajectory = solver(eom, rstart, par_plot, 20.0u"ns", step)
        times = [ustrip(u"ns", r[1]) for r in trajectory]
        xs = [ustrip(u"mm", r[2]) for r in trajectory]
        ys = [ustrip(u"mm", r[3]) for r in trajectory]

        plot!(panels[1], times, xs; label=name)
        plot!(panels[2], times, ys; label=name)
        plot!(panels[3], xs, ys; label=name)
    end

    plot!(panels[1]; title="x(t), Δt = 0.04 ns",
          xlabel="Time (ns)", ylabel="x (mm)")
    plot!(panels[2]; title="y(t), Δt = 0.04 ns",
          xlabel="Time (ns)", ylabel="y (mm)")
    plot!(panels[3]; title="Trajectory, Δt = 0.04 ns",
          xlabel="x (mm)", ylabel="y (mm)", aspect_ratio=:equal)

    panels
end


# ╔═╡ 224af2f9-e334-4289-8890-46393cc193bc
rs = runge_kutta_4(eom, r0, par, tmax, dt)
# rs = euler(eom, r0, par, tmax, dt)
# rs = predictor_corrector(eom, r0, par, tmax, dt)


# ╔═╡ 96002c68-50b6-409b-ad31-c2a7967414b0
(dt, tmax, first(rs)[1], last(rs)[1])#


# ╔═╡ 5a3cdea5-5140-43cb-a609-ae96161967ce
begin
    rs_euler = euler(eom, r0, par, tmax, dt)
    rs_pc    = predictor_corrector(eom, r0, par, tmax, dt)
    rs_rk4   = runge_kutta_4(eom, r0, par, tmax, dt)
end


# ╔═╡ 042212eb-684d-446b-9785-3c127ad9f732
md"""
# Exersice 2: MC Simulation of the resonance mass
"""

# ╔═╡ 39481270-26dc-4eb3-9fd1-d83ac1f4bf03
begin
	file_path = joinpath(@__DIR__, "resonance.dat")
	data = open(file_path) do io
		split(readline(io)) == ["x", "y"] ||
			throw(ArgumentError("Expected columns x (bin centre) and y (count) in resonance.dat"))
		x = Float64[]
		y = Int[]
		for line in eachline(io)
			isempty(strip(line)) && continue
			fields = split(line)
			length(fields) == 2 || throw(ArgumentError("Expected two columns in resonance.dat: $line"))
			push!(x, parse(Float64, fields[1]))
			push!(y, parse(Int, fields[2]))
		end
		(; x, y)
	end
end


# ╔═╡ ddefd433-a462-4fd9-807f-8e3a45cf07f5
begin
	bin_positions = data.x
	bin_contents = data.y
	bin_width = bin_positions[2] - bin_positions[1]
	bin_edges = [bin_positions .- bin_width/2; bin_positions[end] + bin_width/2]
end


# ╔═╡ 204b5c14-5ae3-4fba-8546-16184faa6c20
begin
    using Statistics, Distributions

    jpsi_peak_width = let
        masses = Float64.(bin_positions)
        counts = Float64.(bin_contents)
        centre = masses[argmax(counts)]
        offset = masses .- centre

        # Use bins 50–100 MeV/c² away from the peak to fit the background.
        sidebands = (abs.(offset) .>= 50) .& (abs.(offset) .<= 100)
        peak_bins = findall(abs.(offset) .<= 30)
        design = hcat(ones(length(masses)), offset)
        background_fit = LinearAlgebra.qr(design[sidebands, :])

        function measure_width(hist_counts)
            coefficients = background_fit \ hist_counts[sidebands]
            signal = hist_counts .- design * coefficients
            peak = peak_bins[argmax(signal[peak_bins])]
            half_height = signal[peak] / 2

            left_bin = findprev(x -> x <= half_height, signal, peak - 1)
            right_bin = findnext(x -> x <= half_height, signal, peak + 1)

            if left_bin === nothing || right_bin === nothing
                return nothing
            end

            crossing(i, j) = masses[i] +
                (half_height - signal[i]) * (masses[j] - masses[i]) /
                (signal[j] - signal[i])

            left = crossing(left_bin, left_bin + 1)
            right = crossing(right_bin - 1, right_bin)
            (; left, right, fwhm = right - left)
        end

        measured = measure_width(counts)
        measured === nothing && error("Could not find both half-maximum crossings.")

       rng = Random.MersenneTwister(108)
        bin_models = Poisson.(counts)
        widths = Float64[]

        for _ in 1:5000
            result = measure_width(rand.(Ref(rng), bin_models))
            if result !== nothing
                push!(widths, result.fwhm)
            end
        end

        (
            peak_bin_MeV_c2 = centre,
            left_half_max_MeV_c2 = measured.left,
            right_half_max_MeV_c2 = measured.right,
            fwhm_MeV_c2 = measured.fwhm,
            statistical_uncertainty_MeV_c2 = std(widths),
            successful_resamples = length(widths)
        )
    end
end

# ╔═╡ 01e2eca6-ae5c-4bf1-a22a-cea64b869d9b
num_samples = 10000

# ╔═╡ 5d352f88-8d33-4d0d-ad57-9bbb99773831
pdf = histogram(bin_positions, weights=bin_contents, bins=bin_edges, xlabel="Mass (MeV/c²)", ylabel="Candidates", title="Histogram of Resonance Data", legend=false)

# ╔═╡ 7df5fae0-614e-4c36-a073-680e7aaec332
begin
    cdf_values = cumsum(bin_contents) ./ sum(bin_contents)

    cdf = bar(
        bin_positions, cdf_values;
        bar_width=bin_width,
        xlabel="Mass (MeV/c²)",
        ylabel="Cumulative probability",
        title="CDF of Resonance Data",
        ylim=(0, 1),
        label=false
    )
end

# ╔═╡ 459b7567-d5fc-464d-9561-3c5141469df9
# Hit and miss method

function hit_and_miss_sampling(bin_contents, bin_positions, num_samples)	
	max_bin_content = maximum(bin_contents)
	accepted_samples_hm = zeros(lastindex(bin_positions))
	for i in 1:num_samples
		random_x = rand(eachindex(bin_positions)) # include the last bin
		random_y = rand() * max_bin_content
		
    	if random_y <= bin_contents[random_x]
    accepted_samples_hm[random_x] += 1
end
	end
	return accepted_samples_hm
end


# ╔═╡ 3567a205-65fb-4a28-a4f1-4334587e510d
begin
    accepted_samples_hm = hit_and_miss_sampling(
        bin_contents, bin_positions, num_samples
    )
    efficiency_hm = sum(accepted_samples_hm) / num_samples

    bar(
        bin_positions, accepted_samples_hm;
        bar_width=bin_width,
        xlabel="Mass (MeV/c²)",
        ylabel="Accepted events",
        title="Hit-and-miss sampling (N = $num_samples)",
        label=false
    )
end


# ╔═╡ 1f343f67-f6b5-4111-a2cb-8540d279d02f
let
   panels = plot(layout=(1, 3), size=(1500, 500))

    for (i, N) in enumerate((10, 1000, 10000))
        counts = hit_and_miss_sampling(bin_contents, bin_positions, N)
        eff = sum(counts) / N

        bar!(panels[i], bin_positions, counts;
             bar_width=bin_width,
             title="N = $N, efficiency = $(round(eff, digits=3))",
             xlabel="Mass (MeV/c²)",
             ylabel="Accepted events",
             label=false)
    end

    panels
end

# ╔═╡ 93a82374-9227-401e-b875-c453e08ddafa
# Inverse CDF method
function inverse_cdf_sampling(cdf_values, bin_positions, num_samples)
    accepted_samples_inv = zeros(Int, length(bin_positions))

    for i in 1:num_samples
        u = max(rand(), nextfloat(0.0))
        k = findfirst(>=(u), cdf_values)
        accepted_samples_inv[k] += 1
    end

    return accepted_samples_inv
end


# ╔═╡ d339e66c-6c43-46fd-af99-dc7a8eb6520d
begin
    accepted_samples_inv = inverse_cdf_sampling(
        cdf_values, bin_positions, num_samples
    )

    bar(
        bin_positions, accepted_samples_inv;
        bar_width=bin_width,
        xlabel="Mass (MeV/c²)",
        ylabel="Sampled events",
        title="Inverse CDF sampling (N = $num_samples)",
        label=false
    )
end


# ╔═╡ f1381b68-e31d-446b-91d2-d7f76d4a24ff
let
    panels = plot(layout=(1, 3), size=(1500, 500))

    for (i, N) in enumerate((10, 1000, 10000))
        counts = inverse_cdf_sampling(cdf_values, bin_positions, N)

        bar!(panels[i], bin_positions, counts;
             bar_width=bin_width,
             title="Inverse CDF: N = $N",
             xlabel="Mass (MeV/c²)",
             ylabel="Sampled events",
             label=false)
    end

    panels
end

# ╔═╡ b85856c4-b722-4f0c-a3f3-7566938173da
# Sample continuous resonance masses using the inverse CDF
function sample_values(cdf_values, bin_positions, events)
    values = Float64[]
    width = bin_positions[2] - bin_positions[1]

    for i in 1:events
        u = max(rand(), nextfloat(0.0))
        k = findfirst(>=(u), cdf_values)
        previous = k == 1 ? 0.0 : cdf_values[k - 1]
        probability = cdf_values[k] - previous

        mass = bin_positions[k] - width/2 +
               width * (u - previous) / probability
        push!(values, mass)
    end

    return values
end


# ╔═╡ 1b9921eb-746b-4fdf-b5e2-f83c87c989e5
function chi2(sample, data)
    if length(sample) != length(data)
        throw(ArgumentError("Histograms must have the same number of bins"))
    end

    N = sum(sample)
    N > 0 || throw(ArgumentError("No accepted events"))

    expected = N .* data ./ sum(data)
    positive = expected .> 0
    any(sample[.!positive] .> 0) && return Inf

    chi2_values = (sample[positive] .- expected[positive]).^2 ./ expected[positive]
    return sum(chi2_values)
end


# ╔═╡ b0b544b1-e26c-49d8-87cf-1002142534c7
chi2_hm = chi2(accepted_samples_hm, bin_contents)

# ╔═╡ 7c274fb6-ccfe-484e-9c5b-321225186cb6
chi2_inv = chi2(accepted_samples_inv, bin_contents)

# ╔═╡ d2c1d638-f2c1-4834-9235-a9d55dbaa866
function efficiency(sample, num_samples)
    return sum(sample) / num_samples
end


# ╔═╡ 9431493e-8a10-4af6-904b-c1a03625932c
eff_inv = efficiency(accepted_samples_inv, num_samples)

# ╔═╡ 33074b6a-c172-4544-a575-0649e7664632
let
    results = NamedTuple[]

    for N in (10, 1000, 10000)
        hm = hit_and_miss_sampling(bin_contents, bin_positions, N)
        inv = inverse_cdf_sampling(cdf_values, bin_positions, N)

        push!(results, (
            N=N,
            accepted_hm=Int(sum(hm)),
            efficiency_hm=sum(hm) / N,
            chi2_hm=sum(hm) > 0 ? chi2(hm, bin_contents) : missing,
            efficiency_inv=sum(inv) / N,
            chi2_inv=chi2(inv, bin_contents)
        ))
    end

    results
end

# ╔═╡ a86ea674-31a0-4285-9d33-84ffbdedeabd
md"""
# Exersice 3: Simulation of $J/\psi\rightarrow\mu^{+}\mu^{-}$ decay and reconstruction of muons momenta
"""

# ╔═╡ 2e8ccf97-d9f8-4683-8ad6-c9e2cdbbf80c
# Function to compute 4-momentum vector with angles, momentum and mass
function four_momentum(m, p, cos_theta, phi)
    theta = acos(cos_theta)
    
    px = p * sin(theta) * cos(phi)
    py = p * sin(theta) * sin(phi)
    pz = p * cos(theta)
    E = sqrt(c_1^2*p^2 + c_1^4*m^2)
    
    # Return the 4-momentum vector
    return E, px, py, pz
end


# ╔═╡ a69583de-164d-40c3-9562-134cdd19f6c5
# Function to get  angles based on the momentum components
function angles(px, py, pz)
    # Step 1: Compute the total momentum magnitude p
    p = sqrt(px^2 + py^2 + pz^2)
    
    # Step 2: Compute cos(theta) = pz / p
    cos_theta = pz / p
    
    # Step 3: Compute phi = atan2(py, px) (azimuthal angle in radians)
    phi = atan(py, px)
    
    # Return cos(theta) and phi
    return cos_theta, phi
end


# ╔═╡ 2467d8b6-0619-490f-baa2-da6a0fc8e99e
# Function to calculate the momentum of the particle based on the circular trajectory in magnetic field given by two state vectors
function momentum_from_circle(point1, point2, q, B)
    iszero(norm(B)) && throw(ArgumentError("Magnetic field must be nonzero"))
    iszero(q) && throw(ArgumentError("Charge must be nonzero"))
    # Use a positive interval shorter than half a gyroperiod (minor arc).
    t1, x1, y1, z1, E1, px1, py1, pz1 = point1
    t2, x2, y2, z2, E2, px2, py2, pz2 = point2
	
    r1 = [x1, y1, z1]
    r2 = [x2, y2, z2]
    p1 = [px1, py1, pz1]
    p2 = [px2, py2, pz2]

	# Projection of the momenta on the plane that is perpendicular to the magnetic field
    B_e = B / norm(B)
	p1_par = dot(p1, B_e) * B_e
    p2_par = dot(p2, B_e) * B_e
    p1_perp = p1 - p1_par
    p2_perp = p2 - p2_par

	# Calculation of the distance between points in the plane that is perpendicular to the magnetic field
	d = r2 - r1
	d_perp = d - dot(d, B_e) * B_e

    alpha = atan(norm(cross(p1_perp, p2_perp)), dot(p1_perp, p2_perp))
    0 < alpha < π || throw(ArgumentError("A nondegenerate minor arc is required"))
    R = norm(d_perp) / (2 * sin(alpha/2))
    p_perp = abs(q) * norm(B) * R
    # Optional helix: infer pitch from displacement, rather than true p_parallel.
    p_parallel = abs(q) * norm(B) * dot(d, B_e) / alpha
    p = uconvert(u"GeV/c", sqrt(p_parallel^2 + p_perp^2))

    return R, p
end


# ╔═╡ fff49acf-28ba-4ca4-8f47-e07dd32f446e
# Function to calculate a planar circle radius from positions AND tangent directions (p ⋅ B = 0)
function radius_of_circle(point1, point2)
    t1, x1, y1, z1, E1, px1, py1, pz1 = point1
    t2, x2, y2, z2, E2, px2, py2, pz2 = point2

    d = sqrt((x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2)

    p1 = [px1, py1, pz1]
    p2 = [px2, py2, pz2]

    p1_magnitude = norm(p1)
    p2_magnitude = norm(p2)

    alpha = atan(norm(cross(p1, p2)), dot(p1, p2))
    0 < alpha < π || throw(ArgumentError("A nondegenerate minor arc is required"))
    R = d / (2 * sin(alpha/2))

    return R
end


# ╔═╡ 66832ec3-d47c-4ac6-b5ad-f8625a03d5b5
# Function to compute momentum based on the radius of the circle through two points 
function momentum_from_radius(R, q, B)
	Bx, By, Bz = B
    B = sqrt(Bx^2 + By^2 + Bz^2)

    # Curvature determines the transverse momentum magnitude; total p for a planar track.
    p = uconvert(u"GeV/c", abs(q) * B * R)
	
    return p
end


# ╔═╡ 57ce7bb6-ad24-44e3-8a02-460078a3325e
const m_mu = 0.1057u"GeV/c^2"

# ╔═╡ dc286863-bf42-40e0-974b-e3f229dcf2d5
# Function to compute the momenta of two muons from the J/psi decay
function jpsi_to_mumu(m_jpsi, B=[0.0u"T", 1.0u"T", 0.0u"T"]; isotropic=false)
    E_mu = m_jpsi*c_1^2 / 2  # Energy is half the invariant mass of J/psi
    p_mu = sqrt(E_mu^2 - c_1^4*m_mu^2) / c_1
    cos_theta = isotropic ? rand(Uniform(-1.0, 1.0)) : 0.0 # polar angle relative to B; planar by default
    theta = acos(cos_theta)
    phi = rand(Uniform(-π, π))  # φ is uniformly sampled between -π and π
	
    iszero(norm(B)) && throw(ArgumentError("Magnetic field must be nonzero"))
    b = ustrip.(B / norm(B))
    axis = abs(b[1]) < 0.9 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0]
    e1 = normalize(cross(b, axis))
    e2 = cross(b, e1)
    px, py, pz = p_mu .* (sin(theta)*cos(phi).*e1 + sin(theta)*sin(phi).*e2 + cos_theta.*b)
    
    p1 = [uconvert(u"GeV", E_mu), uconvert(u"GeV/c", px), uconvert(u"GeV/c", py), uconvert(u"GeV/c", pz)]
    p2 = [uconvert(u"GeV", E_mu), uconvert(u"GeV/c", -px), uconvert(u"GeV/c", -py), uconvert(u"GeV/c", -pz)]
    
    charge_muon_1 = rand(Bernoulli(0.5)) == 1 ? 1 : -1 # Randomly assign sign of muon
    charge_muon_2 = -charge_muon_1  

    if charge_muon_1 == -1 # Always return nagatively charged muon first
        return p1, p2  
    else
        return p2, p1
    end
end

# ╔═╡ 3ba42e77-8b8e-49d7-9def-ad35a56bea19
# Function to compute the invariant mass of J/psi from two muon 4-momenta
function jpsi_from_mumu(p1, p2)
	
	E = p1[1] + p2[1]
	px = p1[2] + p2[2]
	py = p1[3] + p2[3]
	pz = p1[4] + p2[4]

	M_mumu = sqrt(E^2 - c_1^2*(px^2 + py^2 + pz^2)) / c_1^2
	
	return M_mumu
end

# ╔═╡ 230f7f9a-d2b8-4e56-ae57-5e1aafa41678
begin
    Nevents = 1000
    tmu0, xmu0, ymu0, zmu0 =
        0.0u"ns", 0.0u"m", 0.0u"m", 0.0u"m"
    tmumax, dtmu = 1.0u"ns", 0.01u"ns"

    E_exp = [0.0u"V/m", 0.0u"V/m", 0.0u"V/m"]
    B_exp = [0.0u"T", 1.0u"T", 0.0u"T"]
    par_minus = [-e, m_mu, E_exp, B_exp, true]
    par_plus  = [ e, m_mu, E_exp, B_exp, true]

    σ_position = 0.1u"mm"

    function measured_point(r)
        s = copy(r)
        for j in 2:4
            s[j] += σ_position * randn()
        end
        return s
    end

    M_mumu = sample_values(cdf_values, bin_positions, Nevents) .*
             (1.0u"GeV/c^2" / 1000)

    M_mumu_sim = []
    pmu_minus = []
    pmu_plus = []
    pmu_minus_sim = []
    pmu_plus_sim = []

    for M in M_mumu
        pminus, pplus = jpsi_to_mumu(M, B_exp)

        rminus = [tmu0, xmu0, ymu0, zmu0, pminus...]
        rplus  = [tmu0, xmu0, ymu0, zmu0, pplus...]

        track_minus = runge_kutta_4(eom, rminus, par_minus, tmumax, dtmu)
        track_plus  = runge_kutta_4(eom, rplus, par_plus, tmumax, dtmu)

        _, pminus_reco = momentum_from_circle(
            measured_point(first(track_minus)),
            measured_point(last(track_minus)), -e, B_exp
        )
        _, pplus_reco = momentum_from_circle(
            measured_point(first(track_plus)),
            measured_point(last(track_plus)), e, B_exp
        )

        cos_minus, phi_minus = angles(pminus[2], pminus[3], pminus[4])
        cos_plus, phi_plus = angles(pplus[2], pplus[3], pplus[4])

        pminus_sim = four_momentum(m_mu, pminus_reco, cos_minus, phi_minus)
        pplus_sim  = four_momentum(m_mu, pplus_reco, cos_plus, phi_plus)

        push!(pmu_minus, pminus)
        push!(pmu_plus, pplus)
        push!(pmu_minus_sim, pminus_sim)
        push!(pmu_plus_sim, pplus_sim)
        push!(M_mumu_sim, jpsi_from_mumu(pminus_sim, pplus_sim))
    end

    (
        reconstructed_masses = length(M_mumu_sim),
        reconstructed_muons = length(pmu_minus_sim) + length(pmu_plus_sim)
    )
end

# ╔═╡ 0c7c6cb6-a366-4abc-aa2d-07b8a67a4a92
let
    magnitude(p) = sqrt(p[2]^2 + p[3]^2 + p[4]^2)

    errors = Float64[]
    for i in eachindex(pmu_minus)
        for (initial, reconstructed) in (
            (pmu_minus[i], pmu_minus_sim[i]),
            (pmu_plus[i], pmu_plus_sim[i])
        )
            p0 = magnitude(initial)
            p1 = magnitude(reconstructed)
            push!(errors, ustrip(abs(p1 - p0) / p0))
        end
    end

    error_plot = histogram(errors;
        bins=20,
        xlabel="Relative momentum error |Δp|/p",
        ylabel="Count",
        title="Muon momentum reconstruction error",
        label=false
    )

    masses = [ustrip(u"GeV/c^2", M) for M in M_mumu_sim]
    mass_plot = histogram(masses;
        bins=2.945:0.02:3.265,
        xlabel="Reconstructed mass (GeV/c²)",
        ylabel="Count",
        title="Reconstructed J/ψ mass distribution",
        label=false
    )

    plot(error_plot, mass_plot; layout=(2, 1), size=(850, 750))
end

# ╔═╡ 86c49b4c-0dd3-48ad-a7c4-1a8b2d8e654b
let
    masses = Float64.(bin_positions)
    counts = Float64.(bin_contents)
    offset = masses .- jpsi_peak_width.peak_bin_MeV_c2

    sidebands = (abs.(offset) .>= 50) .& (abs.(offset) .<= 100)
    design = hcat(ones(length(masses)), offset)
    coefficients = design[sidebands, :] \ counts[sidebands]
    signal = counts .- design * coefficients
    half_height = maximum(signal[abs.(offset) .<= 30]) / 2

    near_peak = abs.(offset) .<= 50
    left = jpsi_peak_width.left_half_max_MeV_c2
    right = jpsi_peak_width.right_half_max_MeV_c2
    width = round(jpsi_peak_width.fwhm_MeV_c2; digits=2)

    fig = Plots.plot(
        masses[near_peak], signal[near_peak];
        marker=:circle,
        xlabel="Dimuon mass (MeV/c²)",
        ylabel="Counts per 5 MeV/c² bin",
        title="Observed J/ψ peak",
        label="Background-subtracted counts",
        legend=:outertopright,
        size=(1050, 550)
    )

    Plots.hline!(fig, [half_height]; linestyle=:dash, label="Half maximum")
    Plots.vline!(fig, [left, right]; linestyle=:dot, label="FWHM = $width MeV/c²")

    fig
end

# ╔═╡ 1ddf11eb-fc3e-4977-89aa-e8381e8ff03b
jpsi_peak_width.statistical_uncertainty_MeV_c2

# ╔═╡ 8d7576bd-6473-453e-9159-f045eb2d175d
chi2_calibration = let
    counts = Float64.(bin_contents)
    positive_counts = counts[counts .> 0]
    probabilities = positive_counts ./ sum(positive_counts)

    # Observed results from Table 2.
    # For hit-and-miss, use the number accepted.
    cases = [
        (method = "Hit-and-miss", proposals = 10, retained = 2,
         observed = 56.8513),
        (method = "Inverse CDF", proposals = 10, retained = 10,
         observed = 71.0366),
        (method = "Hit-and-miss", proposals = 1000, retained = 312,
         observed = 74.5037)
    ]

    rng = Random.MersenneTwister(108)
    trials = 20_000

    map(cases) do case
        expected = case.retained .* probabilities
        model = Distributions.Multinomial(case.retained, probabilities)

        simulated = [
            sum((rand(rng, model) .- expected).^2 ./ expected)
            for _ in 1:trials
        ]

        # Compare at the precision reported in Table 2.
        at_least_observed = count(
            value -> round(value; digits=4) >= case.observed,
            simulated
        )
        p_value = (at_least_observed + 1) / (trials + 1)

        (
            method = case.method,
            proposals = case.proposals,
            retained = case.retained,
            observed_chi2 = case.observed,
            simulated_95pct_range = (
                Statistics.quantile(simulated, 0.025),
                Statistics.quantile(simulated, 0.975)
            ),
            monte_carlo_p = p_value
        )
    end
end

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[compat]
Distributions = "0.25.112"
Plots = "1.40.8"
PlutoUI = "0.7.59"
Unitful = "1.21.0"
julia = "1.10"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.13.4"
manifest_format = "2.1"
project_hash = "1f9d4fc420ada5b7ea473d7cf5453de91a448ef9"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "6c3913f4e9bdf6ba3c08041a446fb1332716cbc2"
registries = "General"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.0"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "7063ad1083578215c7c4bf410368150abe8d5524"
registries = "General"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.45"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
registries = "General"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.BitFlags]]
git-tree-sha1 = "bbe1079eecf9c9fbb52765193ad2bae27ae09bc8"
registries = "General"
uuid = "d1d4a3ce-64b1-5f1a-9ba4-7e7e69966f35"
version = "0.1.10"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
registries = "General"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "1fa950ebc3e37eccd51c6a8fe1f92f7d86263522"
registries = "General"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.7+0"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
registries = "General"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
registries = "General"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
registries = "General"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
registries = "General"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
registries = "General"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.CommonSolve]]
git-tree-sha1 = "cf963add2340ad9960e5eb22844e61ad8f931fe1"
registries = "General"
uuid = "38540f10-b2f7-11e9-35d8-d573e4eb0ff2"
version = "0.2.13"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.5.5+2"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
registries = "General"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ConcurrentUtilities]]
deps = ["Serialization", "Sockets"]
git-tree-sha1 = "3c9be947934c38475bafe822c6d61aaed17f0738"
registries = "General"
uuid = "f0e56b4a-5159-44fe-b623-3e5288b988bb"
version = "2.6.0"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
registries = "General"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

    [deps.ConstructionBase.weakdeps]
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
registries = "General"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
registries = "General"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "b0bc6d2cad1fed8b7fd59a1551a991cb3d2809e6"
registries = "General"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.6"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Dbus_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "473e9afc9cf30814eb67ffa5f2db7df82c3ad9fd"
registries = "General"
uuid = "ee1fde0b-3d02-5ea6-8484-8dfef6360eab"
version = "1.16.2+0"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
registries = "General"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "Roots", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "d2facc77c08c1c2bfb1a77c148edd05b3db5410b"
registries = "General"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.130"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
registries = "General"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EpollShim_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a4be429317c42cfae6a7fc03c31bad1970c310d"
registries = "General"
uuid = "2702e6a9-849d-5ed8-8c21-79e8b8f9ee43"
version = "0.0.20230411+1"

[[deps.ExceptionUnwrapping]]
deps = ["Test"]
git-tree-sha1 = "d36f682e590a83d63d1c7dbd287573764682d12a"
registries = "General"
uuid = "460bff9d-24e4-43bc-9d9f-a8973cb893f4"
version = "0.1.11"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e6c4a6407a949e79a9d3f249bf49e6987c80e01f"
registries = "General"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.8.2+0"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "95ecf07c2eea562b5adbd0696af6db62c0f52560"
registries = "General"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.5"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libva_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "7a58e45171b63ed4782f2d36fdee8713a469e6e0"
registries = "General"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "8.1.2+0"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "5bad39456d9f0166184fce2248783dd9862645c1"
registries = "General"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.17.0"

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

    [deps.FillArrays.weakdeps]
    PDMats = "90014a1f-27ba-587c-ab20-58faa44d9150"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
registries = "General"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "f85dac9a96a01087df6e3a749840015a0ca3817d"
registries = "General"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.17.1+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
registries = "General"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "70329abc09b886fd2c5d94ad2d9527639c421e3e"
registries = "General"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.14.3+1"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
registries = "General"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll", "libdecor_jll", "xkbcommon_jll"]
git-tree-sha1 = "9e0fb9e54594c47f278d75063980e43066e26e20"
registries = "General"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.4.1+1"

[[deps.GR]]
deps = ["Artifacts", "Base64", "DelimitedFiles", "Downloads", "GR_jll", "HTTP", "JSON", "Libdl", "LinearAlgebra", "Preferences", "Printf", "Qt6Wayland_jll", "Random", "Serialization", "Sockets", "TOML", "Tar", "Test", "p7zip_jll"]
git-tree-sha1 = "f954322d5de03ec630d177cda203dcd92b6be399"
registries = "General"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.73.26"

    [deps.GR.extensions]
    IJuliaExt = "IJulia"

    [deps.GR.weakdeps]
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"

[[deps.GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "FreeType2_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Qt6Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "6fada551286ab6ea4ca1628cb2de9f166a2ec966"
registries = "General"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.73.26+0"

[[deps.Gamma]]
git-tree-sha1 = "86f86b6168a016ed88e4ae4e64577b98c3b59e8e"
registries = "General"
uuid = "a0844989-3bd2-4988-8bea-c9407ab0941b"
version = "1.1.0"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
registries = "General"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Zlib_jll"]
git-tree-sha1 = "38044a04637976140074d0b0621c1edf0eb531fd"
registries = "General"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "9.55.1+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "090526e65de8f69648ac156daae153de8b56df62"
registries = "General"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.88.3+0"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "69ffb934a5c5b7e086a0b4fee3427db2556fba6e"
registries = "General"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.16+0"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
registries = "General"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HTTP]]
deps = ["Base64", "CodecZlib", "ConcurrentUtilities", "Dates", "ExceptionUnwrapping", "Logging", "LoggingExtras", "MbedTLS", "NetworkOptions", "OpenSSL", "PrecompileTools", "Random", "SimpleBufferStream", "Sockets", "URIs", "UUIDs"]
git-tree-sha1 = "51059d23c8bb67911a2e6fd5130229113735fc7e"
registries = "General"
uuid = "cd3eb016-35fb-5094-929b-558a96fad6f3"
version = "1.11.0"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "f923f9a774fcf3f5cb761bfa43aeadd689714813"
registries = "General"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "8.5.1+0"

[[deps.HypergeometricFunctions]]
deps = ["Gamma", "LinearAlgebra"]
git-tree-sha1 = "31bb6c92405c084617facc1d7ed9eb6c402d061e"
registries = "General"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.30"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
registries = "General"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
registries = "General"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
registries = "General"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
registries = "General"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
registries = "General"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.JLFzf]]
deps = ["REPL", "Random", "fzf_jll"]
git-tree-sha1 = "82f7acdc599b65e0f8ccd270ffa1467c21cb647b"
registries = "General"
uuid = "1019f520-868f-41f5-a6de-eb00f4b6a39c"
version = "0.1.11"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
registries = "General"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "65979512c25a0727f050e6e4be40f0fd9ec893f7"
registries = "General"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.7.0"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1dae3057da6f2b9c857afef03177bbdc7c4afe92"
registries = "General"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.2.0+0"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
registries = "General"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "17b94ecafcfa45e8360a4fc9ca6b583b049e4e37"
registries = "General"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.1.0+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b7970cef8ae1c990ba0c09cd8bdc1145e006632f"
registries = "General"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "22.1.7+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
registries = "General"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.Latexify]]
deps = ["Format", "Ghostscript_jll", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "24390f715ff0795a1c4b912d788f18c52c6abd19"
registries = "General"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.11"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "1.0.0"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "Zstd_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.22.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "PCRE2_jll", "Zlib_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.7+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "OpenSSL_jll", "Zlib_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.104+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
registries = "General"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
registries = "General"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
registries = "General"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "cc3ad4faf30015a3e8094c9b5b7f19e85bdf2386"
registries = "General"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.42.0+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "aebd334d06cee9f24cea70bd19a39749daf73881"
registries = "General"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.3+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d620582b1f0cbe2c72dd1d5bd195a9ce73370ab1"
registries = "General"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.42.0+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.13.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "bba2d9aa057d8f126415de240573e86a8f39d2a1"
registries = "General"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "1.0.1"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.LoggingExtras]]
deps = ["Dates", "Logging"]
git-tree-sha1 = "f00544d95982ea270145636c181ceda21c4e2575"
registries = "General"
uuid = "e6f89c97-d47a-5376-807f-9c37f3926c36"
version = "1.2.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
registries = "General"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
registries = "General"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MbedTLS]]
deps = ["Dates", "MbedTLS_jll", "MozillaCACerts_jll", "NetworkOptions", "Random", "Sockets"]
git-tree-sha1 = "8785729fa736197687541f7053f6d8ab7fc44f92"
registries = "General"
uuid = "739be429-bea8-5141-9913-cc70e7f3736d"
version = "1.1.10"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "926c6af3a037c68d02596a44c22ec3595f5f760b"
registries = "General"
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.6+0"

[[deps.Measures]]
git-tree-sha1 = "b513cedd20d9c914783d8ad83d08120702bf2c77"
registries = "General"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.3"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
registries = "General"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2026.11.5"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "dbd2e8cd2c1c27f0b584f6661b4309609c5a685e"
registries = "General"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.4"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
registries = "General"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.30+1"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL]]
deps = ["BitFlags", "Dates", "MozillaCACerts_jll", "NetworkOptions", "OpenSSL_jll", "Sockets"]
git-tree-sha1 = "1d1aaa7d449b58415f97d2839c318b70ffb525a0"
registries = "General"
uuid = "4d8831e6-92b7-49fb-bdf8-b643e874388c"
version = "1.6.1"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.8+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
registries = "General"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
registries = "General"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "94ba93778373a53bfd5a0caaf7d809c445292ff4"
registries = "General"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.2"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.47.0+0"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "123266c25174ef6c8d4718920abc206452cf8de6"
registries = "General"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.41"
weakdeps = ["StatsBase"]

    [deps.PDMats.extensions]
    StatsBaseExt = "StatsBase"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7126b66b721a605a2fec966a2874c5ed53258eb3"
registries = "General"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.58.0+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "3de8f5e6e90ebfa8d6d1f86997d6cdcd6a912ff3"
registries = "General"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.7"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "e4a6721aa89e62e5d4217c0b21bd714263779dda"
registries = "General"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.46.4+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "Zstd_jll", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.13.0"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PlotThemes]]
deps = ["PlotUtils", "Statistics"]
git-tree-sha1 = "41031ef3a1be6f5bbbf3e8073f210556daeae5ca"
registries = "General"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "3.3.0"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "26ca162858917496748aad52bb5d3be4d26a228a"
registries = "General"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.4"

[[deps.Plots]]
deps = ["Base64", "Contour", "Dates", "Downloads", "FFMPEG", "FixedPointNumbers", "GR", "JLFzf", "JSON", "LaTeXStrings", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "Pkg", "PlotThemes", "PlotUtils", "PrecompileTools", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "RelocatableFolders", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "TOML", "UUIDs", "UnicodeFun", "Unzip"]
git-tree-sha1 = "cb20a4eacda080e517e4deb9cfb6c7c518131265"
registries = "General"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.41.6"

    [deps.Plots.extensions]
    FileIOExt = "FileIO"
    GeometryBasicsExt = "GeometryBasics"
    IJuliaExt = "IJulia"
    ImageInTerminalExt = "ImageInTerminal"
    UnitfulExt = "Unitful"

    [deps.Plots.weakdeps]
    FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
    GeometryBasics = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"
    ImageInTerminal = "d8c32880-2388-543b-8c61-d9f865259254"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
registries = "General"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
registries = "General"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "8b770b60760d4451834fe79dd483e318eee709c4"
registries = "General"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.2"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
registries = "General"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.Qt6Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Vulkan_Loader_jll", "Xorg_libSM_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_cursor_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "libinput_jll", "xkbcommon_jll"]
git-tree-sha1 = "144895f6166994730ee7ff8113b981fc360638f1"
registries = "General"
uuid = "c0090381-4147-56d7-9ebc-da0b1113ec56"
version = "6.10.2+2"

[[deps.Qt6Declarative_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6ShaderTools_jll", "Qt6Svg_jll"]
git-tree-sha1 = "159d253ab126d5b29230cf53521899bea4ef4648"
registries = "General"
uuid = "629bc702-f1f5-5709-abd5-49b8460ea067"
version = "6.10.2+2"

[[deps.Qt6ShaderTools_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "4d85eedf69d875982c46643f6b4f66919d7e157b"
registries = "General"
uuid = "ce943373-25bb-56aa-8eca-768745ed7b5a"
version = "6.10.2+1"

[[deps.Qt6Svg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "81587ff5ff25a4e1115ce191e36285ede0334c9d"
registries = "General"
uuid = "6de9746b-f93d-5813-b365-ba18ad4a9cf3"
version = "6.10.2+0"

[[deps.Qt6Wayland_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6Declarative_jll"]
git-tree-sha1 = "672c938b4b4e3e0169a07a5f227029d4905456f2"
registries = "General"
uuid = "e99dba38-086e-5de3-a5b1-6e4c66e897c3"
version = "6.10.2+1"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "5e8e8b0ab68215d7a2b14b9921a946fee794749e"
registries = "General"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.3"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["Base64", "Dates", "FileWatching", "InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "5c3d09cc4f31f5fc6af001c250bf1278733100ff"
registries = "General"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.3.4"

[[deps.RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "PrecompileTools", "RecipesBase"]
git-tree-sha1 = "45cf9fd0ca5839d06ef333c8201714e888486342"
registries = "General"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.6.12"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
registries = "General"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
registries = "General"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
registries = "General"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "5b3d50eb374cea306873b371d3f8d3915a018f0b"
registries = "General"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.9.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d40b2fe70437b01397d2a4d5b020008da4e7019"
registries = "General"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.2+0"

[[deps.Roots]]
deps = ["Accessors", "CommonSolve", "Printf"]
git-tree-sha1 = "7fb25a964849d90a0446366cdefca822e0e84900"
registries = "General"
uuid = "f2b01f46-fcfa-551c-844a-d8ac1e96c665"
version = "3.0.6"

    [deps.Roots.extensions]
    RootsChainRulesCoreExt = "ChainRulesCore"
    RootsForwardDiffExt = "ForwardDiff"
    RootsIntervalRootFindingExt = "IntervalRootFinding"
    RootsSymPyExt = "SymPy"
    RootsSymPyPythonCallExt = "SymPyPythonCall"
    RootsUnitfulExt = "Unitful"

    [deps.Roots.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalRootFinding = "d2bf35a9-74e0-55ec-b149-d360ff49b807"
    SymPy = "24249f21-da20-56a4-8eb1-6a02cf4ae2e6"
    SymPyPythonCall = "bc8888f7-b21e-4b7c-a06a-5d9c9496438c"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "1.0.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
registries = "General"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
registries = "General"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SimpleBufferStream]]
git-tree-sha1 = "f305871d2f381d21527c770d4788c06c097c9bc1"
registries = "General"
uuid = "777ac1f9-54b0-4bf8-805c-2214025038e7"
version = "1.2.0"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "13cd91cc9be159e3f4d95b857fa2aa383b53772a"
registries = "General"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.3"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.13.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "c3ac026e735264e9bdc6a9bcbd1b1e781b36e3bc"
registries = "General"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.8.3"

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

    [deps.SpecialFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "4f96c596b8c8258cc7d3b19797854d368f243ddc"
registries = "General"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
registries = "General"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
registries = "General"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "e4d7a1a0edc20af42689ea6f4f3587a2175d50ee"
registries = "General"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.12"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "91a5737baed20ee31f3faea0e51f57461f6a689e"
registries = "General"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "2.2.1"

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

    [deps.StatsFuns.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "a99e557661bfcee04af1ba688ab6c211b25327f9"
registries = "General"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.8.3"

    [deps.StructUtils.extensions]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsStaticArraysCoreExt = ["StaticArraysCore"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.10.1+0"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
registries = "General"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
registries = "General"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
registries = "General"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.URIs]]
git-tree-sha1 = "3b0738bd7c5645641845da25cbd99800b8718689"
registries = "General"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.6.2"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
registries = "General"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "57e1b2c9de4bd6f40ecb9de4ac1797b81970d008"
registries = "General"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.28.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    LatexifyExt = ["Latexify", "LaTeXStrings"]
    NaNMathExt = "NaNMath"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
    Latexify = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
    NaNMath = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.Unzip]]
git-tree-sha1 = "ca0969166a028236229f63514992fc073799bb78"
registries = "General"
uuid = "41fe7b60-77ed-43a1-b4f0-825fd5a5650d"
version = "0.2.0"

[[deps.Vulkan_Loader_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Xorg_libX11_jll", "Xorg_libXrandr_jll", "xkbcommon_jll"]
git-tree-sha1 = "2f0486047a07670caad3a81a075d2e518acc5c59"
registries = "General"
uuid = "a44049a8-05dd-5a78-86c9-5fde0876e88c"
version = "1.3.243+0"

[[deps.Wayland_jll]]
deps = ["Artifacts", "EpollShim_jll", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "96478df35bbc2f3e1e791bc7a3d0eeee559e60e9"
registries = "General"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.24.0+0"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b29c22e245d092b8b4e8d3c09ad7baa586d9f573"
registries = "General"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.3+0"

[[deps.Xorg_libICE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3ea76ee3f4facd7a64684f9af25310825ee3668"
registries = "General"
uuid = "f67eecfb-183a-506d-b269-f58e52b52d7c"
version = "1.1.2+0"

[[deps.Xorg_libSM_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libICE_jll"]
git-tree-sha1 = "9c7ad99c629a44f81e7799eb05ec2746abb5d588"
registries = "General"
uuid = "c834827a-8449-5923-a945-d239c165b7dd"
version = "1.2.6+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "808090ede1d41644447dd5cbafced4731c56bd2f"
registries = "General"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.13+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
registries = "General"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c74ca84bbabc18c4547014765d194ff0b4dc9da"
registries = "General"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.4+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
registries = "General"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "1a4a26870bf1e5d26cd585e38038d399d7e65706"
registries = "General"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.8+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
registries = "General"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "dcb316b3ce0941f195537dda56bea4517fcd3ff5"
registries = "General"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.8.4+0"

[[deps.Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll"]
git-tree-sha1 = "0ba01bc7396896a4ace8aab67db31403c71628f4"
registries = "General"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.7+0"

[[deps.Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c174ef70c96c76f4c3f4d3cfbe09d018bcd1b53"
registries = "General"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.6+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
registries = "General"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "58972370b81423fc546c56a60ed1a009450177c3"
registries = "General"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.19.0+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
registries = "General"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "ed756a03e95fff88d8f738ebc2849431bdd4fd1a"
registries = "General"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.2.0+0"

[[deps.Xorg_xcb_util_cursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_jll", "Xorg_xcb_util_renderutil_jll"]
git-tree-sha1 = "9750dc53819eba4e9a20be42349a6d3b86c7cdf8"
registries = "General"
uuid = "e920d4aa-a673-5f3a-b3d7-f755a4d47c43"
version = "0.1.6+0"

[[deps.Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f4fc02e384b74418679983a97385644b67e1263b"
registries = "General"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll"]
git-tree-sha1 = "68da27247e7d8d8dafd1fcf0c3654ad6506f5f97"
registries = "General"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "44ec54b0e2acd408b0fb361e1e9244c60c9c3dd4"
registries = "General"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.1+0"

[[deps.Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "5b0263b6d080716a02544c55fdff2c8d7f9a16a0"
registries = "General"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.10+0"

[[deps.Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_jll"]
git-tree-sha1 = "f233c83cad1fa0e70b7771e0e21b061a116f2763"
registries = "General"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.2+0"

[[deps.Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "801a858fc9fb90c11ffddee1801bb06a738bda9b"
registries = "General"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.4.7+0"

[[deps.Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "2e59214e017a55cb87474a00fa76035c82ac0e17"
registries = "General"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.47.0+2"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
registries = "General"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.2+0"

[[deps.Zstd_jll]]
deps = ["CompilerSupportLibraries_jll", "Libdl"]
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.eudev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c3b0e6196d50eab0c5ed34021aaa0bb463489510"
registries = "General"
uuid = "35ca27e7-8b34-5b7f-bca9-bdc33f59eb06"
version = "3.2.14+0"

[[deps.fzf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6a34e0e0960190ac2a4363a1bd003504772d631"
registries = "General"
uuid = "214eeab7-80f7-51ab-84ad-2988db7cef09"
version = "0.61.1+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "850b06095ee71f0135d644ffd8a52850699581ed"
registries = "General"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.13.3+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "125eedcb0a4a0bba65b657251ce1d27c8714e9d6"
registries = "General"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.4+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdecor_jll]]
deps = ["Artifacts", "Dbus_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pango_jll", "Wayland_jll", "xkbcommon_jll"]
git-tree-sha1 = "9bf7903af251d2050b467f76bdbe57ce541f7f4f"
registries = "General"
uuid = "1183f4f0-6f2a-5f1a-908b-139f9cdfea6f"
version = "0.2.2+0"

[[deps.libdrm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "28e57478e8a160d346a19c28b3fffb9273bcc9c2"
registries = "General"
uuid = "8e53e030-5e6c-5a89-a30b-be5b7263a166"
version = "2.4.134+0"

[[deps.libevdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "56d643b57b188d30cccc25e331d416d3d358e557"
registries = "General"
uuid = "2db6ffa8-e38f-5e21-84af-90c45d0032cc"
version = "1.13.4+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
registries = "General"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libinput_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "eudev_jll", "libevdev_jll", "mtdev_jll"]
git-tree-sha1 = "91d05d7f4a9f67205bd6cf395e488009fe85b499"
registries = "General"
uuid = "36db933b-70db-51c0-b978-0f229ee0e533"
version = "1.28.1+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "e51150d5ab85cee6fc36726850f0e627ad2e4aba"
registries = "General"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.58+0"

[[deps.libva_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll", "Xorg_libXfixes_jll", "libdrm_jll"]
git-tree-sha1 = "7dbf96baae3310fe2fa0df0ccbb3c6288d5816c9"
registries = "General"
uuid = "9a156e7d-b971-5f62-b2c9-67348b8fb97c"
version = "2.23.0+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
registries = "General"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.mtdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b4d631fd51f2e9cdd93724ae25b2efc198b059b1"
registries = "General"
uuid = "009596ad-96f7-51b1-9f1b-5ce2d5e8a71e"
version = "1.1.7+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.70.0+0"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.8.5+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
registries = "General"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
registries = "General"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"

[[deps.xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "a1fc6507a40bf504527d0d4067d718f8e179b2b8"
registries = "General"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "1.13.0+0"

[registries.General]
url = "https://github.com/JuliaRegistries/General.git"
uuid = "23338594-aafe-5451-b93e-139f81909106"
"""

# ╔═╡ Cell order:
# ╠═ac552774-8faa-11ef-257f-ad04db824377
# ╠═2c98922d-4d5f-421f-bd6b-58b420e7536b
# ╠═2ebbb9e5-c7ec-41fb-8178-b306f97a1698
# ╟─efdd6d2d-2f5b-49a6-910b-098899bc59e3
# ╟─33699dc6-4d43-480f-905e-2674db611b22
# ╠═cc9d7ea9-91ce-472c-abfe-a67d8d55403e
# ╠═0aee2d4a-42fb-4569-b199-d7535d811baa
# ╠═884fc9f1-139a-49c4-bb0e-735715db0e84
# ╠═f51c7da5-9596-4eeb-bbdd-3bb15396e8be
# ╠═ae80b23a-9c61-453d-a0f9-8e479fdd4168
# ╠═4173869b-55f8-458f-8789-af44d022ebfd
# ╠═34a7d0ef-8b12-4b91-99e9-965201cebf39
# ╠═acf9c865-02a4-488c-b0b2-11c9adbe4f83
# ╠═096a3b73-bdce-4a38-9ce0-bb186601c2e4
# ╠═01ffa2e0-d25d-4694-aed7-537b4535e1ab
# ╠═224af2f9-e334-4289-8890-46393cc193bc
# ╠═96002c68-50b6-409b-ad31-c2a7967414b0
# ╠═5a3cdea5-5140-43cb-a609-ae96161967ce
# ╠═042212eb-684d-446b-9785-3c127ad9f732
# ╠═39481270-26dc-4eb3-9fd1-d83ac1f4bf03
# ╠═ddefd433-a462-4fd9-807f-8e3a45cf07f5
# ╠═01e2eca6-ae5c-4bf1-a22a-cea64b869d9b
# ╠═5d352f88-8d33-4d0d-ad57-9bbb99773831
# ╠═7df5fae0-614e-4c36-a073-680e7aaec332
# ╠═459b7567-d5fc-464d-9561-3c5141469df9
# ╠═3567a205-65fb-4a28-a4f1-4334587e510d
# ╠═1f343f67-f6b5-4111-a2cb-8540d279d02f
# ╠═93a82374-9227-401e-b875-c453e08ddafa
# ╠═d339e66c-6c43-46fd-af99-dc7a8eb6520d
# ╠═f1381b68-e31d-446b-91d2-d7f76d4a24ff
# ╠═b85856c4-b722-4f0c-a3f3-7566938173da
# ╠═1b9921eb-746b-4fdf-b5e2-f83c87c989e5
# ╠═b0b544b1-e26c-49d8-87cf-1002142534c7
# ╠═7c274fb6-ccfe-484e-9c5b-321225186cb6
# ╠═d2c1d638-f2c1-4834-9235-a9d55dbaa866
# ╠═9431493e-8a10-4af6-904b-c1a03625932c
# ╠═33074b6a-c172-4544-a575-0649e7664632
# ╟─a86ea674-31a0-4285-9d33-84ffbdedeabd
# ╠═2e8ccf97-d9f8-4683-8ad6-c9e2cdbbf80c
# ╠═a69583de-164d-40c3-9562-134cdd19f6c5
# ╠═2467d8b6-0619-490f-baa2-da6a0fc8e99e
# ╠═fff49acf-28ba-4ca4-8f47-e07dd32f446e
# ╠═66832ec3-d47c-4ac6-b5ad-f8625a03d5b5
# ╠═57ce7bb6-ad24-44e3-8a02-460078a3325e
# ╠═dc286863-bf42-40e0-974b-e3f229dcf2d5
# ╠═3ba42e77-8b8e-49d7-9def-ad35a56bea19
# ╠═230f7f9a-d2b8-4e56-ae57-5e1aafa41678
# ╠═0c7c6cb6-a366-4abc-aa2d-07b8a67a4a92
# ╠═204b5c14-5ae3-4fba-8546-16184faa6c20
# ╠═86c49b4c-0dd3-48ad-a7c4-1a8b2d8e654b
# ╠═1ddf11eb-fc3e-4977-89aa-e8381e8ff03b
# ╠═8d7576bd-6473-453e-9159-f045eb2d175d
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
