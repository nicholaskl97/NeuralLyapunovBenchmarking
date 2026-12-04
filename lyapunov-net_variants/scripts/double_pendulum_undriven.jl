using NeuralLyapunovBenchmarking, NeuralLyapunov
using NeuralPDE: QuasiRandomTraining
using OptimizationOptimisers: Adam
using StableRNGs: StableRNG
import Random

N_seeds = 10
experiment_name = "lyapunov-net_variants"

for seed in 1:N_seeds
    Random.seed!(seed)
    rng = StableRNG(seed)

    # Define the parameters
    # Assume uniform rods of random mass and length
    m1, m2 = ones(Float32, 2)
    l1, l2 = ones(Float32, 2)
    lc1, lc2 = l1 / 2, l2 / 2
    I1 = m1 * l1^2 / 3
    I2 = m2 * l2^2 / 3
    g = 1.0f0
    b1, b2 = 10.0f0, 10.0f0
    p = Float32[I1, I2, l1, l2, lc1, lc2, m1, m2, g, b1, b2]

    # Get double-pendulum-specific variables
    dynamics, p, bounds, fixed_point, fixed_point_embedded, periodic_embedding,
        periodic_embedding_layer, periodic_pos_def, endpoint_check = double_pendulum_setup(; p, driven = false);

    # Set up neural network
    dim_hidden = 1028
    hidden_layers = 10
    dim_out = 16
    control_dim = 0
    Ns = 6:15
    variants = mapreduce(vcat, Ns) do N
        strategy = QuasiRandomTraining(2^N)
        return [
            ("AdditiveLyapunovNet - $N - $seed", additive_lyapunov_net_setup, strategy),
            ("MultiplicativeLyapunovNet - $N - $seed", multiplicative_lyapunov_net_setup, strategy),
        ]
    end

    # Define optimization parameters
    opt = [Adam(0.1f0), Adam(0.01f0), Adam(0.001f0)]
    optimization_args = [:maxiters => 2000]

    # Define evaluation parameters
    n = 1000
    simulation_time = 3.0f3
    log_frequency = 1

    # Define decrease condition
    decrease_condition = StabilityISL()

    #################################### Run the benchmarks ####################################
    for (trial_name, setup, strategy) in variants
        # Check if results already exist
        results_zip = joinpath(
            get(ENV, "PROJDIR", "."),
            experiment_name,
            "results",
            string(getname(dynamics)),
            "$trial_name.zip"
        )
        if isfile(results_zip)
            @info "Results from this trial already exist; skipping." trial_name
            continue
        else
            @info "Beginning trial $trial_name"
        end

        # Set up the trial
        chain, ps, st, structure, minimization_condition = setup(
            dim_hidden,
            hidden_layers,
            dim_out,
            fixed_point_embedded,
            control_dim;
            embedding = periodic_embedding_layer,
            rng
        );

        # Run the benchmark and save results
        run_benchmark(
            dynamics,
            bounds,
            p,
            structure,
            minimization_condition,
            decrease_condition,
            chain,
            strategy,
            opt,
            n,
            fixed_point,
            optimization_args,
            simulation_time,
            endpoint_check,
            ps,
            st,
            log_frequency,
            experiment_name,
            trial_name;
            random_seed = seed
        )
    end
end

dynamics_name = first(splitext(basename(@__FILE__)))
write_summary(dynamics_name, experiment_name, "Architecture - N - Seed")
