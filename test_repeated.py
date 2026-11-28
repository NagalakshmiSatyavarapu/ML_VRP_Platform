import time
import statistics

from utils.cvrplib_parser import parse_cvrplib

from algorithms.evolutionary import EvolutionaryCVRP
from algorithms.baseline_evolutionary import (
    BaselineEvolutionaryCVRP
)


# ==========================================
# SETTINGS
# ==========================================

file_path = "data/A-n32-k5.vrp"

population_size = 50
generations = 100

mutation_rate = 0.2
crossover_rate = 0.9

number_of_runs = 10


# ==========================================
# LOAD DATASET
# ==========================================

data = parse_cvrplib(file_path)


print("\n========================================")
print("       REPEATED ML-VRP EXPERIMENT")
print("========================================")

print("Instance:", data["name"])
print("Runs:", number_of_runs)
print("Population Size:", population_size)
print("Generations:", generations)


# ==========================================
# STORAGE
# ==========================================

baseline_distances = []
baseline_times = []
baseline_feasibility = []

ml_distances = []
ml_times = []
ml_feasibility = []


# ==========================================
# RUN EXPERIMENTS
# ==========================================

for run in range(1, number_of_runs + 1):

    print(
        f"\n========== RUN {run}/{number_of_runs} =========="
    )


    # --------------------------------------
    # Conventional EA
    # --------------------------------------

    baseline = BaselineEvolutionaryCVRP(
        coordinates=data["coordinates"],
        demands=data["demands"],
        capacity=data["capacity"],
        depot=data["depot"],
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
    )

    start_time = time.perf_counter()

    baseline_result = baseline.run()

    baseline_time = (
        time.perf_counter() - start_time
    )

    baseline_distances.append(
        baseline_result["best_distance"]
    )

    baseline_times.append(
        baseline_time
    )

    baseline_feasibility.append(
        baseline_result["feasible"]
    )


    # --------------------------------------
    # ML-Assisted EA
    # --------------------------------------

    ml_optimizer = EvolutionaryCVRP(
        coordinates=data["coordinates"],
        demands=data["demands"],
        capacity=data["capacity"],
        depot=data["depot"],
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
    )

    start_time = time.perf_counter()

    ml_result = ml_optimizer.run()

    ml_time = (
        time.perf_counter() - start_time
    )

    ml_distances.append(
        ml_result["best_distance"]
    )

    ml_times.append(
        ml_time
    )

    ml_feasibility.append(
        ml_result["feasible"]
    )


    # --------------------------------------
    # Print run result
    # --------------------------------------

    print(
        "Conventional:",
        round(
            baseline_result["best_distance"],
            2
        ),
        "| Time:",
        round(baseline_time, 4)
    )

    print(
        "ML-Assisted:",
        round(
            ml_result["best_distance"],
            2
        ),
        "| Time:",
        round(ml_time, 4)
    )


# ==========================================
# STATISTICS
# ==========================================

baseline_average = statistics.mean(
    baseline_distances
)

baseline_best = min(
    baseline_distances
)

baseline_worst = max(
    baseline_distances
)

baseline_average_time = statistics.mean(
    baseline_times
)


ml_average = statistics.mean(
    ml_distances
)

ml_best = min(
    ml_distances
)

ml_worst = max(
    ml_distances
)

ml_average_time = statistics.mean(
    ml_times
)


# ==========================================
# FEASIBILITY RATE
# ==========================================

baseline_feasible_rate = (
    sum(baseline_feasibility)
    / number_of_runs
) * 100


ml_feasible_rate = (
    sum(ml_feasibility)
    / number_of_runs
) * 100


# ==========================================
# AVERAGE DISTANCE IMPROVEMENT
# ==========================================

distance_improvement = (
    (
        baseline_average
        - ml_average
    )
    / baseline_average
) * 100


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n")
print("========================================")
print("          FINAL EXPERIMENT RESULTS")
print("========================================")


print("\nCONVENTIONAL EVOLUTIONARY ALGORITHM")
print("----------------------------------------")

print(
    "Best Distance:",
    round(baseline_best, 4)
)

print(
    "Average Distance:",
    round(baseline_average, 4)
)

print(
    "Worst Distance:",
    round(baseline_worst, 4)
)

print(
    "Average Runtime:",
    round(baseline_average_time, 4),
    "seconds"
)

print(
    "Feasibility Rate:",
    round(baseline_feasible_rate, 2),
    "%"
)


print("\nML-ASSISTED EVOLUTIONARY ALGORITHM")
print("----------------------------------------")

print(
    "Best Distance:",
    round(ml_best, 4)
)

print(
    "Average Distance:",
    round(ml_average, 4)
)

print(
    "Worst Distance:",
    round(ml_worst, 4)
)

print(
    "Average Runtime:",
    round(ml_average_time, 4),
    "seconds"
)

print(
    "Feasibility Rate:",
    round(ml_feasible_rate, 2),
    "%"
)


# ==========================================
# COMPARISON
# ==========================================

print("\n")
print("========================================")
print("             COMPARISON")
print("========================================")

print(
    "\nAverage Distance Difference:",
    round(
        baseline_average - ml_average,
        4
    )
)

print(
    "Average Distance Improvement:",
    round(
        distance_improvement,
        2
    ),
    "%"
)

print(
    "\nRuntime Difference:",
    round(
        ml_average_time
        - baseline_average_time,
        4
    ),
    "seconds"
)


print("\nExperiment completed successfully.")