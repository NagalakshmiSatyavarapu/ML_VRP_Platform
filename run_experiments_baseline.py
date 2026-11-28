import csv
import time
import statistics

from utils.cvrplib_parser import parse_cvrplib
from algorithms.baseline_evolutionary import BaselineEvolutionaryCVRP


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

FILE_PATH = "data/A-n32-k5.vrp"

POPULATION_SIZE = 50
GENERATIONS = 100
MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.9

NUMBER_OF_RUNS = 10


# ============================================================
# LOAD CVRPLIB INSTANCE
# ============================================================

data = parse_cvrplib(FILE_PATH)


print("=" * 60)
print("      CONVENTIONAL EA REPEATED EXPERIMENT")
print("=" * 60)

print("Instance:", data["name"])
print("Runs:", NUMBER_OF_RUNS)
print("Population:", POPULATION_SIZE)
print("Generations:", GENERATIONS)

print("=" * 60)


# ============================================================
# STORE RESULTS
# ============================================================

results = []


# ============================================================
# RUN 10 EXPERIMENTS
# ============================================================

for run_number in range(1, NUMBER_OF_RUNS + 1):

    print(
        f"\nRunning experiment "
        f"{run_number}/{NUMBER_OF_RUNS}..."
    )

    start_time = time.perf_counter()

    optimizer = BaselineEvolutionaryCVRP(
        coordinates=data["coordinates"],
        demands=data["demands"],
        capacity=data["capacity"],
        depot=data["depot"],
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        mutation_rate=MUTATION_RATE,
        crossover_rate=CROSSOVER_RATE,
    )

    result = optimizer.run()

    end_time = time.perf_counter()

    runtime = end_time - start_time

    best_distance = result["best_distance"]
    vehicles_used = result["vehicles_used"]
    feasible = result["feasible"]

    results.append(
        {
            "run": run_number,
            "distance": best_distance,
            "vehicles": vehicles_used,
            "feasible": feasible,
            "runtime": runtime,
        }
    )

    print(
        f"Distance: {best_distance} | "
        f"Vehicles: {vehicles_used} | "
        f"Feasible: {feasible} | "
        f"Runtime: {runtime:.4f}s"
    )


# ============================================================
# EXTRACT STATISTICS
# ============================================================

distances = [
    result["distance"]
    for result in results
]

runtimes = [
    result["runtime"]
    for result in results
]

feasible_count = sum(
    1
    for result in results
    if result["feasible"]
)


# ============================================================
# CALCULATE STATISTICS
# ============================================================

best_distance = min(distances)

average_distance = statistics.mean(
    distances
)

worst_distance = max(distances)

if len(distances) > 1:
    std_distance = statistics.stdev(
        distances
    )
else:
    std_distance = 0.0

average_runtime = statistics.mean(
    runtimes
)

feasibility_rate = (
    feasible_count / NUMBER_OF_RUNS
) * 100


# ============================================================
# PRINT SUMMARY
# ============================================================

print("\n")

print("=" * 60)
print("             EXPERIMENT SUMMARY")
print("=" * 60)

print(
    f"Best Distance       : "
    f"{best_distance:.2f}"
)

print(
    f"Average Distance    : "
    f"{average_distance:.2f}"
)

print(
    f"Worst Distance      : "
    f"{worst_distance:.2f}"
)

print(
    f"Std. Deviation      : "
    f"{std_distance:.2f}"
)

print(
    f"Average Runtime     : "
    f"{average_runtime:.4f} seconds"
)

print(
    f"Feasibility Rate    : "
    f"{feasibility_rate:.2f}%"
)

print("=" * 60)


# ============================================================
# SAVE DETAILED RESULTS
# ============================================================

output_file = "experiment_results_baseline.csv"

with open(
    output_file,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "run",
            "distance",
            "vehicles",
            "feasible",
            "runtime",
        ],
    )

    writer.writeheader()

    writer.writerows(results)


print("\nDetailed results saved to:")
print(output_file)

print("\nExperiment completed successfully.")