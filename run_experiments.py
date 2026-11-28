import time
import csv

from utils.cvrplib_parser import parse_cvrplib
from algorithms.evolutionary import EvolutionaryCVRP


FILE_PATH = "data/A-n32-k5.vrp"

NUM_RUNS = 10
POPULATION_SIZE = 50
GENERATIONS = 100
MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.9


data = parse_cvrplib(FILE_PATH)


results = []

print("=" * 60)
print("        ML-VRP REPEATED EXPERIMENT")
print("=" * 60)

print(f"Instance: {data['name']}")
print(f"Runs: {NUM_RUNS}")
print(f"Population: {POPULATION_SIZE}")
print(f"Generations: {GENERATIONS}")

print("=" * 60)


for run in range(1, NUM_RUNS + 1):

    print(f"\nRunning experiment {run}/{NUM_RUNS}...")

    optimizer = EvolutionaryCVRP(
        coordinates=data["coordinates"],
        demands=data["demands"],
        capacity=data["capacity"],
        depot=data["depot"],
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
        mutation_rate=MUTATION_RATE,
        crossover_rate=CROSSOVER_RATE,
    )

    start_time = time.time()

    result = optimizer.run()

    runtime = time.time() - start_time

    distance = result["best_distance"]
    vehicles = result["vehicles_used"]
    feasible = result["feasible"]

    print(
        f"Distance: {distance:.0f} | "
        f"Vehicles: {vehicles} | "
        f"Feasible: {feasible} | "
        f"Runtime: {runtime:.4f}s"
    )

    results.append({
        "run": run,
        "distance": distance,
        "vehicles": vehicles,
        "feasible": feasible,
        "runtime": runtime,
    })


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


best_distance = min(distances)
average_distance = sum(distances) / len(distances)
worst_distance = max(distances)

mean_distance = average_distance

variance = sum(
    (distance - mean_distance) ** 2
    for distance in distances
) / len(distances)

std_deviation = variance ** 0.5

average_runtime = (
    sum(runtimes) / len(runtimes)
)

feasibility_rate = (
    feasible_count / NUM_RUNS
) * 100


print("\n")
print("=" * 60)
print("             EXPERIMENT SUMMARY")
print("=" * 60)

print(f"Best Distance       : {best_distance:.2f}")
print(f"Average Distance    : {average_distance:.2f}")
print(f"Worst Distance      : {worst_distance:.2f}")
print(f"Std. Deviation      : {std_deviation:.2f}")
print(f"Average Runtime     : {average_runtime:.4f} seconds")
print(f"Feasibility Rate    : {feasibility_rate:.2f}%")

print("=" * 60)


with open(
    "experiment_results_ml.csv",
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
print("experiment_results_ml.csv")

print("\nExperiment completed successfully.")