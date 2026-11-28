
import time
import statistics

from algorithms.evolutionary import EvolutionaryCVRP
from algorithms.baseline_evolutionary import BaselineEvolutionaryCVRP
from utils.cvrplib_parser import parse_cvrplib


INSTANCE_PATH = "data/A-n32-k5.vrp"
POPULATION_SIZE = 50
GENERATIONS = 100
REPEATS = 5


def load_instance(path):
    data = parse_cvrplib(path)

    # Check that the parser returns the expected fields.
    required = ("coordinates", "demands", "capacity")
    missing = [key for key in required if key not in data]

    if missing:
        raise KeyError(
            f"Parser result is missing {missing}. "
            f"Available keys: {list(data.keys())}"
        )

    return data


def run_algorithm(algorithm_class, data):
    algorithm = algorithm_class(
        coordinates=data["coordinates"],
        demands=data["demands"],
        capacity=data["capacity"],
        depot=data.get("depot", 1),
        population_size=POPULATION_SIZE,
        generations=GENERATIONS,
    )

    start = time.perf_counter()
    result = algorithm.run()
    elapsed = time.perf_counter() - start

    distance = result.get("best_distance")
    feasible = bool(result.get("feasible", False))

    if distance is None or not feasible:
        distance = None

    return {
        "distance": distance,
        "runtime": elapsed,
        "feasible": feasible,
    }


def summarize(name, results):
    valid_distances = [
        row["distance"]
        for row in results
        if row["distance"] is not None
    ]

    runtimes = [row["runtime"] for row in results]
    feasible_count = sum(row["feasible"] for row in results)

    print(f"\n{name}")
    print("-" * len(name))
    print(f"Feasible runs: {feasible_count}/{len(results)}")
    print(f"Feasibility rate: {100 * feasible_count / len(results):.1f}%")

    if valid_distances:
        print(f"Best distance: {min(valid_distances):.2f}")
        print(f"Average distance: {statistics.mean(valid_distances):.2f}")
        print(f"Worst distance: {max(valid_distances):.2f}")
    else:
        print("No feasible distances were returned.")

    print(f"Average runtime: {statistics.mean(runtimes):.4f} seconds")


def main():
    print("=" * 54)
    print("       REPEATED ML-VRP EXPERIMENT")
    print("=" * 54)
    print(f"Instance: {INSTANCE_PATH}")
    print(f"Population: {POPULATION_SIZE}")
    print(f"Generations: {GENERATIONS}")
    print(f"Repeats: {REPEATS}")

    data = load_instance(INSTANCE_PATH)

    conventional_results = []
    ml_results = []

    for run_number in range(1, REPEATS + 1):
        print(f"\nRun {run_number}/{REPEATS}")

        # Alternate execution order to reduce simple order-related bias.
        algorithms = [
            ("Conventional EA", BaselineEvolutionaryCVRP, conventional_results),
            ("ML-assisted EA", EvolutionaryCVRP, ml_results),
        ]

        if run_number % 2 == 0:
            algorithms.reverse()

        for name, algorithm_class, results in algorithms:
            try:
                result = run_algorithm(algorithm_class, data)
                results.append(result)

                print(
                    f"{name}: "
                    f"distance={result['distance']}, "
                    f"feasible={result['feasible']}, "
                    f"runtime={result['runtime']:.4f}s"
                )
            except Exception as error:
                print(f"{name} FAILED: {type(error).__name__}: {error}")
                raise

    print("\n" + "=" * 54)
    print("                FINAL SUMMARY")
    print("=" * 54)

    summarize("Conventional EA", conventional_results)
    summarize("ML-assisted EA", ml_results)

    conventional_distances = [
        r["distance"] for r in conventional_results
        if r["distance"] is not None
    ]
    ml_distances = [
        r["distance"] for r in ml_results
        if r["distance"] is not None
    ]

    if conventional_distances and ml_distances:
        conventional_average = statistics.mean(conventional_distances)
        ml_average = statistics.mean(ml_distances)

        difference = ml_average - conventional_average
        percentage = difference / conventional_average * 100

        print("\nAverage-distance comparison")
        print(f"ML minus conventional: {difference:+.2f}")
        print(f"Relative difference: {percentage:+.2f}%")
        print("(Negative means the ML-assisted average is shorter.)")

    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
