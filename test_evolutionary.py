from utils.cvrplib_parser import parse_cvrplib
from algorithms.evolutionary import EvolutionaryCVRP


# Load CVRPLIB instance
file_path = "data/A-n32-k5.vrp"

data = parse_cvrplib(file_path)


# Create evolutionary optimizer
optimizer = EvolutionaryCVRP(
    coordinates=data["coordinates"],
    demands=data["demands"],
    capacity=data["capacity"],
    depot=data["depot"],
    population_size=50,
    generations=100,
    mutation_rate=0.2,
    crossover_rate=0.9,
)


# Run optimization
result = optimizer.run()


# Display results
print("\n==============================")
print("   EVOLUTIONARY CVRP RESULT")
print("==============================")

print("Instance:", data["name"])
print("Best Distance:", result["best_distance"])
print("Vehicles Used:", result["vehicles_used"])
print("Feasible:", result["feasible"])


print("\nBest Routes:")

if result["best_routes"] is not None:

    for i, route in enumerate(
        result["best_routes"],
        start=1
    ):
        print(
            f"Vehicle {i}: "
            f"Depot -> {route} -> Depot"
        )


# Display ML controller statistics
print("\n==============================")
print("   OPERATOR STATISTICS")
print("==============================")

for operator, stats in result["operator_statistics"].items():

    print(f"\nOperator: {operator}")
    print("Trials:", stats["trials"])
    print("Improvements:", stats["improvements"])
    print("Average Reward:", stats["average_reward"])


print("\nOptimization completed.")