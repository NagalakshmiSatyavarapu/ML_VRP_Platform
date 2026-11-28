
import random
import math
import numpy as np

from ml.operator_controller import OperatorController
from utils.route_utils import (
    total_solution_distance,
    solution_is_feasible,
)


class EvolutionaryCVRP:
    """
    ML-assisted Genetic Algorithm for the Capacitated Vehicle Routing Problem.

    Chromosome:
        A permutation of all customer IDs.

    Decoder:
        Splits the chromosome into capacity-feasible routes.

    ML assistance:
        Selects crossover or mutation using instance features and
        search progress. Controller feedback is updated once per
        generation to reduce unnecessary ML overhead.
    """

    def __init__(
        self,
        coordinates,
        demands,
        capacity,
        depot=1,
        population_size=50,
        generations=100,
        mutation_rate=0.2,
        crossover_rate=0.9,
        random_seed=None,
    ):
        if random_seed is not None:
            random.seed(random_seed)
            np.random.seed(random_seed)

        self.coordinates = coordinates
        self.demands = demands
        self.capacity = float(capacity)
        self.depot = depot

        self.population_size = max(4, int(population_size))
        self.generations = max(1, int(generations))
        self.mutation_rate = min(1.0, max(0.0, float(mutation_rate)))
        self.crossover_rate = min(1.0, max(0.0, float(crossover_rate)))

        if self.capacity <= 0:
            raise ValueError("Vehicle capacity must be greater than zero.")

        if depot not in coordinates:
            raise ValueError(f"Depot {depot} is missing from coordinates.")

        self.customers = [
            node for node in coordinates if node != depot
        ]

        missing_demands = [
            node for node in self.customers if node not in demands
        ]
        if missing_demands:
            raise ValueError(
                f"Demand values are missing for customers: {missing_demands}"
            )

        oversized = [
            node for node in self.customers
            if float(self.demands[node]) > self.capacity
        ]
        if oversized:
            raise ValueError(
                "Some customer demands exceed vehicle capacity: "
                f"{oversized}"
            )

        self.controller = OperatorController()
        self._evaluation_cache = {}

        self.set_instance_features()

    # ---------------------------------------------------------
    # INSTANCE FEATURES
    # ---------------------------------------------------------

    def set_instance_features(self):
        customer_demands = [
            float(self.demands[node]) for node in self.customers
        ]

        depot_x, depot_y = self.coordinates[self.depot]

        depot_distances = [
            math.hypot(
                self.coordinates[node][0] - depot_x,
                self.coordinates[node][1] - depot_y,
            )
            for node in self.customers
        ]

        all_x = [point[0] for point in self.coordinates.values()]
        all_y = [point[1] for point in self.coordinates.values()]

        coordinate_spread = float(np.std(all_x + all_y)) if all_x else 0.0

        self.controller.set_instance_features(
            num_customers=len(self.customers),
            average_demand=float(np.mean(customer_demands))
            if customer_demands else 0.0,
            maximum_demand=max(customer_demands)
            if customer_demands else 0.0,
            demand_std=float(np.std(customer_demands))
            if customer_demands else 0.0,
            capacity=self.capacity,
            average_depot_distance=float(np.mean(depot_distances))
            if depot_distances else 0.0,
            coordinate_spread=coordinate_spread,
        )

    # ---------------------------------------------------------
    # CHROMOSOMES AND POPULATION
    # ---------------------------------------------------------

    def create_chromosome(self):
        chromosome = self.customers.copy()
        random.shuffle(chromosome)
        return chromosome

    def create_population(self):
        if not self.customers:
            return [[] for _ in range(self.population_size)]

        return [
            self.create_chromosome()
            for _ in range(self.population_size)
        ]

    # ---------------------------------------------------------
    # DECODE A CHROMOSOME INTO VEHICLE ROUTES
    # ---------------------------------------------------------

    def decode(self, chromosome):
        routes = []
        current_route = []
        current_load = 0.0

        for customer in chromosome:
            demand = float(self.demands[customer])

            if (
                current_route
                and current_load + demand > self.capacity
            ):
                routes.append(current_route)
                current_route = []
                current_load = 0.0

            current_route.append(customer)
            current_load += demand

        if current_route:
            routes.append(current_route)

        return routes

    # ---------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------

    def evaluate(self, chromosome):
        key = tuple(chromosome)

        if key in self._evaluation_cache:
            return self._evaluation_cache[key]

        routes = self.decode(chromosome)

        distance = float(
            total_solution_distance(
                routes,
                self.coordinates,
                self.depot,
            )
        )

        feasible = bool(
            solution_is_feasible(
                routes,
                self.demands,
                self.capacity,
            )
        )

        result = (distance, routes, feasible)
        self._evaluation_cache[key] = result
        return result

    def fitness(self, chromosome):
        distance, _, feasible = self.evaluate(chromosome)

        if not feasible:
            return distance + 1_000_000.0

        return distance

    # ---------------------------------------------------------
    # GENETIC OPERATORS
    # ---------------------------------------------------------

    def crossover(self, parent1, parent2):
        """Order crossover (OX), preserving a valid permutation."""
        size = len(parent1)

        if size < 2:
            return parent1.copy()

        start, end = sorted(random.sample(range(size), 2))

        child = [None] * size
        child[start:end + 1] = parent1[start:end + 1]

        remaining = [
            gene for gene in parent2 if gene not in child
        ]

        remaining_index = 0

        for index in range(size):
            if child[index] is None:
                child[index] = remaining[remaining_index]
                remaining_index += 1

        return child

    def mutate(self, chromosome):
        """Swap mutation."""
        mutated = chromosome.copy()

        if len(mutated) >= 2:
            i, j = random.sample(range(len(mutated)), 2)
            mutated[i], mutated[j] = mutated[j], mutated[i]

        return mutated

    def tournament_selection(
        self,
        population,
        fitness_values,
        tournament_size=3,
    ):
        if not population:
            raise ValueError("Cannot select from an empty population.")

        count = min(tournament_size, len(population))
        indices = random.sample(range(len(population)), count)
        winner_index = min(indices, key=lambda i: fitness_values[i])

        return population[winner_index].copy()

    # ---------------------------------------------------------
    # MAIN EVOLUTIONARY SEARCH
    # ---------------------------------------------------------

    def run(self):
        self._evaluation_cache.clear()
        population = self.create_population()

        best_chromosome = None
        best_routes = None
        best_distance = float("inf")
        history = []
        recent_improvement = 0.0

        # A valid empty-customer result.
        if not self.customers:
            return {
                "best_distance": 0.0,
                "best_routes": [],
                "best_chromosome": [],
                "vehicles_used": 0,
                "feasible": True,
                "history": [0.0] * self.generations,
                "operator_statistics": self.controller.get_statistics(),
                "ml_model_trained": self.controller.is_model_trained(),
                "training_samples": self.controller.get_training_samples(),
            }

        for generation in range(self.generations):
            evaluated = []

            # Evaluate each chromosome once per cache lifetime.
            for chromosome in population:
                distance, routes, feasible = self.evaluate(chromosome)

                score = distance if feasible else distance + 1_000_000.0

                evaluated.append(
                    (score, chromosome.copy(), routes, feasible, distance)
                )

                if feasible and distance < best_distance:
                    previous_best = best_distance
                    best_distance = distance
                    best_chromosome = chromosome.copy()
                    best_routes = [route.copy() for route in routes]

                    recent_improvement = (
                        previous_best - best_distance
                        if math.isfinite(previous_best)
                        else 0.0
                    )

            # IMPORTANT: sort whole records, then derive population and scores
            # from the same order so tournament selection remains aligned.
            evaluated.sort(key=lambda item: item[0])

            population = [item[1].copy() for item in evaluated]
            fitness_values = [item[0] for item in evaluated]

            history.append(
                best_distance if math.isfinite(best_distance) else float("nan")
            )

            # Keep the best solutions unchanged.
            elite_count = min(
                len(population),
                max(2, self.population_size // 10),
            )

            new_population = [
                item[1].copy() for item in evaluated[:elite_count]
            ]

            # Ask the ML controller once per generation instead of once
            # for every child, reducing repeated model-inference overhead.
            operator = self.controller.select_operator(
                generation=generation,
                total_generations=self.generations,
                current_distance=(
                    best_distance
                    if math.isfinite(best_distance)
                    else evaluated[0][4]
                ),
                recent_improvement=recent_improvement,
            )

            generation_rewards = []

            while len(new_population) < self.population_size:
                parent1 = self.tournament_selection(
                    population, fitness_values
                )
                parent2 = self.tournament_selection(
                    population, fitness_values
                )

                parent_distance, _, parent_feasible = self.evaluate(parent1)

                if not parent_feasible:
                    parent_distance += 1_000_000.0

                if (
                    operator == "crossover"
                    and random.random() < self.crossover_rate
                ):
                    child = self.crossover(parent1, parent2)
                else:
                    child = parent1.copy()

                # Mutation remains available even when crossover is selected.
                if random.random() < self.mutation_rate:
                    child = self.mutate(child)

                child_distance, _, child_feasible = self.evaluate(child)

                child_score = (
                    child_distance
                    if child_feasible
                    else child_distance + 1_000_000.0
                )

                generation_rewards.append(parent_distance - child_score)
                new_population.append(child)

            # One controller update per generation reduces training overhead.
            average_reward = (
                float(np.mean(generation_rewards))
                if generation_rewards else 0.0
            )

            self.controller.update(
                operator=operator,
                reward=average_reward,
                generation=generation,
                total_generations=self.generations,
                current_distance=(
                    best_distance
                    if math.isfinite(best_distance)
                    else 0.0
                ),
                recent_improvement=recent_improvement,
            )

            population = new_population[:self.population_size]

        # Final safety check: return only a genuinely feasible best solution.
        feasible_result = best_routes is not None

        return {
            "best_distance": (
                best_distance if feasible_result else None
            ),
            "best_routes": best_routes if feasible_result else [],
            "best_chromosome": (
                best_chromosome if feasible_result else []
            ),
            "vehicles_used": len(best_routes) if feasible_result else 0,
            "feasible": feasible_result,
            "history": history,
            "operator_statistics": self.controller.get_statistics(),
            "ml_model_trained": self.controller.is_model_trained(),
            "training_samples": self.controller.get_training_samples(),
        }
