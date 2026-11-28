import random

from utils.route_utils import (
    total_solution_distance,
    solution_is_feasible,
)


class BaselineEvolutionaryCVRP:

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
    ):

        self.coordinates = coordinates
        self.demands = demands
        self.capacity = capacity
        self.depot = depot

        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate

        self.customers = [
            node for node in coordinates
            if node != depot
        ]

    # -----------------------------
    # Create one random solution
    # -----------------------------
    def create_chromosome(self):

        chromosome = self.customers.copy()

        random.shuffle(chromosome)

        return chromosome

    # -----------------------------
    # Create population
    # -----------------------------
    def create_population(self):

        return [
            self.create_chromosome()
            for _ in range(self.population_size)
        ]

    # -----------------------------
    # Convert chromosome into routes
    # -----------------------------
    def decode(self, chromosome):

        routes = []

        current_route = []
        current_demand = 0

        for customer in chromosome:

            demand = self.demands[customer]

            if (
                current_route
                and current_demand + demand > self.capacity
            ):

                routes.append(current_route)

                current_route = []
                current_demand = 0

            current_route.append(customer)

            current_demand += demand

        if current_route:
            routes.append(current_route)

        return routes

    # -----------------------------
    # Evaluate solution
    # -----------------------------
    def evaluate(self, chromosome):

        routes = self.decode(chromosome)

        distance = total_solution_distance(
            routes,
            self.coordinates,
            self.depot,
        )

        feasible = solution_is_feasible(
            routes,
            self.demands,
            self.capacity,
        )

        return distance, routes, feasible

    # -----------------------------
    # Crossover
    # -----------------------------
    def crossover(self, parent1, parent2):

        if len(parent1) < 2:
            return parent1.copy()

        start, end = sorted(
            random.sample(
                range(len(parent1)),
                2
            )
        )

        child = [None] * len(parent1)

        child[start:end + 1] = (
            parent1[start:end + 1]
        )

        remaining = [
            gene
            for gene in parent2
            if gene not in child
        ]

        index = 0

        for i in range(len(child)):

            if child[i] is None:

                child[i] = remaining[index]

                index += 1

        return child

    # -----------------------------
    # Mutation
    # -----------------------------
    def mutate(self, chromosome):

        chromosome = chromosome.copy()

        if len(chromosome) >= 2:

            i, j = random.sample(
                range(len(chromosome)),
                2
            )

            chromosome[i], chromosome[j] = (
                chromosome[j],
                chromosome[i],
            )

        return chromosome

    # -----------------------------
    # Tournament selection
    # -----------------------------
    def tournament_selection(
        self,
        population,
        fitness_values,
        tournament_size=3,
    ):

        selected_indices = random.sample(
            range(len(population)),
            min(
                tournament_size,
                len(population)
            ),
        )

        best_index = min(
            selected_indices,
            key=lambda index: fitness_values[index],
        )

        return population[best_index].copy()

    # -----------------------------
    # Main evolutionary algorithm
    # -----------------------------
    def run(self):

        population = self.create_population()

        best_chromosome = None
        best_distance = float("inf")
        best_routes = None

        history = []

        for generation in range(self.generations):

            evaluated = []

            # Evaluate population
            for chromosome in population:

                distance, routes, feasible = (
                    self.evaluate(chromosome)
                )

                if not feasible:
                    distance += 1_000_000

                evaluated.append(
                    (
                        distance,
                        chromosome,
                        routes,
                        feasible,
                    )
                )

                # Store best feasible solution
                if (
                    feasible
                    and distance < best_distance
                ):

                    best_distance = distance

                    best_chromosome = (
                        chromosome.copy()
                    )

                    best_routes = [
                        route.copy()
                        for route in routes
                    ]

            # Sort by fitness
            evaluated.sort(
                key=lambda item: item[0]
            )

            history.append(best_distance)

            # Keep elite solutions
            elite_count = max(
                2,
                self.population_size // 10,
            )

            new_population = [
                item[1].copy()
                for item in evaluated[:elite_count]
            ]

            fitness_values = [
                item[0]
                for item in evaluated
            ]

            # Generate remaining population
            while (
                len(new_population)
                < self.population_size
            ):

                parent1 = (
                    self.tournament_selection(
                        population,
                        fitness_values,
                    )
                )

                parent2 = (
                    self.tournament_selection(
                        population,
                        fitness_values,
                    )
                )

                # Fixed conventional strategy:
                # crossover first
                if random.random() < self.crossover_rate:

                    child = self.crossover(
                        parent1,
                        parent2,
                    )

                else:

                    child = parent1.copy()

                # Fixed mutation probability
                if random.random() < self.mutation_rate:

                    child = self.mutate(child)

                new_population.append(child)

            population = new_population

        return {
            "best_distance": best_distance,
            "best_routes": best_routes,
            "best_chromosome": best_chromosome,
            "vehicles_used": (
                len(best_routes)
                if best_routes is not None
                else 0
            ),
            "feasible": (
                best_routes is not None
            ),
            "history": history,
        }