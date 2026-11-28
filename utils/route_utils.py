import math


def euclidean_distance(point1, point2):
    """
    Calculate EUC_2D distance using the standard
    nearest-integer convention.

    For positive distances:
        rounded_distance = floor(distance + 0.5)
    """

    x1, y1 = point1
    x2, y2 = point2

    distance = math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )

    return math.floor(distance + 0.5)


def calculate_distance(route, coordinates, depot):
    """
    Calculate the total distance of one CVRP route.

    Route:
        Depot -> customers -> Depot
    """

    if not route:
        return 0

    distance = 0

    # Depot -> first customer
    distance += euclidean_distance(
        coordinates[depot],
        coordinates[route[0]]
    )

    # Customer -> customer
    for i in range(len(route) - 1):
        distance += euclidean_distance(
            coordinates[route[i]],
            coordinates[route[i + 1]]
        )

    # Last customer -> depot
    distance += euclidean_distance(
        coordinates[route[-1]],
        coordinates[depot]
    )

    return distance


def route_demand(route, demands):
    """
    Calculate the total demand of one route.
    """

    return sum(
        demands[node]
        for node in route
    )


def is_route_feasible(route, demands, capacity):
    """
    Check whether a route satisfies
    the vehicle capacity constraint.
    """

    return route_demand(
        route,
        demands
    ) <= capacity


def total_solution_distance(solution, coordinates, depot):
    """
    Calculate the total distance of all routes.
    """

    return sum(
        calculate_distance(
            route,
            coordinates,
            depot
        )
        for route in solution
    )


def solution_is_feasible(solution, demands, capacity):
    """
    Check whether every route satisfies
    the vehicle capacity constraint.
    """

    return all(
        is_route_feasible(
            route,
            demands,
            capacity
        )
        for route in solution
    )