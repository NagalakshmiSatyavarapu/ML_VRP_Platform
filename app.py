
import json
import math
import random
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms.evolutionary import EvolutionaryCVRP
from utils.cvrplib_parser import parse_cvrplib


# ---------------------------------------------------------
# APPLICATION CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="ML-VRP Optimization Platform",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_INSTANCE = ROOT_DIR / "data" / "A-n32-k5.vrp"


# ---------------------------------------------------------
# DATA NORMALIZATION
# ---------------------------------------------------------

def normalize_mapping(values, value_name):
    """Normalize node-indexed dictionaries or lists."""
    if isinstance(values, dict):
        result = {}
        for key, value in values.items():
            result[int(key)] = value
        return result

    if isinstance(values, (list, tuple)):
        return {
            index + 1: value
            for index, value in enumerate(values)
        }

    raise ValueError(
        f"Unsupported {value_name} format: {type(values).__name__}"
    )


def load_instance(file_path):
    """Load a CVRPLIB instance using the existing project parser."""
    data = parse_cvrplib(str(file_path))

    coordinates = normalize_mapping(
        data["coordinates"], "coordinates"
    )
    demands = normalize_mapping(data["demands"], "demands")

    coordinates = {
        node: (float(point[0]), float(point[1]))
        for node, point in coordinates.items()
    }
    demands = {
        node: int(value)
        for node, value in demands.items()
    }

    capacity = int(data["capacity"])
    depot = int(data["depot"])

    if depot not in coordinates:
        raise ValueError(f"Depot node {depot} has no coordinates.")

    if not coordinates:
        raise ValueError("The instance contains no coordinates.")

    if capacity <= 0:
        raise ValueError("Vehicle capacity must be positive.")

    missing_demands = set(coordinates) - set(demands)
    if missing_demands:
        raise ValueError(
            f"Missing demands for nodes: {sorted(missing_demands)}"
        )

    if any(demand < 0 for demand in demands.values()):
        raise ValueError("Negative customer demands are unsupported.")

    if any(
        demand > capacity
        for node, demand in demands.items()
        if node != depot
    ):
        raise ValueError(
            "At least one customer demand exceeds vehicle capacity."
        )

    return {
        "name": data.get("name", Path(file_path).stem),
        "coordinates": coordinates,
        "demands": demands,
        "capacity": capacity,
        "depot": depot,
    }


# ---------------------------------------------------------
# ROUTE UTILITIES
# ---------------------------------------------------------

def distance_between(point_a, point_b):
    """Euclidean distance between two coordinate pairs."""
    return math.hypot(
        point_a[0] - point_b[0],
        point_a[1] - point_b[1],
    )


def route_distance(route, coordinates, depot):
    """Calculate a closed route's distance, including depot travel."""
    if not route:
        return 0.0

    nodes = list(route)

    # Handle either customer-only routes or routes that
    # already include the depot at their endpoints.
    if nodes[0] == depot:
        nodes = nodes[1:]
    if nodes and nodes[-1] == depot:
        nodes = nodes[:-1]

    if not nodes:
        return 0.0

    total = distance_between(
        coordinates[depot], coordinates[nodes[0]]
    )

    for first, second in zip(nodes, nodes[1:]):
        total += distance_between(
            coordinates[first], coordinates[second]
        )

    total += distance_between(
        coordinates[nodes[-1]], coordinates[depot]
    )

    return total


def solution_distance(routes, coordinates, depot):
    return sum(
        route_distance(route, coordinates, depot)
        for route in routes
    )


def check_solution(routes, demands, capacity, depot):
    """Check customer coverage and vehicle capacity."""
    customers = set(demands) - {depot}
    visited = []

    for route in routes:
        route = list(route)

        if route and route[0] == depot:
            route = route[1:]
        if route and route[-1] == depot:
            route = route[:-1]

        if depot in route:
            return False, "Depot appears inside a route."

        visited.extend(route)

        load = sum(demands.get(node, 0) for node in route)
        if load > capacity:
            return False, f"Vehicle capacity exceeded: {load}/{capacity}."

    if len(visited) != len(set(visited)):
        return False, "A customer is visited more than once."

    if set(visited) != customers:
        return False, "One or more customers are missing."

    return True, "All customers covered; capacity constraints satisfied."


def route_rows(routes, demands, coordinates, capacity, depot):
    """Create a detailed table for the displayed solution."""
    rows = []

    for index, original_route in enumerate(routes, start=1):
        route = list(original_route)

        if route and route[0] == depot:
            route = route[1:]
        if route and route[-1] == depot:
            route = route[:-1]

        load = sum(demands.get(node, 0) for node in route)

        rows.append({
            "Vehicle": index,
            "Route": " → ".join(
                [str(depot)] + [str(n) for n in route] + [str(depot)]
            ),
            "Customers": len(route),
            "Load": load,
            "Capacity Used (%)": round(
                100 * load / capacity, 1
            ),
            "Distance": round(
                route_distance(route, coordinates, depot), 3
            ),
            "Feasible": load <= capacity,
        })

    return rows


# ---------------------------------------------------------
# GREEDY BASELINE
# Implemented here; no extra algorithm module is required.
# ---------------------------------------------------------

def nearest_neighbor_solution(
    coordinates, demands, capacity, depot
):
    """Build a feasible nearest-neighbor solution when possible."""
    unvisited = set(demands) - {depot}
    routes = []

    while unvisited:
        current = depot
        remaining_capacity = capacity
        route = []

        while True:
            candidates = [
                node for node in unvisited
                if demands[node] <= remaining_capacity
            ]

            if not candidates:
                break

            next_node = min(
                candidates,
                key=lambda node: distance_between(
                    coordinates[current], coordinates[node]
                ),
            )

            route.append(next_node)
            unvisited.remove(next_node)
            remaining_capacity -= demands[next_node]
            current = next_node

        if not route:
            raise ValueError(
                "The greedy baseline could not serve a remaining customer."
            )

        routes.append(route)

    return routes


# ---------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------

def create_route_figure(
    routes, coordinates, depot, title
):
    fig = go.Figure()

    # Customer locations
    customer_nodes = [
        node for node in coordinates if node != depot
    ]

    fig.add_trace(go.Scatter(
        x=[coordinates[n][0] for n in customer_nodes],
        y=[coordinates[n][1] for n in customer_nodes],
        mode="markers+text",
        text=[str(n) for n in customer_nodes],
        textposition="top center",
        name="Customers",
        marker=dict(size=9, symbol="circle"),
        hovertemplate=(
            "Customer %{text}<br>"
            "X: %{x}<br>Y: %{y}<extra></extra>"
        ),
    ))

    # Depot
    fig.add_trace(go.Scatter(
        x=[coordinates[depot][0]],
        y=[coordinates[depot][1]],
        mode="markers+text",
        text=[f"Depot {depot}"],
        textposition="bottom center",
        name="Depot",
        marker=dict(size=17, symbol="star"),
    ))

    # One trace per vehicle
    for index, original_route in enumerate(routes, start=1):
        route = list(original_route)

        if route and route[0] == depot:
            route = route[1:]
        if route and route[-1] == depot:
            route = route[:-1]

        if not route:
            continue

        closed_route = [depot] + route + [depot]

        fig.add_trace(go.Scatter(
            x=[coordinates[n][0] for n in closed_route],
            y=[coordinates[n][1] for n in closed_route],
            mode="lines+markers",
            name=f"Vehicle {index}",
            line=dict(width=2),
            marker=dict(size=5),
            hovertemplate=(
                "X: %{x}<br>Y: %{y}<extra></extra>"
            ),
        ))

    fig.update_layout(
        title=title,
        xaxis_title="X coordinate",
        yaxis_title="Y coordinate",
        template="plotly_white",
        height=580,
        legend_title="Route legend",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    fig.update_xaxes(showgrid=True, zeroline=False)
    fig.update_yaxes(
        showgrid=True,
        zeroline=False,
        scaleanchor="x",
        scaleratio=1,
    )

    return fig


def extract_history(history):
    """Convert common history formats into numeric distances."""
    values = []

    if history is None:
        return values

    if isinstance(history, dict):
        history = list(history.values())

    if not isinstance(history, (list, tuple)):
        return values

    for item in history:
        try:
            if isinstance(item, dict):
                candidate = None

                for key in (
                    "best_distance",
                    "best_fitness",
                    "distance",
                    "fitness",
                ):
                    if key in item:
                        candidate = item[key]
                        break

                if candidate is None:
                    continue
            elif isinstance(item, (list, tuple)):
                if not item:
                    continue
                candidate = item[-1]
            else:
                candidate = item

            number = float(candidate)

            if math.isfinite(number):
                values.append(number)

        except (TypeError, ValueError):
            continue

    return values


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.sidebar.title("🚚 VRP Control Center")
st.sidebar.caption("Configure and run your optimization experiment.")

st.sidebar.subheader("1. Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload a CVRPLIB .vrp file",
    type=["vrp"],
    help="Leave empty to use data/A-n32-k5.vrp.",
)

st.sidebar.subheader("2. Evolutionary algorithm")

population_size = st.sidebar.slider(
    "Population size", 10, 100, 50, step=10
)

generations = st.sidebar.slider(
    "Generations", 10, 300, 100, step=10
)

mutation_rate = st.sidebar.slider(
    "Mutation rate", 0.01, 0.80, 0.20, step=0.01
)

crossover_rate = st.sidebar.slider(
    "Crossover rate", 0.10, 1.00, 0.90, step=0.05
)

random_seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999999,
    value=42,
    step=1,
)

run_comparison = st.sidebar.checkbox(
    "Compare with nearest-neighbor baseline",
    value=True,
)

st.sidebar.info(
    "The current evolutionary algorithm is the optimization engine. "
    "The ML-assisted operator-selection layer must be integrated and "
    "evaluated separately before the platform can claim ML-driven gains."
)


# ---------------------------------------------------------
# MAIN DASHBOARD
# ---------------------------------------------------------

st.title("🚚 ML-Assisted Evolutionary VRP Platform")

st.markdown(
    "### Machine-Learning-Assisted Evolutionary Vehicle-Routing "
    "Algorithm Design Platform"
)

st.write(
    "Explore vehicle routes, enforce capacity constraints, compare "
    "optimization approaches, and inspect experiment metrics."
)

st.divider()

if uploaded_file is not None:
    import tempfile

    temp_file = tempfile.NamedTemporaryFile(
        mode="wb", suffix=".vrp", delete=False
    )
    temp_file.write(uploaded_file.getvalue())
    temp_file.close()
    instance_path = Path(temp_file.name)
    uploaded_instance = True
else:
    instance_path = DEFAULT_INSTANCE
    uploaded_instance = False

if not instance_path.exists():
    st.error(
        f"Dataset not found: {instance_path}\n\n"
        "Place A-n32-k5.vrp inside the project's data folder, "
        "or upload a CVRPLIB .vrp file using the sidebar."
    )
    st.stop()

try:
    instance = load_instance(instance_path)
except Exception as exc:
    st.error(f"Could not load the CVRPLIB instance: {exc}")
    st.stop()
finally:
    if uploaded_file is not None:
        try:
            instance_path.unlink(missing_ok=True)
        except OSError:
            pass

coordinates = instance["coordinates"]
demands = instance["demands"]
capacity = instance["capacity"]
depot = instance["depot"]

customer_count = len(set(demands) - {depot})

info_col1, info_col2, info_col3, info_col4 = st.columns(4)

info_col1.metric("Instance", str(instance["name"]))
info_col2.metric("Customers", customer_count)
info_col3.metric("Vehicle capacity", capacity)
info_col4.metric("Coordinate nodes", len(coordinates))

with st.expander("View instance details"):
    st.write(f"**Depot node:** {depot}")
    st.write(f"**Total customer demand:** {sum(demands.values()) - demands[depot]}")
    st.write(f"**Dataset file:** {instance_path.name}")

st.divider()

# ---------------------------------------------------------
# RUN EXPERIMENT
# ---------------------------------------------------------

st.subheader("Run optimization")

if st.button(
    "▶ Run optimization experiment",
    type="primary",
    use_container_width=True,
):
    try:
        random.seed(int(random_seed))

        with st.spinner("Running the evolutionary algorithm..."):
            algorithm = EvolutionaryCVRP(
                coordinates=coordinates,
                demands=demands,
                capacity=capacity,
                depot=depot,
                population_size=population_size,
                generations=generations,
                mutation_rate=mutation_rate,
                crossover_rate=crossover_rate,
            )

            result = algorithm.run()

        if not isinstance(result, dict):
            raise ValueError(
                "EvolutionaryCVRP.run() must return a dictionary."
            )

        required_keys = {
            "best_distance",
            "best_routes",
            "vehicles_used",
            "feasible",
            "history",
        }

        missing_keys = required_keys - set(result)

        if missing_keys:
            raise ValueError(
                "The evolutionary result is missing these keys: "
                + ", ".join(sorted(missing_keys))
            )

        best_routes = result["best_routes"]

        if not isinstance(best_routes, (list, tuple)):
            raise ValueError("best_routes must be a list of routes.")

        best_distance = float(result["best_distance"])

        if not math.isfinite(best_distance):
            raise ValueError("The algorithm returned an invalid distance.")

        verified_feasible, feasibility_message = check_solution(
            best_routes, demands, capacity, depot
        )

        result_feasible = (
            bool(result["feasible"]) and verified_feasible
        )

        greedy_routes = None
        greedy_distance = None
        greedy_feasible = False

        if run_comparison:
            greedy_routes = nearest_neighbor_solution(
                coordinates, demands, capacity, depot
            )
            greedy_distance = solution_distance(
                greedy_routes, coordinates, depot
            )
            greedy_feasible, _ = check_solution(
                greedy_routes, demands, capacity, depot
            )

        history = extract_history(result["history"])

        st.session_state["vrp_experiment"] = {
            "instance_name": str(instance["name"]),
            "best_distance": best_distance,
            "best_routes": [list(route) for route in best_routes],
            "vehicles_used": int(result["vehicles_used"]),
            "feasible": result_feasible,
            "feasibility_message": feasibility_message,
            "history": history,
            "greedy_routes": greedy_routes,
            "greedy_distance": greedy_distance,
            "greedy_feasible": greedy_feasible,
            "population_size": population_size,
            "generations": generations,
            "mutation_rate": mutation_rate,
            "crossover_rate": crossover_rate,
            "random_seed": int(random_seed),
        }

        st.success("Optimization experiment completed.")

    except Exception as exc:
        st.error(
            f"Experiment failed: {exc}\n\n"
            "Check the terminal traceback and confirm that your parser "
            "and evolutionary algorithm match the project's interfaces."
        )

# ---------------------------------------------------------
# RESULTS
# ---------------------------------------------------------

experiment = st.session_state.get("vrp_experiment")

if experiment is None:
    st.info(
        "Choose your settings in the sidebar and click "
        "'Run optimization experiment' to display results."
    )
    st.stop()

st.subheader("📊 Optimization results")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Best distance",
    f"{experiment['best_distance']:.2f}",
)

metric2.metric(
    "Vehicles used",
    experiment["vehicles_used"],
)

metric3.metric(
    "Customers served",
    customer_count,
)

metric4.metric(
    "Solution feasibility",
    "FEASIBLE" if experiment["feasible"] else "CHECK FAILED",
)

if experiment["feasible"]:
    st.success(
        "The returned solution passes the app's customer-coverage "
        "and capacity checks."
    )
else:
    st.error(
        "The solution did not pass all checks. "
        + experiment["feasibility_message"]
    )

tab_routes, tab_comparison, tab_history, tab_export = st.tabs([
    "🗺️ Route visualization",
    "⚖️ Algorithm comparison",
    "📈 Search history",
    "📥 Export results",
])

with tab_routes:
    st.markdown("#### Vehicle routes")

    route_figure = create_route_figure(
        experiment["best_routes"],
        coordinates,
        depot,
        "Evolutionary algorithm — vehicle routes",
    )

    st.plotly_chart(route_figure, use_container_width=True)

    route_table = pd.DataFrame(
        route_rows(
            experiment["best_routes"],
            demands,
            coordinates,
            capacity,
            depot,
        )
    )

    st.dataframe(route_table, use_container_width=True, hide_index=True)

    st.caption(
        "Distances use Euclidean coordinates. If the evolutionary "
        "algorithm uses a different distance convention, reconcile "
        "the metrics before comparing results."
    )

with tab_comparison:
    st.markdown("#### Evolutionary algorithm vs. greedy baseline")

    if experiment["greedy_routes"] is None:
        st.info(
            "Enable the nearest-neighbor comparison in the sidebar "
            "and run the experiment again."
        )
    else:
        comparison = pd.DataFrame([
            {
                "Method": "Evolutionary algorithm",
                "Distance": experiment["best_distance"],
                "Vehicles": experiment["vehicles_used"],
                "Feasible": experiment["feasible"],
            },
            {
                "Method": "Nearest-neighbor baseline",
                "Distance": experiment["greedy_distance"],
                "Vehicles": len(experiment["greedy_routes"]),
                "Feasible": experiment["greedy_feasible"],
            },
        ])

        st.dataframe(
            comparison.round({"Distance": 3}),
            use_container_width=True,
            hide_index=True,
        )

        greedy_distance = experiment["greedy_distance"]

        if greedy_distance > 0:
            improvement = (
                (greedy_distance - experiment["best_distance"])
                / greedy_distance
            ) * 100

            st.metric(
                "Distance change vs. greedy baseline",
                f"{improvement:+.2f}%",
                help=(
                    "Positive means the evolutionary result has a "
                    "shorter distance. Negative means it is longer."
                ),
            )

        st.caption(
            "This is a single-run comparison, not a statistical benchmark. "
            "Use multiple seeds and equal evaluation budgets for stronger "
            "experimental conclusions."
        )

        st.plotly_chart(
            create_route_figure(
                experiment["greedy_routes"],
                coordinates,
                depot,
                "Nearest-neighbor baseline — vehicle routes",
            ),
            use_container_width=True,
        )

with tab_history:
    st.markdown("#### Evolutionary search history")

    history = experiment["history"]

    if history:
        history_df = pd.DataFrame({
            "Generation": list(range(1, len(history) + 1)),
            "Best recorded value": history,
        })

        history_figure = go.Figure()

        history_figure.add_trace(go.Scatter(
            x=history_df["Generation"],
            y=history_df["Best recorded value"],
            mode="lines",
            name="Recorded history",
            line=dict(width=3),
        ))

        history_figure.update_layout(
            title="Recorded optimization history",
            xaxis_title="History entry",
            yaxis_title="Recorded value",
            template="plotly_white",
            height=420,
        )

        st.plotly_chart(
            history_figure,
            use_container_width=True,
        )

        st.caption(
            "The x-axis represents history entries. It represents actual "
            "generations only if the algorithm records one value per generation."
        )
    else:
        st.warning(
            "No numeric history could be extracted. Check the format "
            "of the history field returned by EvolutionaryCVRP.run()."
        )

with tab_export:
    st.markdown("#### Download experiment artifacts")

    export_routes = []

    for index, route in enumerate(
        experiment["best_routes"], start=1
    ):
        export_routes.append({
            "vehicle": index,
            "route": [depot] + list(route) + [depot],
            "distance": route_distance(route, coordinates, depot),
            "load": sum(
                demands.get(node, 0)
                for node in route
                if node != depot
            ),
        })

    payload = {
        "project": "ML-VRP-Platform",
        "instance": experiment["instance_name"],
        "algorithm": "EvolutionaryCVRP",
        "best_distance": experiment["best_distance"],
        "vehicles_used": experiment["vehicles_used"],
        "feasible": experiment["feasible"],
        "feasibility_message": experiment["feasibility_message"],
        "parameters": {
            "population_size": experiment["population_size"],
            "generations": experiment["generations"],
            "mutation_rate": experiment["mutation_rate"],
            "crossover_rate": experiment["crossover_rate"],
            "random_seed": experiment["random_seed"],
        },
        "routes": export_routes,
        "history": experiment["history"],
    }

    if experiment["greedy_routes"] is not None:
        payload["nearest_neighbor_baseline"] = {
            "distance": experiment["greedy_distance"],
            "feasible": experiment["greedy_feasible"],
            "routes": experiment["greedy_routes"],
        }

    export_col1, export_col2 = st.columns(2)

    with export_col1:
        st.download_button(
            "⬇ Download results (JSON)",
            data=json.dumps(payload, indent=2),
            file_name="vrp_experiment_results.json",
            mime="application/json",
            use_container_width=True,
        )

    with export_col2:
        csv_data = pd.DataFrame(export_routes).to_csv(index=False)

        st.download_button(
            "⬇ Download routes (CSV)",
            data=csv_data,
            file_name="vrp_routes.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.divider()

st.caption(
    "Academic prototype | CVRPLIB | Evolutionary optimization | "
    "ML-assisted strategy selection remains a separate integration step"
)
