from __future__ import annotations

import importlib
import inspect
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# 1. PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="ML-VRP | Routing Intelligence",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# IMPORTANT:
# The baseline algorithm is deliberately NOT imported here.
# It will be loaded only when a baseline run is requested.

from utils.cvrplib_parser import parse_cvrplib
from algorithms.evolutionary import EvolutionaryCVRP as MLEvolutionaryCVRP


# ============================================================
# 2. PROFESSIONAL DASHBOARD DESIGN
# ============================================================

st.markdown(
    """
    <style>
    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap'
    );

    .stApp {
        background: #f4f7fb;
        color: #182a42;
        font-family: 'DM Sans', sans-serif;
    }

    .main .block-container {
        max-width: 1450px;
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,251,0.94);
    }

    section[data-testid="stSidebar"] {
        background: #101d32;
        border-right: 1px solid #25344b;
    }

    section[data-testid="stSidebar"] * {
        color: #eaf1fb;
    }

    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #aabbd1;
    }

    .brand {
        padding: 8px 2px 20px;
    }

    .brand-icon {
        display: inline-block;
        background: linear-gradient(135deg,#5887ff,#2851c7);
        border-radius: 12px;
        padding: 9px 11px;
        font-size: 21px;
        margin-right: 9px;
    }

    .brand-name {
        font-family: 'Manrope',sans-serif;
        font-size: 18px;
        font-weight: 800;
        color: #fff;
        vertical-align: middle;
    }

    .brand-sub {
        color: #9fb0c8 !important;
        font-size: 11px;
        line-height: 1.6;
        margin-top: 10px;
    }

    .hero {
        background: linear-gradient(
            120deg,
            #111e35 0%,
            #1b3458 60%,
            #28528b 100%
        );
        color: white;
        border-radius: 20px;
        padding: 27px 30px;
        margin: 2px 0 22px;
        box-shadow: 0 12px 32px rgba(20,36,58,.12);
    }

    .hero-kicker {
        color: #a9c4ff;
        text-transform: uppercase;
        letter-spacing: 1.8px;
        font-size: 10px;
        font-weight: 800;
    }

    .hero-title {
        font-family: 'Manrope',sans-serif;
        font-size: 28px;
        line-height: 1.3;
        font-weight: 800;
        letter-spacing: -.7px;
        margin: 7px 0 10px;
        color: #fff;
    }

    .hero-copy {
        color: #d0dced;
        font-size: 13px;
        max-width: 820px;
        line-height: 1.75;
        margin: 0;
    }

    .hero-tag {
        display: inline-block;
        border: 1px solid rgba(255,255,255,.2);
        background: rgba(255,255,255,.08);
        padding: 6px 10px;
        border-radius: 20px;
        font-size: 10px;
        margin: 14px 6px 0 0;
        color: #edf3ff;
    }

    .section-title {
        font-family: 'Manrope',sans-serif;
        font-size: 17px;
        font-weight: 800;
        color: #1a2d46;
        margin: 9px 0 12px;
    }

    .section-note {
        font-size: 12px;
        color: #77879c;
        margin-top: -7px;
        margin-bottom: 14px;
    }

    .kpi {
        border: 1px solid #e0e7f0;
        background: #fff;
        border-radius: 15px;
        padding: 16px 17px;
        min-height: 108px;
        box-shadow: 0 4px 18px rgba(20,45,80,.03);
    }

    .kpi-label {
        color: #75859a;
        font-size: 11px;
        font-weight: 700;
    }

    .kpi-value {
        color: #172b45;
        font-family: 'Manrope',sans-serif;
        font-size: 23px;
        font-weight: 800;
        margin-top: 8px;
        overflow-wrap: anywhere;
    }

    .kpi-note {
        color: #8795a8;
        font-size: 10px;
        margin-top: 3px;
    }

    .panel {
        background: #fff;
        border: 1px solid #e0e7f0;
        border-radius: 15px;
        padding: 18px 19px;
        box-shadow: 0 4px 18px rgba(20,45,80,.03);
    }

    div.stButton > button[kind="primary"] {
        background: #3568e8;
        color: #fff !important;
        border: 0;
        border-radius: 9px;
        min-height: 2.65rem;
        font-weight: 700;
    }

    div.stButton > button {
        border-radius: 9px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #e0e7f0;
        border-radius: 10px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. DATASET VALIDATION
# ============================================================

def validate_instance(data):
    """Check that the CVRPLIB parser returned the required fields."""

    required = (
        "coordinates",
        "demands",
        "capacity",
        "depot",
    )

    missing = [
        key for key in required
        if key not in data
    ]

    if missing:
        raise ValueError(
            "Dataset parser is missing: " + ", ".join(missing)
        )

    if not data["coordinates"]:
        raise ValueError("No node coordinates were found.")

    if data["depot"] not in data["coordinates"]:
        raise ValueError("The depot is missing from the coordinates.")

    if float(data["capacity"]) <= 0:
        raise ValueError("Vehicle capacity must be positive.")

    return data


def parse_uploaded_file(uploaded_file):
    """Save an uploaded file temporarily and parse it."""

    suffix = Path(uploaded_file.name).suffix or ".vrp"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix,
            mode="wb",
        ) as temporary_file:
            temporary_file.write(uploaded_file.getvalue())
            temp_path = temporary_file.name

        parsed = parse_cvrplib(temp_path)
        return validate_instance(parsed)

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ============================================================
# 4. LOAD BASELINE CLASS ONLY WHEN REQUIRED
# ============================================================

def get_baseline_class():
    """
    Find the baseline class at runtime.

    This avoids making the entire dashboard crash at startup
    if the baseline class uses a different name.
    """

    module = importlib.import_module(
        "algorithms.baseline_evolutionary"
    )

    known_names = (
        "BaselineEvolutionaryCVRP",
        "EvolutionaryCVRP",
    )

    for name in known_names:
        candidate = getattr(module, name, None)

        if inspect.isclass(candidate):
            return candidate

    for name, candidate in vars(module).items():
        if (
            inspect.isclass(candidate)
            and ("CVRP" in name or "Evolutionary" in name)
        ):
            return candidate

    raise ImportError(
        "The baseline module was imported, but no suitable "
        "CVRP evolutionary class was found. Check the class "
        "definition in algorithms/baseline_evolutionary.py."
    )


# ============================================================
# 5. ALGORITHM CONSTRUCTION
# ============================================================

def create_optimizer(
    algorithm_class,
    data,
    population_size,
    generations,
    crossover_rate,
    mutation_rate,
):
    """Pass settings supported by the algorithm constructor."""

    kwargs = {
        "coordinates": data["coordinates"],
        "demands": data["demands"],
        "capacity": data["capacity"],
        "depot": data["depot"],
        "population_size": int(population_size),
        "generations": int(generations),
        "crossover_rate": float(crossover_rate),
        "mutation_rate": float(mutation_rate),
    }

    try:
        signature = inspect.signature(algorithm_class)
        parameters = signature.parameters

        accepts_extra = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )

        if not accepts_extra:
            kwargs = {
                key: value
                for key, value in kwargs.items()
                if key in parameters
            }

    except (TypeError, ValueError):
        pass

    return algorithm_class(**kwargs)


# ============================================================
# 6. ROUTE DISTANCE AND FEASIBILITY
# ============================================================

def route_distance(data, route):
    """Compute Euclidean distance from depot through a route and back."""

    coordinates = data["coordinates"]
    depot = data["depot"]

    nodes = [depot] + list(route) + [depot]
    distance = 0.0

    for first, second in zip(nodes, nodes[1:]):
        if first not in coordinates or second not in coordinates:
            continue

        x1, y1 = coordinates[first]
        x2, y2 = coordinates[second]

        distance += (
            (x2 - x1) ** 2 + (y2 - y1) ** 2
        ) ** 0.5

    return distance


def check_feasibility(data, routes):
    """Check customer coverage, duplicates, and vehicle capacities."""

    if not routes:
        return False, "The algorithm did not return any routes."

    depot = data["depot"]
    customers = set(data["coordinates"]) - {depot}
    assigned = []

    for route in routes:
        route_nodes = list(route)
        assigned.extend(route_nodes)

        load = sum(
            float(data["demands"].get(node, 0))
            for node in route_nodes
        )

        if load > float(data["capacity"]) + 1e-9:
            return (
                False,
                f"A route exceeds vehicle capacity: "
                f"{load:g} > {data['capacity']}.",
            )

        if depot in route_nodes:
            return False, "A route includes the depot as a customer."

        if any(node not in customers for node in route_nodes):
            return False, "A route contains an unknown customer ID."

    if len(assigned) != len(set(assigned)):
        return False, "A customer appears in more than one route."

    if set(assigned) != customers:
        return False, "Some customers are missing from the routes."

    return (
        True,
        "Every customer is served once and capacities are respected.",
    )


# ============================================================
# 7. NORMALISE RESULTS FROM DIFFERENT ALGORITHMS
# ============================================================

def normalise_result(raw, elapsed, label, data):
    """Standardise result fields for the dashboard."""

    if not isinstance(raw, dict):
        raise TypeError(
            f"{label} returned {type(raw).__name__}; "
            "the dashboard expected a dictionary."
        )

    result = dict(raw)

    routes = result.get(
        "best_routes",
        result.get("routes", []),
    ) or []

    if not isinstance(routes, list):
        routes = list(routes)

    distance = result.get(
        "best_distance",
        result.get(
            "total_distance",
            result.get("distance"),
        ),
    )

    if distance is None:
        distance = sum(
            route_distance(data, route)
            for route in routes
        )

    if routes:
        feasible, feasibility_note = check_feasibility(data, routes)
    else:
        feasible = bool(result.get("feasible", False))
        feasibility_note = "No route details were returned."

    result.update({
        "method": label,
        "runtime": elapsed,
        "best_routes": routes,
        "best_distance": (
            float(distance)
            if distance is not None
            else float("nan")
        ),
        "vehicles_used": int(
            result.get("vehicles_used", len(routes))
        ),
        "feasible": feasible,
        "feasibility_note": feasibility_note,
        "history": result.get(
            "history",
            result.get(
                "convergence_history",
                result.get("fitness_history", []),
            ),
        ) or [],
    })

    return result


def run_algorithm(
    algorithm_class,
    label,
    data,
    population_size,
    generations,
    crossover_rate,
    mutation_rate,
):
    """Run one algorithm and capture execution time."""

    optimizer = create_optimizer(
        algorithm_class,
        data,
        population_size,
        generations,
        crossover_rate,
        mutation_rate,
    )

    started = time.perf_counter()
    raw_result = optimizer.run()
    elapsed = time.perf_counter() - started

    return normalise_result(
        raw_result,
        elapsed,
        label,
        data,
    )


# ============================================================
# 8. VISUALISATION
# ============================================================

def make_route_figure(data, result):
    coordinates = data["coordinates"]
    depot = data["depot"]

    figure = go.Figure()

    customers = [
        node for node in coordinates
        if node != depot
    ]

    figure.add_trace(
        go.Scatter(
            x=[coordinates[node][0] for node in customers],
            y=[coordinates[node][1] for node in customers],
            mode="markers+text",
            text=[str(node) for node in customers],
            textposition="top center",
            marker=dict(size=9, color="#3568e8"),
            name="Customers",
            hovertemplate="Customer %{text}<extra></extra>",
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[coordinates[depot][0]],
            y=[coordinates[depot][1]],
            mode="markers+text",
            text=[f"Depot {depot}"],
            textposition="bottom center",
            marker=dict(
                size=17,
                color="#e04f5f",
                symbol="star",
            ),
            name="Depot",
        )
    )

    for index, route in enumerate(
        result.get("best_routes", []),
        start=1,
    ):
        path = [depot] + list(route) + [depot]

        if any(node not in coordinates for node in path):
            continue

        figure.add_trace(
            go.Scatter(
                x=[coordinates[node][0] for node in path],
                y=[coordinates[node][1] for node in path],
                mode="lines+markers",
                marker=dict(size=5),
                line=dict(width=2.4),
                name=f"Vehicle {index}",
            )
        )

    figure.update_layout(
        height=510,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
        ),
        xaxis=dict(
            title="X coordinate",
            gridcolor="#e8eef5",
        ),
        yaxis=dict(
            title="Y coordinate",
            gridcolor="#e8eef5",
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    return figure


def make_convergence_figure(results):
    figure = go.Figure()

    for label, result in results.items():
        history = result.get("history", [])

        if isinstance(history, dict):
            history = list(history.values())

        values = []

        for item in history:
            try:
                if isinstance(item, dict):
                    item = item.get(
                        "best_distance",
                        item.get(
                            "best",
                            item.get(
                                "distance",
                                item.get("fitness"),
                            ),
                        ),
                    )

                values.append(float(item))

            except (TypeError, ValueError):
                continue

        if values:
            figure.add_trace(
                go.Scatter(
                    x=list(range(1, len(values) + 1)),
                    y=values,
                    mode="lines",
                    name=label,
                    line=dict(width=2.5),
                )
            )

    figure.update_layout(
        height=360,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_title="Generation",
        yaxis_title="Best distance / fitness",
        xaxis=dict(gridcolor="#e8eef5"),
        yaxis=dict(gridcolor="#e8eef5"),
    )

    return figure


# ============================================================
# 9. INITIALISE THE APPLICATION
# ============================================================

if "instance" not in st.session_state:
    st.session_state.instance = None
    st.session_state.filename = ""
    st.session_state.results = {}
    st.session_state.run_errors = {}

    default_file = ROOT / "data" / "A-n32-k5.vrp"

    if default_file.exists():
        try:
            parsed = parse_cvrplib(str(default_file))

            st.session_state.instance = validate_instance(parsed)
            st.session_state.filename = default_file.name

        except Exception as exc:
            st.session_state.default_load_error = str(exc)


# ============================================================
# 10. SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <span class="brand-icon">🚚</span>
            <span class="brand-name">Routing Intelligence</span>
            <div class="brand-sub">
                MACHINE-LEARNING-ASSISTED EVOLUTIONARY VRP PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Optimize",
            "Results & Analytics",
            "Dataset Explorer",
            "Methodology",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("**BENCHMARK DATASET**")

    uploaded_file = st.file_uploader(
        "Upload CVRPLIB file",
        type=["vrp", "txt"],
        help="Your default A-n32-k5.vrp loads automatically when available.",
    )

    if uploaded_file is not None:
        if st.button(
            "Load uploaded dataset",
            use_container_width=True,
        ):
            try:
                st.session_state.instance = parse_uploaded_file(
                    uploaded_file
                )
                st.session_state.filename = uploaded_file.name
                st.session_state.results = {}
                st.session_state.run_errors = {}

                st.success("Dataset loaded successfully.")
                st.rerun()

            except Exception:
                st.error("Could not load this dataset.")

                with st.expander("Technical details"):
                    st.code(traceback.format_exc())

    st.markdown("---")
    st.markdown("**OPTIMIZATION SETTINGS**")

    population_size = st.number_input(
        "Population size",
        min_value=10,
        max_value=300,
        value=50,
        step=10,
    )

    generations = st.number_input(
        "Generations",
        min_value=10,
        max_value=1000,
        value=100,
        step=10,
    )

    crossover_rate = st.slider(
        "Crossover rate",
        min_value=0.0,
        max_value=1.0,
        value=0.90,
        step=0.05,
    )

    mutation_rate = st.slider(
        "Mutation rate",
        min_value=0.0,
        max_value=1.0,
        value=0.20,
        step=0.05,
    )

    st.caption(
        "For a first run, try population 50 and 100 generations."
    )


# ============================================================
# 11. HEADER AND DATASET SUMMARY
# ============================================================

instance = st.session_state.instance

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">
            DECISION SUPPORT · COMBINATORIAL OPTIMIZATION
        </div>

        <div class="hero-title">
            Machine-Learning-Assisted Evolutionary VRP Platform
        </div>

        <p class="hero-copy">
            Explore CVRPLIB benchmark instances, optimize
            capacitated vehicle routes, and compare conventional
            evolutionary search with an ML-assisted strategy.
        </p>

        <span class="hero-tag">CVRPLIB benchmarks</span>
        <span class="hero-tag">Evolutionary search</span>
        <span class="hero-tag">ML-guided operators</span>
        <span class="hero-tag">Route analytics</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if instance:
    customer_count = len(instance["coordinates"]) - 1

    total_demand = sum(
        float(instance["demands"].get(node, 0))
        for node in instance["coordinates"]
        if node != instance["depot"]
    )

    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (
            col1,
            "ACTIVE BENCHMARK",
            st.session_state.filename,
            "Loaded routing instance",
        ),
        (
            col2,
            "CUSTOMERS",
            f"{customer_count}",
            "Excluding the depot",
        ),
        (
            col3,
            "VEHICLE CAPACITY",
            f"{instance['capacity']}",
            "Capacity constraint",
        ),
        (
            col4,
            "TOTAL DEMAND",
            f"{total_demand:g}",
            "Across all customers",
        ),
    ]

    for column, label, value, note in cards:
        with column:
            st.markdown(
                f"""
                <div class="kpi">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-note">{note}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

else:
    st.warning(
        "The default dataset could not be loaded. "
        "Upload a CVRPLIB .vrp file from the sidebar."
    )

    if hasattr(st.session_state, "default_load_error"):
        st.caption(
            "Dataset loading details: "
            + st.session_state.default_load_error
        )


# ============================================================
# 12. OVERVIEW PAGE
# ============================================================

if page == "Overview":
    st.markdown(
        '<div class="section-title">Project overview</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 0.85])

    with left:
        st.markdown(
            """
            <div class="panel">
                <b>What this platform does</b>
                <br><br>
                Loads capacitated vehicle-routing problems,
                runs evolutionary optimization, and presents
                route-level and algorithm-level results.

                <br><br>
                <b>Research focus</b>
                <br>
                Use machine-learning guidance to adapt search
                or operator decisions during evolutionary
                optimization, then compare against a conventional
                baseline.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="panel">
                <b>Evaluation checklist</b>
                <br><br>
                ✓ Customer coverage and route feasibility
                <br>
                ✓ Total distance and vehicles used
                <br>
                ✓ Runtime per method
                <br>
                ✓ Convergence history, when available
                <br>
                ✓ Comparable optimization settings
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-title">Quick start</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "1. Confirm your dataset. "
        "2. Open Optimize and select a method. "
        "3. Run the algorithm. "
        "4. Review the route map and metrics under Results & Analytics."
    )

    if st.session_state.results:
        st.markdown(
            '<div class="section-title">Latest results</div>',
            unsafe_allow_html=True,
        )

        rows = []

        for label, result in st.session_state.results.items():
            rows.append({
                "Method": label,
                "Distance": result.get("best_distance"),
                "Vehicles": result.get("vehicles_used"),
                "Feasible": result.get("feasible"),
                "Runtime (s)": round(
                    result.get("runtime", 0), 3
                ),
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# 13. OPTIMIZATION PAGE
# ============================================================

elif page == "Optimize":
    st.markdown(
        '<div class="section-title">Optimization workspace</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="section-note">'
        "Use the same dataset and settings for a fairer comparison."
        "</p>",
        unsafe_allow_html=True,
    )

    method = st.selectbox(
        "Select optimization method",
        [
            "Run both and compare",
            "Conventional evolutionary algorithm",
            "ML-assisted evolutionary algorithm",
        ],
    )

    if not instance:
        st.info("Load a dataset first from the sidebar.")

    else:
        st.markdown(
            f"**Dataset:** `{st.session_state.filename}` · "
            f"{len(instance['coordinates']) - 1} customers"
        )

        st.markdown(
            f"**Settings:** population {population_size}, "
            f"generations {generations}, "
            f"crossover {crossover_rate:.2f}, "
            f"mutation {mutation_rate:.2f}"
        )

        if st.button(
            "▶ Run optimization",
            type="primary",
            use_container_width=True,
        ):
            new_results = {}
            errors = {}
            methods_to_run = []

            if method in (
                "Run both and compare",
                "Conventional evolutionary algorithm",
            ):
                methods_to_run.append(
                    ("Conventional EA", "baseline")
                )

            if method in (
                "Run both and compare",
                "ML-assisted evolutionary algorithm",
            ):
                methods_to_run.append(
                    ("ML-Assisted EA", "ml")
                )

            progress = st.progress(
                0,
                text="Preparing optimization...",
            )

            for index, (label, kind) in enumerate(
                methods_to_run,
                start=1,
            ):
                try:
                    progress.progress(
                        (index - 1) / len(methods_to_run),
                        text=f"Running {label}...",
                    )

                    # The baseline import happens only here,
                    # not during dashboard startup.
                    if kind == "baseline":
                        algorithm_class = get_baseline_class()
                    else:
                        algorithm_class = MLEvolutionaryCVRP

                    new_results[label] = run_algorithm(
                        algorithm_class,
                        label,
                        instance,
                        population_size,
                        generations,
                        crossover_rate,
                        mutation_rate,
                    )

                except Exception:
                    errors[label] = traceback.format_exc()

            progress.progress(
                1.0,
                text="Optimization attempt finished.",
            )

            st.session_state.results = new_results
            st.session_state.run_errors = errors

            if new_results:
                st.success(
                    "At least one optimization run completed."
                )

            if errors:
                st.warning(
                    "One or more methods failed. "
                    "Technical details are shown below."
                )

                for label, error in errors.items():
                    with st.expander(
                        f"Technical error — {label}",
                        expanded=True,
                    ):
                        st.code(error)

        # Display any errors retained from the latest attempt.
        for label, error in st.session_state.run_errors.items():
            with st.expander(f"Run issue — {label}"):
                st.code(error)


# ============================================================
# 14. RESULTS AND ANALYTICS
# ============================================================

elif page == "Results & Analytics":
    st.markdown(
        '<div class="section-title">Results & analytics</div>',
        unsafe_allow_html=True,
    )

    results = st.session_state.results

    if not results:
        st.info(
            "No results yet. Open Optimize and run an algorithm first."
        )

    else:
        summary_rows = []

        for label, result in results.items():
            summary_rows.append({
                "Method": label,
                "Total distance": round(
                    result.get("best_distance", float("nan")),
                    3,
                ),
                "Vehicles": result.get(
                    "vehicles_used",
                    len(result.get("best_routes", [])),
                ),
                "Feasible": (
                    "Yes"
                    if result.get("feasible")
                    else "No / unverified"
                ),
                "Runtime (s)": round(
                    result.get("runtime", 0), 3
                ),
            })

        best = min(
            results.items(),
            key=lambda item: item[1].get(
                "best_distance",
                float("inf"),
            ),
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Best distance",
            f"{best[1].get('best_distance', float('nan')):,.2f}",
        )

        col2.metric(
            "Best method by distance",
            best[0],
        )

        col3.metric(
            "Methods with results",
            str(len(results)),
        )

        st.dataframe(
            pd.DataFrame(summary_rows),
            use_container_width=True,
            hide_index=True,
        )

        tabs = st.tabs([
            "Route visualization",
            "Convergence",
            "Route details",
            "Export",
        ])

        with tabs[0]:
            selected = st.selectbox(
                "Choose a method",
                list(results.keys()),
            )

            st.plotly_chart(
                make_route_figure(
                    instance,
                    results[selected],
                ),
                use_container_width=True,
            )

            st.caption(
                "The map uses customer coordinates. Distance values "
                "may differ from CVRPLIB's published optimum when "
                "distance-rounding conventions differ."
            )

        with tabs[1]:
            figure = make_convergence_figure(results)

            if figure.data:
                st.plotly_chart(
                    figure,
                    use_container_width=True,
                )
            else:
                st.info(
                    "No numeric convergence history was returned "
                    "by the selected algorithms."
                )

        with tabs[2]:
            for label, result in results.items():
                st.markdown(
                    f"**{label}** — "
                    f"{'FEASIBLE' if result.get('feasible') else 'CHECK'}"
                )

                st.caption(
                    result.get("feasibility_note", "")
                )

                details = []

                for index, route in enumerate(
                    result.get("best_routes", []),
                    start=1,
                ):
                    demand = sum(
                        float(instance["demands"].get(node, 0))
                        for node in route
                    )

                    details.append({
                        "Vehicle": index,
                        "Customer sequence": " → ".join(
                            map(str, route)
                        ),
                        "Customer count": len(route),
                        "Demand served": demand,
                        "Approx. route distance": round(
                            route_distance(instance, route),
                            3,
                        ),
                    })

                if details:
                    st.dataframe(
                        pd.DataFrame(details),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info(
                        "This method returned no route-level details."
                    )

        with tabs[3]:
            csv_data = pd.DataFrame(
                summary_rows
            ).to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download summary CSV",
                data=csv_data,
                file_name="vrp_results_summary.csv",
                mime="text/csv",
            )

            json_data = pd.DataFrame(
                summary_rows
            ).to_json(
                orient="records",
                indent=2,
            )

            st.download_button(
                "Download summary JSON",
                data=json_data,
                file_name="vrp_results_summary.json",
                mime="application/json",
            )


# ============================================================
# 15. DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":
    st.markdown(
        '<div class="section-title">Dataset explorer</div>',
        unsafe_allow_html=True,
    )

    if not instance:
        st.info("Load a CVRPLIB dataset first.")

    else:
        st.write(
            f"**File:** {st.session_state.filename} | "
            f"**Depot:** {instance['depot']} | "
            f"**Capacity:** {instance['capacity']}"
        )

        table_rows = []

        for node, (x, y) in instance["coordinates"].items():
            table_rows.append({
                "Node ID": node,
                "Type": (
                    "Depot"
                    if node == instance["depot"]
                    else "Customer"
                ),
                "X coordinate": x,
                "Y coordinate": y,
                "Demand": instance["demands"].get(node, 0),
            })

        st.dataframe(
            pd.DataFrame(table_rows).sort_values("Node ID"),
            use_container_width=True,
            hide_index=True,
        )

        depot = instance["depot"]
        customers = [
            node
            for node in instance["coordinates"]
            if node != depot
        ]

        figure = go.Figure()

        figure.add_trace(
            go.Scatter(
                x=[
                    instance["coordinates"][node][0]
                    for node in customers
                ],
                y=[
                    instance["coordinates"][node][1]
                    for node in customers
                ],
                mode="markers+text",
                text=[str(node) for node in customers],
                textposition="top center",
                marker=dict(size=9, color="#3568e8"),
                name="Customers",
            )
        )

        figure.add_trace(
            go.Scatter(
                x=[instance["coordinates"][depot][0]],
                y=[instance["coordinates"][depot][1]],
                mode="markers+text",
                text=["Depot"],
                marker=dict(
                    size=16,
                    color="#e04f5f",
                    symbol="star",
                ),
                name="Depot",
            )
        )

        figure.update_layout(
            height=430,
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="X coordinate",
            yaxis_title="Y coordinate",
            yaxis=dict(
                scaleanchor="x",
                scaleratio=1,
            ),
            margin=dict(l=10, r=10, t=15, b=10),
        )

        st.plotly_chart(
            figure,
            use_container_width=True,
        )


# ============================================================
# 16. METHODOLOGY
# ============================================================

elif page == "Methodology":
    st.markdown(
        '<div class="section-title">Methodology & evaluation</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)

    with left:
        st.markdown(
            """
            <div class="panel">
                <b>1 · Problem representation</b>
                <br><br>
                A CVRP instance contains a depot, customer
                coordinates, customer demands, and a maximum
                vehicle capacity.

                <br><br>
                <b>2 · Evolutionary search</b>
                <br><br>
                Candidate solutions are improved over generations
                using evolutionary operators and feasibility checks.

                <br><br>
                <b>3 · ML-assisted strategy</b>
                <br><br>
                The ML controller is intended to help guide
                optimization choices during the search process.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="panel">
                <b>Evaluation metrics</b>
                <br><br>
                • Total route distance
                <br>
                • Customer coverage and capacity feasibility
                <br>
                • Number of vehicles used
                <br>
                • Runtime
                <br>
                • Convergence history when available
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.warning(
        "For research conclusions, repeat experiments on multiple "
        "CVRPLIB instances and report averages and variation. "
        "Do not draw conclusions from a single run alone."
    )


# ============================================================
# 17. FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "ML-VRP Platform · Academic research prototype · "
    "Verify route feasibility and benchmark distance conventions "
    "before reporting results."
)