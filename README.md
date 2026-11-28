# Machine-Learning-Assisted Evolutionary Vehicle-Routing Algorithm Design Platform

## 1. Project Overview

The Machine-Learning-Assisted Evolutionary Vehicle-Routing Algorithm Design Platform is a Python-based system for solving the Capacitated Vehicle Routing Problem (CVRP).

The platform uses a Genetic Algorithm (GA) as its optimization engine and integrates machine-learning-assisted operator selection to support the evolutionary search process.

It also provides a conventional evolutionary algorithm for comparison and a Streamlit interface for running experiments and examining results.

## 2. Problem Statement

Traditional evolutionary algorithms commonly use predefined search operators and fixed parameters. Their performance can vary across routing instances, and selecting effective operators throughout the search can be challenging.

This project explores whether machine-learning-assisted operator selection can improve the efficiency and solution quality of evolutionary routing algorithms.

## 3. Project Objectives

- Implement a conventional evolutionary algorithm for CVRP.
- Develop an ML-assisted evolutionary optimization approach.
- Generate vehicle routes that respect customer demands and vehicle capacity.
- Compare both approaches using solution distance, runtime, and feasibility.
- Provide a web interface for executing and inspecting experiments.
- Evaluate performance across repeated runs and routing instances.

## 4. Technologies Used

- Python
- NumPy
- Scikit-learn or other machine-learning components used by the controller
- Streamlit
- CVRPLIB benchmark instances
- Matplotlib or other visualization libraries used by the application

## 5. System Architecture

The platform follows this general workflow:

1. Load a CVRP benchmark instance.
2. Parse customer coordinates, demands, depot information, and vehicle capacity.
3. Generate candidate customer sequences.
4. Decode sequences into vehicle routes.
5. Evaluate route distance and feasibility.
6. Apply genetic operators such as crossover and mutation.
7. Use the ML controller to assist operator selection.
8. Compare the ML-assisted algorithm with the conventional baseline.
9. Display the results through the Streamlit application.

## 6. Dataset

The project uses benchmark instances from CVRPLIB.

The current development instance is:

- Instance: A-n32-k5
- Problem type: Capacitated Vehicle Routing Problem
- Dimension: 32 nodes, including the depot
- Vehicles specified by the benchmark: 5
- Vehicle capacity: 100

Benchmark results must be compared using the same distance calculation and rounding convention as the reference instance.

Dataset source: http://vrp.galgos.inf.puc-rio.br/

## 7. Algorithms

### Conventional Evolutionary Algorithm

The baseline approach uses a population of candidate customer sequences and evolves them through selection, crossover, and mutation.

### ML-Assisted Evolutionary Algorithm

The ML-assisted approach integrates an operator controller into the evolutionary search. The controller uses instance characteristics and search information to assist operator selection.

### Evaluation Metrics

- Best solution distance
- Average solution distance across repeated runs
- Runtime
- Feasibility rate
- Vehicle capacity compliance

## 8. Installation and Execution

### Prerequisites

- Python 3.10 or a compatible Python version
- pip
- A Windows terminal or VS Code terminal

### Create and activate a virtual environment

```bash
python -m venv venv
```

Windows Command Prompt:

```bat
venv\Scripts\activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the experiment

```bash
python test_comparison.py
```

### Launch the web application

```bash
python -m streamlit run app.py
```

## 9. Project Structure

```text
ML-VRP-Platform/
├── algorithms/
│   ├── evolutionary.py
│   └── baseline_evolutionary.py
├── data/
│   └── A-n32-k5.vrp
├── ml/
│   └── operator_controller.py
├── utils/
│   ├── cvrplib_parser.py
│   ├── route_utils.py
│   └── test_parser.py
├── app.py
├── test_comparison.py
├── test_repeated.py
├── requirements.txt
└── README.md
```

This structure describes the intended main files; update it if the actual repository differs.

## 10. Experimental Results

Record results from completed, repeatable experiments here.

| Metric | Conventional EA | ML-Assisted EA |
|---|---:|---:|
| Best distance | To be recorded | To be recorded |
| Average distance | To be recorded | To be recorded |
| Average runtime | To be recorded | To be recorded |
| Feasibility rate | To be recorded | To be recorded |

Results depend on random initialization, algorithm parameters, and the selected benchmark instance. Conclusions should be based on repeated runs rather than a single experiment.

## 11. Limitations

- Performance may vary across different CVRP instances.
- The quality of ML-assisted decisions depends on the controller and its available search information.
- Results from one benchmark instance do not establish generalization to unseen instances.
- Benchmark comparisons require consistent distance calculations and evaluation settings.

## 12. Future Enhancements

- Evaluate additional CVRPLIB instances.
- Add vehicle-routing variants such as time-window constraints.
- Improve ML-assisted operator selection and parameter adaptation.
- Add route visualization and detailed analytics.
- Evaluate transfer performance on unseen routing instances.
- Report statistical comparisons across repeated experiments.

## 13. Project Status

This project is under development. Algorithm execution and the Streamlit interface have been tested locally. Further validation is required before making claims about improvements in solution quality or generalization.

## 14. License

Add an appropriate open-source license before distributing the project publicly.
"# ML-VRP-Platform" 
"# ML-VRP-Platform" 
"# cp-project" 
"# cp-project" 
