import random

import numpy as np
from sklearn.ensemble import RandomForestClassifier


class OperatorController:
    """
    Improved ML-assisted adaptive operator controller.

    The controller combines:

    1. Random Forest prediction
    2. Historical operator success rate
    3. Exploration
    4. Instance characteristics
    5. Search progress

    Operators:
        - crossover
        - mutation
    """

    def __init__(
        self,
        exploration_rate=0.15,
        min_training_samples=20,
        retrain_interval=50,
    ):

        self.exploration_rate = exploration_rate
        self.min_training_samples = min_training_samples
        self.retrain_interval = retrain_interval

        self.operator_names = [
            "crossover",
            "mutation",
        ]

        self.operator_to_id = {
            "crossover": 0,
            "mutation": 1,
        }

        # ----------------------------------------------------
        # Training data
        # ----------------------------------------------------

        self.training_features = []
        self.training_labels = []

        # ----------------------------------------------------
        # Operator statistics
        # ----------------------------------------------------

        self.statistics = {
            "crossover": {
                "trials": 0,
                "improvements": 0,
                "total_reward": 0.0,
            },
            "mutation": {
                "trials": 0,
                "improvements": 0,
                "total_reward": 0.0,
            },
        }

        # ----------------------------------------------------
        # Random Forest
        # ----------------------------------------------------

        self.model = RandomForestClassifier(
            n_estimators=8,
            max_depth=5,
            min_samples_leaf=3,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )

        self.model_trained = False

        self.last_training_size = 0

        # Instance characteristics
        self.instance_features = []

    # ========================================================
    # INSTANCE FEATURES
    # ========================================================

    def set_instance_features(
        self,
        num_customers,
        average_demand,
        maximum_demand,
        demand_std,
        capacity,
        average_depot_distance,
        coordinate_spread,
    ):

        self.instance_features = [
            float(num_customers),
            float(average_demand),
            float(maximum_demand),
            float(demand_std),
            float(capacity),
            float(average_depot_distance),
            float(coordinate_spread),
        ]

    # ========================================================
    # FEATURE CREATION
    # ========================================================

    def create_features(
        self,
        operator,
        generation,
        total_generations,
        current_distance,
        recent_improvement,
    ):

        if total_generations > 0:
            progress = (
                generation / total_generations
            )
        else:
            progress = 0.0

        operator_id = self.operator_to_id[
            operator
        ]

        search_features = [
            float(operator_id),
            float(progress),
            float(current_distance),
            float(recent_improvement),
        ]

        return (
            self.instance_features
            + search_features
        )

    # ========================================================
    # TRAIN MODEL
    # ========================================================

    def train_model(self):

        if (
            len(self.training_features)
            < self.min_training_samples
        ):
            return

        X = np.array(
            self.training_features
        )

        y = np.array(
            self.training_labels
        )

        # Random Forest needs both classes.
        if len(np.unique(y)) < 2:
            return

        self.model.fit(X, y)

        self.model_trained = True

        self.last_training_size = (
            len(self.training_features)
        )

    # ========================================================
    # HISTORICAL SUCCESS RATE
    # ========================================================

    def get_success_rate(self, operator):

        stats = self.statistics[operator]

        trials = stats["trials"]

        if trials == 0:
            return 0.5

        return (
            stats["improvements"]
            / trials
        )

    # ========================================================
    # OPERATOR SCORE
    # ========================================================

    def calculate_operator_score(
        self,
        operator,
        generation,
        total_generations,
        current_distance,
        recent_improvement,
    ):

        # ----------------------------------------------------
        # Historical performance
        # ----------------------------------------------------

        historical_rate = (
            self.get_success_rate(
                operator
            )
        )

        # ----------------------------------------------------
        # ML prediction
        # ----------------------------------------------------

        ml_probability = 0.5

        if (
            self.model_trained
            and len(self.instance_features) > 0
        ):

            features = self.create_features(
                operator=operator,
                generation=generation,
                total_generations=total_generations,
                current_distance=current_distance,
                recent_improvement=recent_improvement,
            )

            probability = (
                self.model.predict_proba(
                    [features]
                )
            )

            classes = list(
                self.model.classes_
            )

            if 1 in classes:

                success_index = (
                    classes.index(1)
                )

                ml_probability = float(
                    probability[0][
                        success_index
                    ]
                )

        # ----------------------------------------------------
        # Combined adaptive score
        # ----------------------------------------------------

        score = (
            0.65 * ml_probability
            +
            0.35 * historical_rate
        )

        return score

    # ========================================================
    # SELECT OPERATOR
    # ========================================================

    def select_operator(
        self,
        generation,
        total_generations,
        current_distance,
        recent_improvement,
    ):

        # ----------------------------------------------------
        # Force early exploration
        # ----------------------------------------------------

        for operator in self.operator_names:

            if (
                self.statistics[operator][
                    "trials"
                ] < 5
            ):
                return operator

        # ----------------------------------------------------
        # Random exploration
        # ----------------------------------------------------

        if (
            random.random()
            < self.exploration_rate
        ):

            return random.choice(
                self.operator_names
            )

        # ----------------------------------------------------
        # Adaptive selection
        # ----------------------------------------------------

        scores = {}

        for operator in self.operator_names:

            scores[operator] = (
                self.calculate_operator_score(
                    operator=operator,
                    generation=generation,
                    total_generations=total_generations,
                    current_distance=current_distance,
                    recent_improvement=recent_improvement,
                )
            )

        return max(
            scores,
            key=scores.get,
        )

    # ========================================================
    # UPDATE CONTROLLER
    # ========================================================

    def update(
        self,
        operator,
        reward,
        generation,
        total_generations,
        current_distance,
        recent_improvement,
    ):

        # ----------------------------------------------------
        # Statistics
        # ----------------------------------------------------

        self.statistics[operator][
            "trials"
        ] += 1

        self.statistics[operator][
            "total_reward"
        ] += reward

        if reward > 0:

            self.statistics[operator][
                "improvements"
            ] += 1

        # ----------------------------------------------------
        # Training sample
        # ----------------------------------------------------

        features = self.create_features(
            operator=operator,
            generation=generation,
            total_generations=total_generations,
            current_distance=current_distance,
            recent_improvement=recent_improvement,
        )

        label = (
            1
            if reward > 0
            else 0
        )

        self.training_features.append(
            features
        )

        self.training_labels.append(
            label
        )

        # ----------------------------------------------------
        # Retraining
        # ----------------------------------------------------

        samples_since_training = (
            len(self.training_features)
            - self.last_training_size
        )

        if (
            len(self.training_features)
            >= self.min_training_samples
            and samples_since_training
            >= self.retrain_interval
        ):

            self.train_model()

    # ========================================================
    # STATISTICS
    # ========================================================

    def get_statistics(self):

        statistics = {}

        for operator, stats in (
            self.statistics.items()
        ):

            trials = stats["trials"]

            if trials > 0:

                average_reward = (
                    stats["total_reward"]
                    / trials
                )

            else:

                average_reward = 0.0

            success_rate = (
                stats["improvements"]
                / trials
                if trials > 0
                else 0.0
            )

            statistics[operator] = {

                "trials": trials,

                "improvements":
                    stats["improvements"],

                "average_reward":
                    average_reward,

                "success_rate":
                    success_rate,
            }

        return statistics

    # ========================================================
    # MODEL STATUS
    # ========================================================

    def is_model_trained(self):

        return self.model_trained

    # ========================================================
    # TRAINING SAMPLE COUNT
    # ========================================================

    def get_training_samples(self):

        return len(
            self.training_features
        )