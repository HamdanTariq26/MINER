#   Copyright 2026 Hamdan Tariq, Nawal Fatima, Toaseen Arif
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

# Imports
from ._supervised import load_partition, resolve_parameters

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.multiclass import unique_labels

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Available Classifiers
CLASSIFIERS = {
    "decision_tree": {
        "estimator": DecisionTreeClassifier,
        "parameters": {
            "max_depth": {"default": None, "minimum": 1},
            "min_samples_leaf": {"default": 1, "minimum": 1},
            "criterion": {
                "default": "gini",
                "choices": ("gini", "entropy", "log_loss"),
            },
        },
    },
    "random_forest": {
        "estimator": RandomForestClassifier,
        "parameters": {
            "n_estimators": {"default": 100, "minimum": 1},
            "max_depth": {"default": None, "minimum": 1},
            "min_samples_leaf": {"default": 1, "minimum": 1},
            "class_weight": {
                "default": None,
                "choices": (None, "balanced", "balanced_subsample"),
            },
        },
    },
        "svm": {
        "estimator": LinearSVC,
        "parameters": {
            "C": {"default": 1.0, "exclusive_minimum": 0.0},
            "tol": {"default": 1e-4, "exclusive_minimum": 0.0},
            "max_iter": {"default": 2000, "minimum": 1},
            "class_weight": {
                "default": None,
                "choices": (None, "balanced"),
            },
        },
    },
    "logistic_regression": {
        "estimator": LogisticRegression,
        "parameters": {
            "C": {"default": 1.0, "exclusive_minimum": 0.0},
            "tol": {"default": 1e-4, "exclusive_minimum": 0.0},
            "max_iter": {"default": 1000, "minimum": 1},
            "class_weight": {
                "default": None,
                "choices": (None, "balanced"),
            },
        },
    },
}

# Makes classification report
def _classification_report(actual, predicted):
    labels = unique_labels(actual, predicted)
    # Temporary keys keep sklearn's aggregate names separate from real labels.
    keys = [f"class_{index}" for index in range(len(labels))]
    report = classification_report(
        actual, predicted, labels=labels, target_names=keys,
        output_dict=True, zero_division=0,
    )
    per_class = {str(label): report.pop(key) for label, key in zip(labels, keys)}
    return {"per_class": per_class, "summary": report}

def classification_scores(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
    }


# Training module
def train_classifier(
    storage_dir,
    dataset_id,
    split_id,
    preprocessor_id,
    *,
    model,
    hyperparameters=None,
    seed=42,
):
    if model not in CLASSIFIERS:
        raise ValueError(f"Choose a classifier from {sorted(CLASSIFIERS)}")

    definition = CLASSIFIERS[model]
    parameters = resolve_parameters(
        definition["parameters"],
        {} if hyperparameters is None else hyperparameters,
    )
    estimator = definition["estimator"](**parameters, random_state=seed)

    source = (storage_dir, dataset_id, split_id, preprocessor_id)
    x_train, y_train = load_partition(*source, "train")
    if y_train.nunique() < 2:
        raise ValueError("Classification requires at least two training classes.")

    majority_class = y_train.value_counts().idxmax()
    estimator.fit(x_train, y_train)

    x_validation, y_validation = load_partition(*source, "validation")
    predictions = estimator.predict(x_validation)
    baseline_predictions = [majority_class] * len(y_validation)

    result = {
        "model": model,
        "hyperparameters": parameters,
        "seed": seed,
        "training_rows": len(y_train),
        "validation_rows": len(y_validation),
        "training_metrics": classification_scores(y_train, estimator.predict(x_train)),
        "training_baseline": classification_scores(y_train, [majority_class] * len(y_train)),
        "baseline_prediction": majority_class.item() if hasattr(majority_class, "item") else majority_class,
        "metrics": {
            **classification_scores(y_validation, predictions),
            "classification_report": _classification_report(y_validation, predictions),
        },
        "baseline": classification_scores(y_validation, baseline_predictions),
    }
    return estimator, result
