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

import pytest

from src.algorithms.association import mine_association_rules
from src.algorithms.classification import train_classifier
from src.algorithms.clustering import cluster_dataset
from src.algorithms.regression import train_regressor


@pytest.mark.parametrize("tool, extra, options", [
    (train_classifier, ("split", "plan"), {"model": "decision_tree"}),
    (train_regressor, ("split", "plan"), {"model": "ridge"}),
    (cluster_dataset, (), {"model": "kmeans", "features": ["x"]}),
    (mine_association_rules, (), {
        "model": "apriori", "transaction_column": "basket", "item_column": "item",
    }),
])
def test_hyperparameters_must_be_a_mapping(tmp_path, tool, extra, options):
    with pytest.raises(ValueError, match="hyperparameters must be a mapping"):
        tool(tmp_path, "dataset", *extra, hyperparameters=[], **options)
