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
