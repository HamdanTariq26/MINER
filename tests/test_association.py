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
import pandas as pd
import pytest

from src.algorithms import association


@pytest.fixture
def run_association(monkeypatch, tmp_path):
    frame = pd.DataFrame({
        "invoice": [1, 1, 1, 2, 2, 3, 4],
        "item": ["milk", "bread", "milk", "milk", "bread", "milk", "eggs"],
    })

    def iter_batches(storage_dir, dataset_id):
        yield frame.iloc[:2]
        yield frame.iloc[2:]

    monkeypatch.setattr(association, "iter_dataset", iter_batches)

    def run(model, **parameters):
        return association.mine_association_rules(
            tmp_path, "dataset",
            transaction_column="invoice",
            item_column="item",
            model=model,
            hyperparameters=parameters,
        )

    return run


def test_apriori_and_fp_growth_agree(run_association):
    apriori = run_association("apriori", min_support=0.5, min_confidence=0.6)
    fp_growth = run_association("fp_growth", min_support=0.5, min_confidence=0.6)

    assert apriori["transactions"] == fp_growth["transactions"] == 4
    assert apriori["unique_items"] == fp_growth["unique_items"] == 3
    assert apriori["itemsets"] == fp_growth["itemsets"]
    assert apriori["rules"] == fp_growth["rules"]

    rules = {
        (tuple(rule["antecedents"]), tuple(rule["consequents"])): rule
        for rule in apriori["rules"]
    }
    assert len(rules) == 2
    milk_to_bread = rules[("milk",), ("bread",)]
    assert milk_to_bread["support"] == pytest.approx(0.5)
    assert milk_to_bread["confidence"] == pytest.approx(2 / 3)
    assert milk_to_bread["lift"] == pytest.approx(4 / 3)


@pytest.mark.parametrize("model", ["apriori", "fp_growth"])
@pytest.mark.parametrize("support", [0.75, 1.0])
def test_no_rules_when_no_frequent_pairs(run_association, model, support):
    result = run_association(model, min_support=support)
    expected = [{"items": ["milk"], "support": 0.75}] if support == 0.75 else []

    assert result["itemsets"] == expected
    assert result["rules"] == []


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"min_support": 0}, "min_support"),
        ({"min_confidence": 1.1}, "min_confidence"),
        ({"max_len": 0}, "max_len"),
    ],
)
def test_rejects_invalid_parameters(run_association, parameters, message):
    with pytest.raises(ValueError, match=message):
        run_association("apriori", **parameters)