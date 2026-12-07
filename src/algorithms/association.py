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
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from src.data_mining.loader import iter_dataset
from ._supervised import resolve_parameters


ASSOCIATION_MODELS = {
    "apriori": apriori,
    "fp_growth": fpgrowth,
}

ASSOCIATION_PARAMETERS = {
    "min_support": {"default": 0.02, "exclusive_minimum": 0.0},
    "min_confidence": {"default": 0.3, "exclusive_minimum": 0.0},
    "max_len": {"default": 3, "minimum": 1},
}


def _load_baskets(storage_dir, dataset_id, transaction_column, item_column):
    baskets = {}
    columns = [transaction_column, item_column]

    for batch in iter_dataset(storage_dir, dataset_id):
        missing = [column for column in columns if column not in batch.columns]
        if missing:
            raise ValueError(f"Unknown association columns: {missing}")

        for transaction, item in batch[columns].itertuples(index=False, name=None):
            if pd.isna(transaction) or pd.isna(item):
                raise ValueError("Transaction IDs and items must be present.")

            transaction = str(transaction).strip()
            item = str(item).strip()
            if not transaction or not item:
                raise ValueError("Transaction IDs and items must be nonempty.")

            baskets.setdefault(transaction, set()).add(item)

    if not baskets:
        raise ValueError("The dataset has no transactions.")

    return list(baskets.values())


def mine_association_rules(
    storage_dir,
    dataset_id,
    *,
    transaction_column,
    item_column,
    model,
    hyperparameters=None,
):
    if model not in ASSOCIATION_MODELS:
        raise ValueError(f"Choose an association model from {sorted(ASSOCIATION_MODELS)}")
    if transaction_column == item_column:
        raise ValueError("Choose distinct transaction and item columns.")

    supplied = {} if hyperparameters is None else hyperparameters
    parameters = resolve_parameters(ASSOCIATION_PARAMETERS, supplied)

    for name in ("min_support", "min_confidence"):
        if parameters[name] > 1:
            raise ValueError(f"{name} must be at most 1.")

    baskets = _load_baskets(storage_dir, dataset_id, transaction_column, item_column)
    encoder = TransactionEncoder().fit(baskets)
    matrix = encoder.transform(baskets, sparse=True)
    transactions = pd.DataFrame.sparse.from_spmatrix(matrix, columns=encoder.columns_)

    frequent = ASSOCIATION_MODELS[model](
        transactions,
        min_support=parameters["min_support"],
        max_len=parameters["max_len"],
        use_colnames=True,
    )

    itemsets = [
        {"items": sorted(items), "support": float(support)}
        for support, items in frequent[["support", "itemsets"]].itertuples(
            index=False, name=None
        )
    ]
    itemsets.sort(key=lambda row: (-row["support"], row["items"]))

    rules = []
    if frequent["itemsets"].map(len).gt(1).any():
        generated = association_rules(
            frequent,
            num_itemsets=len(baskets),
            metric="confidence",
            min_threshold=parameters["min_confidence"],
        )
        fields = ["antecedents", "consequents", "support", "confidence", "lift"]
        for left, right, support, confidence, lift in generated[fields].itertuples(
            index=False, name=None
        ):
            rules.append({
                "antecedents": sorted(left),
                "consequents": sorted(right),
                "support": float(support),
                "confidence": float(confidence),
                "lift": float(lift),
            })

    rules.sort(key=lambda row: (
        -row["lift"], -row["confidence"], -row["support"],
        row["antecedents"], row["consequents"],
    ))

    return {
        "model": model,
        "hyperparameters": parameters,
        "transactions": len(baskets),
        "unique_items": len(encoder.columns_),
        "itemsets": itemsets,
        "rules": rules,
    }