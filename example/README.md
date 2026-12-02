# MINER examples

Run these examples from the MINER repository root. For each example, MINER profiles the CSV, asks the reasoning model which tools to run, and saves the selected report and evidence in the printed run directory under `miner_runs`.

| Dataset | User prompt | What to expect |
| --- | --- | --- |
| [Poker Hand](../data/poker_hand_1m.csv) | [Classify poker hands](01-poker-classification.txt) | Decision tree and random forest on the same stratified split. Compare the majority-class baseline, accuracy, balanced accuracy, and rare-class recall. |
| [NYC Yellow Taxi](../data/nyc_yellow_taxi_1m.csv) | [Estimate taxi fares](02-taxi-fare-regression.txt) | Compare linear regression and random forest on shared validation rows, evaluate the winner on held-out test rows, and return hourly trip counts and average fares. |
| [Online Retail II](../data/online_retail_ii_1m.csv) | [Find basket rules](03-retail-basket-rules.txt) | FP-Growth and Apriori on the same invoices. Compare the resulting rules and explain support, confidence, and lift. |

## Run with local Ollama

```powershell
$goal = Get-Content -Raw -Encoding utf8 .\example\01-poker-classification.txt
.\.venv\Scripts\python.exe .\run_miner_cli.py .\data\poker_hand_1m.csv --goal $goal

$goal = Get-Content -Raw -Encoding utf8 .\example\02-taxi-fare-regression.txt
.\.venv\Scripts\python.exe .\run_miner_cli.py .\data\nyc_yellow_taxi_1m.csv --goal $goal

$goal = Get-Content -Raw -Encoding utf8 .\example\03-retail-basket-rules.txt
.\.venv\Scripts\python.exe .\run_miner_cli.py .\data\online_retail_ii_1m.csv --goal $goal
```

Use `--model` to select another installed Ollama model. Each of the three CSVs above includes a header and exactly 1,000,000 data records. The saved JSON includes `attempt_history` and the selected `report` and `final_result`.

## Run with an OpenAI-compatible provider

Use the provider's Chat Completions base URL and exact model ID. This example uses OpenAI's base URL. Replace both values for another provider.

```powershell
$goal = Get-Content -Raw -Encoding utf8 .\example\02-taxi-fare-regression.txt
.\.venv\Scripts\python.exe .\run_miner_cli.py .\data\nyc_yellow_taxi_1m.csv `
  --goal $goal --api-base-url https://api.openai.com/v1 --model YOUR_MODEL_ID
```

MINER reads `MINER_API_KEY` or prompts for the key without echoing it. Press Enter if your endpoint requires no key. Add `--api-json-mode` if the selected model supports JSON mode. MINER reads the file and runs mining locally. The model endpoint receives the prompt and run state, which may include profile values and aggregate results.

If you have access to MarkhorGate, use `--gateway-url https://falcon.tail3fab37.ts.net` with `--model` set to a model ID available to your account. This mode uses `MINER_GATEWAY_API_KEY` or prompts for a MarkhorGate key.

## Data sources and preparation

- **Poker Hand.** Used all 1,000,000 rows of the original `poker-hand-testing.data` file and added a CSV header. The example creates its own training and validation split within this file. Cattral and Oppacher, UCI Machine Learning Repository, CC BY 4.0. [Dataset and data dictionary](https://archive.ics.uci.edu/dataset/158/poker+hand)
- **NYC Yellow Taxi.** Used the January 2024 TLC Yellow Taxi Parquet file. Kept January pickups with standard rate code 1, a recorded pickup zone, positive trip distances up to 100 miles, and positive metered fares up to USD 500. Selected 1,000,000 eligible records by sorting source row numbers on DuckDB 1.4.4's hash with the literal salt 42 and taking the first million. Kept pickup time as published, derived pickup hour and weekday (Monday = 0), and retained pickup zone, trip distance, and fare. Results apply to this filtered, single-month sample. [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page) · [Yellow taxi data dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf)
- **Online Retail II.** Read both workbook sheets from a [checksum-verified copy of the UCI workbook](https://github.com/DiogoRibeiro7/data/tree/main/datasets/online-retail-ii). Kept positive-price, positive-quantity lines with a numeric invoice number, a date, and a nonempty stock code. Excluded recognized administrative codes such as `POST`, `DOT`, and `BANK CHARGES`. Selected whole invoices in source order, skipping any invoice that would exceed the one-million-row limit. The CSV contains 38,334 invoices. Each item label combines its stock code and most frequent recorded description. Customer IDs were omitted. Daqing Chen, UCI Machine Learning Repository, CC BY 4.0. [Dataset and data dictionary](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

## Verified reference results

These figures come from running the Python mining tools with the prompt settings. Use them to check your run.

- **Poker Hand.** The decision tree reached 64.49% validation accuracy and 23.31% balanced accuracy. The forest reached 50.00% and 41.30%, respectively. The majority baseline reached 50.12% accuracy and 10.00% balanced accuracy. The forest recalled 95.5% of the 400 validation flushes, up from 14.75% for the tree. The validation split contained just one royal flush.
- **Poker Hand official test.** In a separate run of Toaseen's classification module, both models used a 90/10 split of the UCI training file for fitting and internal validation. On the separate million-row official test file, balanced accuracy was 10.00% for the majority baseline, 15.13% for the decision tree, and 19.75% for the random forest. The official test file includes 110 rows that match an ordered hand in the source training file and 9,491 matches when card order is ignored. [Test output image](01-poker-classification.png)
- **NYC Yellow Taxi.** Validation MAE fell from $7.94 for the mean-fare baseline to $2.13 for linear regression and $1.71 for the forest. All 24 pickup-hour groups were present in the separate fare summary.
- **Online Retail II.** FP-Growth and Apriori returned the same 323 frequent itemsets and 105 rules. The green Regency teacup to pink Regency teacup rule had 2.15% support, 63.29% confidence, and 24.61 lift across 38,334 baskets.

### Statlog Shuttle official test

The UCI Statlog (Shuttle) dataset contains nine numeric features and a `class` target. The [training CSV](../data/statlog_shuttle_train.csv) contains 43,500 rows, and the [test CSV](../data/statlog_shuttle_test.csv) contains 14,500. Only the file format and header were changed. [UCI source and licence (CC BY 4.0)](https://archive.ics.uci.edu/dataset/148/statlog+shuttle)

For this example, Toaseen's classification module used a stratified 90/10 split of the official training file with seed 42. The decision tree reached 98.88% balanced accuracy on the official test file, compared with 14.29% for the majority baseline. The random forest reached 98.53% balanced accuracy and made two errors, compared with three for the tree. [Test output image](04-statlog-shuttle-classification.png)
