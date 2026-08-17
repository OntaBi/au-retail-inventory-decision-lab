# AU Retail Inventory Decision Lab

An end-to-end retail analytics portfolio project demonstrating how an Australian technology retailer can move from demand forecasting to explainable inventory decisions.

The project connects **forecasting → availability risk → network rebalancing → recommendation → scenario testing → realised-outcome evaluation** in a single decision workflow.

> **Data note:** All SKU, store, inventory, forecast and transaction-level records are synthetic. The project demonstrates analytical and decision-engineering methods, not observed retailer performance.

## Live Demo

🚀 **[Launch the AU Retail Inventory Decision Lab](https://au-retail-inventory-decision-lab.streamlit.app)**

Explore Network Health, Availability Risk, Recommendation Queue, Scenario Lab and Model Diagnostics interactively.

## Executive Summary

Retail availability is not simply a forecasting problem. A retailer can hold substantial inventory across its network while individual stores still face local shortages and lost-sales exposure.

This project builds an analytical decision system around the questions that follow from that problem:

- Where is availability risk concentrated?
- Which risks matter commercially?
- Can existing network inventory resolve them?
- Which stores can safely donate stock?
- When is a transfer economically worthwhile?
- Which positions require broader CFC or supply intervention?
- How do policy assumptions change service and commercial outcomes?

The synthetic environment contains **50 Australian stores**, **1,200 SKUs** and **45,432 active SKU × Site positions** in the final decision snapshot, with Australian retail calendar and climate-aware demand patterns, baseline and XGBoost forecasting, routed model selection, inventory diagnostics, constrained rebalancing, scenario testing, realised-outcome evaluation and automated QA.

## Decision Workflow

```text
Synthetic Retail Data
        ↓
Feature Engineering
        ↓
Demand Forecasting
        ↓
Availability Risk
        ↓
Network Inventory Assessment
        ↓
Constrained Rebalancing
        ↓
Recommendation Queue
        ↓
Scenario / Policy Testing
        ↓
Realised Outcome Evaluation
        ↓
Business Decision
```

The central design principle is:

> **Forecasting is an input to the decision, not the final analytical output.**

## Decision Lab Preview

### Network Health

**Do we have enough inventory across the network, and is it sitting in the right locations?**

![Network Health](docs/images/network_health.png)

<details>
<summary><strong>Availability Risk</strong> — Where are we most likely to lose sales?</summary>

<br>

![Availability Risk](docs/images/availability_risk.png)

</details>

<details>
<summary><strong>Recommendation Queue</strong> — What should the business do about each risk?</summary>

<br>

![Recommendation Queue](docs/images/recommendation_queue.png)

</details>

<details>
<summary><strong>Scenario Lab</strong> — What happens if we change the policy?</summary>

<br>

![Scenario Lab](docs/images/scenario_lab.png)

</details>

<details>
<summary><strong>Model Diagnostics</strong> — Can we trust the forecast driving those decisions?</summary>

<br>

![Model Diagnostics](docs/images/model_diagnostics.png)

</details>

## Interactive Decision Lab

The Streamlit application exposes five connected analytical views.

### 1. Network Health

**Question:** Do we have enough inventory across the network, and is it sitting in the right locations?

Final portfolio snapshot:

- **45,432** SKU × Site positions
- **379** projected shortage positions
- **211.1** projected shortage units
- **28,950** positions with excess inventory
- approximately **74,238 excess units** elsewhere in the network
- **2,165** lost units under a no-intervention scenario

This demonstrates an important retail distinction: local availability problems can coexist with substantial network-level inventory.

### 2. Availability Risk

**Question:** Which SKU × Site positions are most likely to lose sales, and where should the business focus first?

The view combines forecast demand, available supply, shortage magnitude and commercial value to prioritise intervention.

Final portfolio metrics include:

- **379** projected risk positions
- **211.1** projected shortage units
- **170** realised shortage positions in the evaluation horizon
- **44.9%** risk precision
- approximately **$101k forecast shortage value**

Risk can be analysed by state, site, category, velocity band and SKU.

### 3. Recommendation Queue

**Question:** What should the business actually do about each risk?

The decision engine evaluates regional donor inventory and transfer feasibility before recommending an action.

Under the current policy:

- **379** shortage positions assessed
- **209** positions fully resolvable through economically feasible transfer
- **129.5** transfer units allocated
- **170** positions requiring broader CFC / supply review
- approximately **$92k simulated sales protected** by current actions

Recommendations are deliberately explainable rather than opaque optimisation outputs.

### 4. Scenario Lab

**Question:** How would different inventory policies change intervention effort, service outcomes and commercial value?

Users can test:

- high-velocity forecast adjustment
- medium-velocity forecast adjustment
- donor safety cover
- transfer economics hurdle

Selected policy is compared with current policy across projected risk positions, transfer units, units protected, lost-unit reduction, sales protected, transfer cost, net margin, intervention precision and transfer efficiency.

### 5. Model Diagnostics

**Question:** How well does the demand forecast perform, where does it fail, and what does that mean for inventory decisions?

The project compares:

- 50/50 temporal baseline
- XGBoost
- routed forecast

Diagnostics include MAE, WAPE, forecast bias, velocity-level performance, category bias, state bias, and underforecast/overforecast exposure.

A key analytical finding is that the model with the lowest aggregate forecast error is **not automatically the best inventory model**. Systematic underforecasting can increase out-of-stock exposure even when absolute forecast error improves.

## Why Model Routing Matters

Demand behaviour differs materially across SKU × Site combinations. Sparse and intermittent series naturally create volatile percentage-error measures, while higher-volume series can have greater business consequence even at lower percentage error.

The forecasting approach therefore evaluates model performance by demand pattern rather than assuming one algorithm should dominate every series. It combines simple temporal benchmarks, machine-learning forecasts, demand segmentation, bias monitoring and downstream availability validation.

## Network Rebalancing Logic

Projected shortages are compared with excess inventory elsewhere in the network. Potential donor locations are constrained by policy rules such as donor safety stock, geographic/regional feasibility, available excess inventory, transfer quantity and transfer economics.

The engine separates risks into positions that can be resolved through network stock movement and positions requiring broader supply intervention.

## Commercial Decision Layer

Inventory interventions have costs. The workflow therefore considers commercial outcomes alongside service outcomes, including forecast shortage value, sales protected, units protected, transfer cost, net margin, lost-unit reduction, intervention precision and transfer efficiency.

The objective is not to maximise inventory movement. It is to identify interventions where expected service and commercial benefit justify action.

## Synthetic Australian Retail Environment

The project uses synthetic data designed to behave like an Australian technology retail network, incorporating:

- Australian states and store-network structure
- technology and electronics categories
- Australian retail event windows
- southern-hemisphere seasonality
- climate-sensitive category behaviour
- different SKU demand velocities
- intermittent and higher-volume demand patterns

Public Australian retail context was used only for broad calibration and design logic. No retailer transaction data is represented in the repository.

## Repository Structure

```text
au-retail-availability-analytics/
├── .streamlit/
├── app.py
├── app_pages/
├── data/
│   ├── generated/
│   ├── runtime/
│   └── sample/
├── docs/
├── notebooks/
├── outputs/
│   ├── diagnostics/
│   ├── figures/
│   ├── runtime/
│   └── tables/
├── src/
│   ├── data_generation/
│   ├── decision_engine/
│   ├── diagnostics/
│   ├── forecasting/
│   ├── inventory/
│   ├── pipeline/
│   └── qa/
├── tests/
├── environment.yml
├── pytest.ini
├── requirements.txt
└── run_pipeline.py
```

## Testing and Portfolio QA

The project includes both automated tests and portfolio-level analytical validation.

Current test suite:

```text
5 passed
```

Portfolio QA validates foundation dimensions, unique SKU × Site grain, required decision fields, shortage/excess logic, realised-outcome reconciliation, constrained rebalancing, model comparison and scenario-policy behaviour.

The final QA run completes with:

```text
ALL PORTFOLIO QA CHECKS PASSED
```

## Reproducibility

### Create the environment

```bash
conda env create -f environment.yml
conda activate au-retail-analytics
```

### Run tests

```bash
pytest -v
```

### Run portfolio QA

```bash
python -m src.qa.validate_portfolio
```

### Run the quick end-to-end pipeline

```bash
python run_pipeline.py --quick
```

Quick mode is intended for fast QA and repository review. It regenerates a smaller synthetic environment and executes the major stages of the workflow.

### Run the larger pipeline

```bash
python run_pipeline.py
```

### Launch the decision application

```bash
streamlit run app.py
```

## Pipeline Components

The major stages can also be run individually:

```bash
python -m src.data_generation.generate_dataset
python -m src.forecasting.build_features
python -m src.forecasting.train_model
python -m src.inventory.build_snapshot
python -m src.decision_engine.generate_actions
python -m src.decision_engine.evaluate_actions
```

## Documentation

For a quick walkthrough, start with:

- `docs/01_project_overview.md`
- `docs/07_business_impact.md`
- `docs/09_interview_walkthrough.md`
- `docs/10_reproducibility.md`

The remaining documentation covers the data foundation, EDA, feature engineering, forecasting, decision engine and limitations in greater depth.

## Limitations

This is a portfolio decision-analytics prototype rather than a production inventory optimisation system. Important limitations include:

- synthetic rather than observed retailer data
- simplified lead-time and replenishment assumptions
- simplified transfer-cost economics
- no live supplier or CFC integration
- no production optimisation solver
- no probabilistic demand forecast
- policy thresholds are analytical assumptions rather than production-calibrated rules
- scenario results demonstrate decision behaviour rather than recommended real-world operating parameters

## Potential Next Steps

Production-oriented extensions could include probabilistic demand forecasts, service-level optimisation, dynamic safety stock, supplier lead-time uncertainty, CFC capacity constraints, transfer lead times, substitution and product affinity, store clustering, multi-echelon inventory optimisation, promotion/markdown effects, model and policy monitoring, and production data orchestration.

## Skills Demonstrated

**Analytics & Data Science:** business problem framing, synthetic data design, EDA, feature engineering, temporal validation, baseline benchmarking, XGBoost, demand segmentation, forecast-error analysis and model-bias diagnostics.

**Decision Analytics:** inventory availability analysis, network imbalance detection, constrained stock rebalancing, explainable recommendation logic, scenario analysis, policy sensitivity, commercial impact evaluation and downstream model validation.

**Analytics Engineering:** modular Python pipeline, reproducible environments, automated testing, analytical QA, structured outputs, Streamlit application development, Git-ready project organisation and technical documentation.

## Project Perspective

The project is intentionally designed around the connection between **analytics and action**.

A forecast can be statistically better without producing a better inventory decision. A store can face an availability problem while the network holds excess inventory. A transfer can improve service but still be commercially unattractive.

The analytical objective is therefore not simply to predict demand.

> **Where is the risk, what can we do about it, and is the intervention worth it?**
