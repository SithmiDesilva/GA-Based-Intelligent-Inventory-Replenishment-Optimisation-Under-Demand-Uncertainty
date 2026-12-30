<div align="center">

# 🛒 GA-Based Intelligent Inventory Replenishment
### Optimising perishable food orders under demand uncertainty with a Genetic Algorithm

*Forecast the future → simulate many possible weeks → evolve the ordering policy that costs least.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![DEAP](https://img.shields.io/badge/DEAP-Genetic%20Algorithm-6A1B9A)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API%20%2B%20Dashboard-009688?logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/tests-52%20passing-brightgreen)
![Data](https://img.shields.io/badge/data-Walmart%20M5-0071CE)

</div>

---

## 📌 The problem

Every morning, a supermarket has to decide **how many cases of each fresh product to order** without knowing tomorrow's demand.

- 📉 **Order too little** and shelves go empty: lost sales and unhappy customers.
- 🗑️ **Order too much** and food expires: waste and lost money.

Retailers lose on both sides. One in five UK grocery trips hits an out-of-stock item ([DHL, 2026](https://www.dhl.com/gb-en/home/press/press-archive/2026/new-dhl-report-reveals-availability-is-the-biggest-driver-of-customer-loyalty.html)), while handling unsold food costs retailers about €90 billion a year ([ECR Retail Loss, 2025](https://www.port.ac.uk/news-events-and-blogs/news/new-research-reveals-the-ps78-billion-hidden-cost-of-managing-unsold-and-surplus-food)).

This project optimises daily orders for **30 perishable product-store series** (10 food items × 3 Walmart stores) from the **M5 dataset**, under real-world constraints:

| Constraint | Setting |
|---|---|
| 🧊 Shelf life | 5, 7 or 14 days by department (FIFO selling) |
| 📦 Case packs | Orders in whole cases of 6 units |
| 💰 Daily budget | 1.5 × mean daily purchase cost per store |
| 🏬 Storage | 3 days of mean demand per store |
| 🎲 Uncertainty | Demand forecast 7 days ahead; unmet demand is lost |

---

## 🧠 How it works

<div align="center">
<img src="docs/diagrams/Icon-Free%20Forecasting%20Workflow%20Infographic.png" alt="Holistic system view" width="560"/>
<br/><em>Holistic view: data → forecasting & uncertainty → optimisation → evaluation → delivery</em>
</div>

1. **Forecast** – a global Random Forest predicts each series 7 days ahead (WAPE **0.33** vs 0.41 for seasonal naive), using only information available at order time.
2. **Simulate the future** – the forecaster's real past errors are block-bootstrapped into **200 optimisation** and **1,000 held-out** demand scenarios per week, drawn from separate time periods (0% overlap).
3. **Simulate the shop** – a vectorised NumPy inventory simulator plays out each week day by day: deliveries, FIFO sales, expiry, budget and storage repair.
4. **Evolve the policy** – a real-coded GA (DEAP) tunes the safety factor *z* and days of cover of an (s, S) order-up-to policy to minimise mean simulated cost.
5. **Evaluate honestly** – every method is scored on the **real demand of 4 unseen test weeks**, with paired statistical tests.
6. **Deliver** – a FastAPI service and dashboard turn the policy into *"order N cases of each item today"*.

<details>
<summary><b>🧩 Modular architecture (inputs and outputs of every module)</b></summary>
<br/>
<div align="center">
<img src="docs/diagrams/Forecasting%20Pipeline%20Flowchart.png" alt="Modular architecture" width="480"/>
</div>
</details>

---

## 🧬 The genetic algorithm

<div align="center">
<img src="docs/diagrams/Evolutionary%20Policy%20Optimization%20Flowchart.png" alt="GA internals" width="620"/>
<br/><em>Evolutionary loop (left) and the fitness evaluation of one chromosome (right)</em>
</div>

| Component | Design |
|---|---|
| **Chromosome** | Real-valued (z, cover) genes · z ∈ [0, 3], cover ∈ [1, 3] days |
| **Gene sharing** | Per series (60 genes) · per item (20) · per department (6) · per store (6) |
| **Fitness** | Mean total cost over 200 scenarios = ordering + holding + lost sales + spoilage (+ optional shrinkage penalty) |
| **Constraints** | Bounded operators, whole cases, budget/capacity repair, FIFO expiry |
| **Operators** | Tournament (3) · SBX crossover (η = 5, p = 0.9) · polynomial mutation (η = 20) · elitism (2) |
| **Budget** | Population 40, 5,860 fitness evaluations per run |

---

## 📊 Results

Scored on the **real demand of four test weeks** (25 Apr – 22 May 2016):

| Method | Total cost (4 weeks) | vs fixed rule |
|---|---:|---:|
| Fixed rule (typical IT system) | 718.5 | – |
| Tuned rule (grid search on scenarios) | 605.8 | **−15.7%** ✅ |
| **GA, department-level (selected)** | 617.3 | **−14.1%** ✅ |
| Hill climber | 598.2 | −16.7% |
| SPSA | 594.8 | −17.2% |
| Powell | 669.0 | −6.9% |

<div align="center">
<img src="results/figures/actual_cost_by_window.png" alt="Cost on real demand per week" width="620"/>
</div>

### 🔍 Key findings

- ✅ **Simulation-based optimisation pays:** every tuned method beat the fixed rule by about 15% (p < 0.001).
- ⚖️ **With independent products, the GA ties with simpler search:** no tuned method was significantly better than another.
- 🧬 **Chromosome design matters more than the optimiser:** 60-gene chromosomes overfit the scenarios, while compact 6-gene chromosomes generalise best.
- 🚚 **The GA wins when decisions are coupled:** with a fee per store delivery, the 6-gene GA was the **cheapest method**, 4.7% below the tuned rule, cheaper in **all 4 weeks** and **11 of 12 store-weeks** (p = 0.002). The hill climber fell behind.

<table>
<tr>
<td align="center"><img src="results/figures/genes_vs_cost.png" alt="Genes vs cost" width="400"/><br/><em>More genes → better fit, worse generalisation</em></td>
<td align="center"><img src="results/figures/convergence.png" alt="Convergence" width="400"/><br/><em>All search methods converge within the budget</em></td>
</tr>
</table>

---

## 🖥️ Dashboard

A clean web dashboard built on the API, for three kinds of users:

<table>
<tr>
<td align="center" width="33%"><img src="docs/screenshots/dashboard_order.png" alt="Today's order"/><br/><b>🧑‍💼 Store manager</b><br/>Today's order, in cases</td>
<td align="center" width="33%"><img src="docs/screenshots/dashboard_plan.png" alt="Plan a week"/><br/><b>📅 Planner</b><br/>Expected cost, likely range, cost breakdown</td>
<td align="center" width="33%"><img src="docs/screenshots/dashboard_results.png" alt="Results"/><br/><b>📈 Analyst</b><br/>Results against every comparator</td>
</tr>
</table>

---

## 🚀 Quick start

```bash
# 1. Clone and set up
git clone <your-repo-url>
cd GA-Inventory-Replenishment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run the tests (52 should pass)
python -m pytest tests -q

# 3. Start the API and dashboard
uvicorn api.main:app
```

Then open:
- 🖥️ **Dashboard:** http://127.0.0.1:8000
- 📘 **Interactive API docs:** http://127.0.0.1:8000/docs

### 🔌 API endpoints

| Endpoint | What it does |
|---|---|
| `GET /health` | Service status, model info, available weeks |
| `GET /series` | The 30 product-store series |
| `POST /forecast` | 7-day demand forecast for a week |
| `POST /optimise` | Best policy (GA, tuned rule, basic rule or hill climber) and expected cost |
| `POST /simulate` | Cost of a policy on simulated and real demand |
| `POST /order` | Today's order in cases for a store, given its on-hand stock |

---

## 🔁 Reproduce from scratch

Download the [M5 Forecasting dataset](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) (`calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`) into `data/raw/`, then:

| Step | Command | Time |
|---|---|---|
| 1. Preprocessing | `jupyter nbconvert --to notebook --execute --inplace notebooks/03_data_preprocessing.ipynb` | 2–5 min |
| 2. Forecaster | `jupyter nbconvert --to notebook --execute --inplace notebooks/04_forecasting.ipynb` | 10–20 min |
| 3. Scenarios | `python -m src.scenarios --regenerate` | 1 min |
| 4. Simulator checks | `python -m src.inventory_sim` | 1 min |
| 5. Baselines | `python -m src.baseline` | 2 min |
| 6. GA checks | `python -m src.ga --mode checks` | 1–5 min |
| 7. Experiments | `python -m src.experiments --stage all` | 2–4 h |

Every setting (costs, limits, scenario split, GA parameters, gene sharing) lives in **`config.yaml`**. Experiment jobs are cached, so a stopped run resumes where it left off.

---

## 📁 Project structure

```
├── api/              FastAPI service + dashboard (api/static)
├── config.yaml       All settings and assumptions
├── data/
│   ├── raw/          M5 CSVs (download separately)
│   └── processed/    Features, forecasts, scenarios, cost table
├── docs/
│   ├── diagrams/     Holistic, modular and GA diagrams
│   └── screenshots/  Dashboard screenshots
├── models/           Trained Random Forest
├── notebooks/        EDA, preprocessing, forecasting, experiments
├── results/          Tables, statistics, figures, experiments_report.md
├── src/
│   ├── preprocessing.py   Series selection and features
│   ├── forecast.py        Random Forest forecaster
│   ├── scenarios.py       Block-bootstrap demand scenarios
│   ├── inventory_sim.py   Vectorised inventory simulator
│   ├── baseline.py        Fixed and tuned (s, S) rules
│   ├── ga.py              DEAP genetic algorithm
│   └── experiments.py     Comparisons, statistics, report
└── tests/            pytest suite (52 tests)
```

---

## ⚠️ Assumptions and limitations

- M5 has no costs, pack sizes, budgets or storage limits, so these are **documented assumptions** in `config.yaml`.
- Results cover **4 test weeks**, which limits statistical power.
- Weeks are simulated independently with zero lead time (chained weeks, lead times and terminal stock value are implemented as options).

---

## 🛠️ Built with

[Python](https://www.python.org/) · [DEAP](https://github.com/DEAP/deap) · [scikit-learn](https://scikit-learn.org/) · [NumPy](https://numpy.org/) · [pandas](https://pandas.pydata.org/) · [SciPy](https://scipy.org/) · [FastAPI](https://fastapi.tiangolo.com/) · [Chart.js](https://www.chartjs.org/) · [pytest](https://pytest.org/)

---

<div align="center">

**🎓 CM4607 Computational Intelligence · Coursework Part A**
BSc (Hons) Artificial Intelligence and Data Science · Robert Gordon University / IIT

Made by **Sithmi De Silva**

</div>
