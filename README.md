<div align="center">

# 🌳 Equity Green-Stop

### Multi-Objective Bus Stop Optimization for Aachen

<img src="docs/images/hero_banner.png" alt="Equity Green-Stop Hero" width="800"/>

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776ab.svg?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg?style=for-the-badge)](LICENSE)
[![Open Data](https://img.shields.io/badge/Open_Data-AVV_|_NRW-0ea5e9.svg?style=for-the-badge)](https://opendata.avv.de)
[![pymoo](https://img.shields.io/badge/Optimization-pymoo-f59e0b.svg?style=for-the-badge)](https://pymoo.org)

**A fully automated, research-grade pipeline for optimizing green infrastructure investments at public transit stops—balancing noise reduction impact with equitable district-level distribution.**

[📖 Documentation](#-architecture) · [🚀 Quick Start](#-quick-start) · [📊 Results](#-sample-results) · [🔬 Methodology](#-mathematical-formulation)

---

</div>

## 🎯 The Challenge

Urban transit agencies face a critical decision: **Where should we invest in green infrastructure at bus stops to maximize environmental benefit while ensuring fair distribution across all districts?**

This is inherently a **multi-objective optimization problem** with competing goals:

| Objective | Description | Metric |
|-----------|-------------|--------|
| 🔊 **Noise Impact** | Prioritize stops in high-exposure zones | Exposure-weighted benefit score |
| ⚖️ **Equity** | Ensure fair distribution across districts | Gini coefficient / Maximin |
| 💰 **Budget** | Respect financial constraints | Total investment ≤ €500k |

> [!IMPORTANT]
> **There is no single "best" solution.** Instead, we reveal the entire **Pareto frontier**—the set of all optimal trade-off solutions—empowering decision-makers to choose based on policy priorities.

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🗺️ Open Data Integration
- **AVV GTFS** — Real transit stop data from Aachen
- **NRW Noise Maps** — Lden/Lnight exposure via WMS
- **Statistical Districts** — Population & boundaries

### 🧬 Novel Optimization
- **NSGA-II** — Industry-standard MOEA
- **HV-FairSwap** — Our novel memetic operator
- **Constraint Handling** — Budget + cardinality repair

</td>
<td width="50%">

### 📈 Research-Grade Evaluation
- **Hypervolume** — Set quality indicator
- **Wilcoxon Tests** — Statistical significance
- **30-seed Runs** — Robustness verification

### 🎨 Decision Support
- **Pareto Visualization** — Trade-off exploration
- **Knee-Point Selection** — Balanced recommendations
- **GeoPackage Export** — GIS-ready outputs

</td>
</tr>
</table>

---

## 🏗️ Architecture

<div align="center">
<img src="docs/images/pipeline_diagram.png" alt="Pipeline Architecture" width="800"/>
</div>

```
equity-green-stop/
├── 📁 configs/                    # YAML configurations
│   ├── aachen_real.yaml          # Production config (real data)
│   └── aachen_synth_*.yaml       # Synthetic test configs
├── 📁 data/
│   ├── raw/                      # Untouched downloads
│   ├── features/                 # Stop-level feature tables
│   └── results/                  # Optimization outputs
├── 📁 src/equity_green_stop/
│   ├── 📁 pipeline/              # Data ingestion & processing
│   │   ├── real_data.py         # AVV/NRW data loaders
│   │   ├── wms.py               # WMS noise querying
│   │   ├── analysis.py          # Metrics & reporting
│   │   └── run.py               # Main orchestrator
│   ├── 📁 optimization/          # MOEA implementations
│   │   ├── problem.py           # Problem definition
│   │   ├── moea.py              # NSGA-II engine
│   │   └── hv_fairswap.py       # Novel local search
│   └── 📁 utils/                 # Math utilities
└── 📁 web/                       # Interactive dashboard
```

---

## 🔬 Mathematical Formulation

### Decision Variables

Let $\mathbf{x} \in \{0,1\}^n$ where $x_i = 1$ indicates stop $i$ is selected for green infrastructure.

### Objectives (Minimization)

<div align="center">

| Objective | Formula | Interpretation |
|:---------:|:-------:|:--------------|
| **Impact** | $f_1(\mathbf{x}) = -\sum_{i=1}^{n} x_i \cdot g(L_{\text{den}}^i) \cdot w_{\text{pop}}^i$ | Maximize exposure-weighted benefit |
| **Equity** | $f_2(\mathbf{x}) = \text{Gini}\left(\frac{B_r(\mathbf{x})}{\text{pop}_r}\right)$ | Minimize inequality across districts |

</div>

Where:
- $g(L_{\text{den}}) = \max(0, L_{\text{den}} - 55)$ — Policy-relevant threshold (≥55 dB)
- $B_r(\mathbf{x}) = \sum_{i \in r} x_i \cdot g_i \cdot w_{\text{pop}}^i$ — Benefit in district $r$
- $w_{\text{pop}}^i$ — Population weight for stop $i$

### Constraints

$$
\sum_{i=1}^{n} x_i \cdot c_i \leq B \quad \text{(Budget)}
$$

$$
k_{\min} \leq \sum_{i=1}^{n} x_i \leq k_{\max} \quad \text{(Cardinality)}
$$

---

## 🧬 HV-FairSwap: Novel Memetic Operator

<div align="center">
<img src="docs/images/algorithm_viz.png" alt="HV-FairSwap Algorithm" width="600"/>
</div>

Our **HV-FairSwap** operator enhances NSGA-II with hypervolume-guided, equity-aware local search:

```
Algorithm: HV-FairSwap Local Search
─────────────────────────────────────────────────────────────
Input: Solution x, Problem data D, Weights (w_eq, w_imp)
Output: Improved solution x'

1. Compute normalized district benefits B_r / pop_r
2. Identify deficit district (min benefit) and surplus district (max benefit)
3. Generate swap candidates:
   - ADD: unselected stops in deficit district (ranked by impact/cost)
   - REMOVE: selected stops in surplus district (ranked by impact/cost)
4. Execute best swap maintaining feasibility
5. Accept if: w_eq · Δequity + w_imp · Δimpact > 0
6. Repeat for n_swaps iterations
─────────────────────────────────────────────────────────────
```

> [!TIP]
> **Why memetic?** Pure genetic operators struggle with constrained subset selection. Our swap-based local search achieves **faster convergence** and **better Pareto diversity**.

---

## 🚀 Quick Start

### Prerequisites

```bash
# Clone the repository
git clone https://github.com/hadijannat/equity-green-stop.git
cd equity-green-stop

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements-real.txt
```

### Run Optimization

```bash
# Full pipeline with real Aachen data
python -m equity_green_stop.pipeline.run --config configs/aachen_real.yaml

# Quick test with synthetic data
python -m equity_green_stop.pipeline.run --config configs/aachen_synth_fast.yaml
```

### Configuration

```yaml
# configs/aachen_real.yaml
city: "Aachen"
crs_analysis: "EPSG:25832"

optimization:
  budget_eur: 500000          # Total investment budget
  k_min: 10                   # Minimum stops to select
  k_max: 30                   # Maximum stops to select
  n_seeds: 30                 # Replication runs
  population_size: 60         # MOEA population
  generations: 220            # Evolution generations
  algorithms:
    - nsga2                   # Baseline MOEA
    - hv_fairswap             # Our novel method
    - random                  # Random baseline
    - greedy_noise            # Greedy by impact
    - greedy_equity           # Greedy by equity
```

---

## 📊 Sample Results

### Pareto Frontier Comparison

<div align="center">
<img src="docs/images/pareto_front.png" alt="Pareto Fronts" width="700"/>
</div>

The plot reveals the **trade-off structure**: 
- Moving **right** → higher noise impact (better environmental benefit)  
- Moving **down** → lower Gini (more equitable distribution)

> **HV-FairSwap** (orange) and **NSGA-II** (blue) dominate baselines, producing dense, high-quality Pareto fronts.

### Hypervolume Performance

| Algorithm | Mean HV | Std | Significance |
|-----------|---------|-----|--------------|
| **hv_fairswap** | 108.06 | 1.57 | — |
| **nsga2** | 108.04 | 1.37 | p = 0.89 |
| greedy_equity | 80.60 | 0.97 | p < 0.001*** |
| greedy_noise | 26.41 | 2.00 | p < 0.001*** |
| random | 23.55 | 2.69 | p < 0.001*** |

### Spatial Distribution (Knee Solution)

<div align="center">

<table>
<tr>
<td align="center" width="50%">
<img src="docs/images/solution_map.png" alt="Selected Stops Map" width="400"/>
<br><em>🔴 Selected stops for green infrastructure</em>
</td>
<td align="center" width="50%">
<img src="docs/images/equity_distribution.png" alt="Equity Distribution" width="400"/>
<br><em>📊 Normalized benefit per district</em>
</td>
</tr>
</table>

</div>

---

## 📐 Data Sources

<table>
<tr>
<th>Source</th>
<th>Type</th>
<th>License</th>
<th>Usage</th>
</tr>
<tr>
<td><a href="https://opendata.avv.de/current_GTFS/">AVV GTFS</a></td>
<td>Transit Stops</td>
<td>Gemeinfrei</td>
<td>Stop locations, IDs</td>
</tr>
<tr>
<td><a href="https://www.wms.nrw.de/umwelt/laerm_stufe4">NRW Noise Maps</a></td>
<td>WMS Raster</td>
<td>Open Data NRW</td>
<td>Lden/Lnight exposure</td>
</tr>
<tr>
<td><a href="https://geoserver.aachen.de/opendata/">Aachen GeoServer</a></td>
<td>WFS Polygons</td>
<td>Open Data</td>
<td>Statistical districts</td>
</tr>
</table>

> [!NOTE]
> **Noise data interpretation:** Lden values represent the **day-evening-night weighted average** sound level (dB). The EU threshold for harmful exposure is commonly set at **55 dB Lden** and **50 dB Lnight**.

---

## 🔧 Advanced Usage

### Custom Objectives

```python
from equity_green_stop.optimization.problem import ProblemData, evaluate_solution

# Define your problem data
data = ProblemData(
    impact=stop_impact_scores,      # Shape: (n_stops,)
    cost=stop_costs,                 # Shape: (n_stops,)
    district=stop_districts,         # Shape: (n_stops,) int indices
    district_pop=district_pops,      # Shape: (n_districts,)
    k_min=10,
    k_max=30,
    budget=500000.0
)

# Evaluate a solution
x = np.array([0, 1, 0, 1, 1, ...])  # Binary selection
f1, f2 = evaluate_solution(x, data, equity_metric="gini")
```

### Export to GIS

```python
import geopandas as gpd

# Load results
stops = gpd.read_file("data/features/stops_aachen_real.parquet")
selection = np.load("data/results/runs/nsga2_seed0_X.npy")[knee_idx]

# Create GeoPackage
selected_stops = stops[selection.astype(bool)]
selected_stops.to_file("output/green_stops.gpkg", driver="GPKG")
```

---

## 📚 References

<details>
<summary><strong>Click to expand citations</strong></summary>

1. **NSGA-II**: Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2), 182-197.

2. **Hypervolume Indicator**: Zitzler, E., & Thiele, L. (1998). Multiobjective optimization using evolutionary algorithms—a comparative case study. *PPSN V*, 292-301.

3. **pymoo**: Blank, J., & Deb, K. (2020). pymoo: Multi-objective optimization in Python. *IEEE Access*, 8, 89497-89509.

4. **EU END Directive**: European Environment Agency. (2020). Environmental noise in Europe—2020. *EEA Report No 22/2019*.

5. **Gini Coefficient**: Gini, C. (1912). Variabilità e mutabilità. *Reprinted in Memorie di metodologica statistica*.

</details>

---

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guidelines](CONTRIBUTING.md) before submitting PRs.

```bash
# Development setup
pip install -e ".[dev]"
pre-commit install

# Run tests
pytest tests/ -v
```

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Made with 💚 for sustainable urban planning**

*Equity Green-Stop — Optimizing cities, one bus stop at a time*

<sub>🇩🇪 Aachen, Germany | 🗓️ 2026</sub>

</div>
