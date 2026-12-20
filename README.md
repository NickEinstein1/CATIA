# CATIA

**Catastrophe AI for Climate Risk Modeling** — a production-grade platform that unifies data, ML, actuarial simulation, and mitigation optimization for multi-peril climate risk.

---

## Why CATIA

- **End-to-end** — Ingest climate data, train risk models, run Monte Carlo simulations, and optimize mitigation in one pipeline.
- **Actuarially rigorous** — Frequency–severity models, VaR/TVaR, return periods, EVT tail modeling, and copula-based multi-peril correlation.
- **Explainable & auditable** — Optional SHAP feature importance, compliance reports (CAS/SOA/NAIC/IFoA), run IDs, and config snapshots.
- **Production-ready** — REST API with health checks, rate limiting, async jobs, structured errors, and observability.

---

## Installation

**Requirements:** Python **3.10+** ([`pyproject.toml`](pyproject.toml)). From the repo root:

```bash
cd CATIA
python3 -m venv .venv                    # Windows: py -3 -m venv .venv
source .venv/bin/activate                # Windows CMD: .venv\Scripts\activate.bat
                                         # Windows PS:  .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]" -r requirements.txt
```

Use **`python`** instead of **`python3`** on Windows after activation if that is what your install exposes. If PowerShell blocks `Activate.ps1`, use Command Prompt and `activate.bat`, or run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` once.

**uv** — Install [uv](https://docs.astral.sh/uv/getting-started/installation/), run `uv venv`, activate the venv the same way as above, then:

```bash
uv pip install -e ".[dev]" -r requirements.txt
```

**conda / mamba** — Create and activate an env (any supported Python, e.g. `python=3.12`), then run the same `pip install` line inside it. Example with conda (substitute `mamba` if you use it):

```bash
conda create -n catia python=3.12 -y && conda activate catia
pip install -e ".[dev]" -r requirements.txt
```

**Git hooks (optional)** — After clone, from the repo root with Git Bash or another Unix-like shell, run `bash scripts/install-git-hooks.sh`. That sets `core.hooksPath` to `.githooks/`. The `prepare-commit-msg` hook removes `Co-authored-by:` lines that match patterns in `.githooks/coauthor-strip-patterns` (edit that file to suit your team).

---

## Quick Start

**Full pipeline (data → model → simulation → mitigation → report):**

```python
from catia.pipeline import run_catia_analysis

results = run_catia_analysis(
    region="US_Gulf_Coast",
    use_mock_data=False,  # live Open-Meteo / World Bank / USGS (default)
    perils=["hurricane", "flood"]
)
# Outputs: report JSON, dashboards, compliance report, optional feature importance
```

**REST API:**

```bash
uvicorn catia.api.app:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

**CLI:** `catia --api --port 8000`

**System dashboard (Dash):** institutional operations desk with an **orthographic globe**, an **OpenStreetMap** 2D map (`dash-leaflet`) with the same markers, charts, and assumptions:

```bash
catia --dashboard
# or: catia-dashboard
# http://127.0.0.1:8050 — use --dashboard-port to change port
```

**Terminal agent (Rich + Click REPL):** optional `pip install -e ".[agent]"` (or use dev extra, which includes Click & Rich). On startup you get **colorized example prompts** (Windows Terminal or any ANSI terminal); set `RICH_FORCE_COLOR=1` if colors do not show.

```bash
catia-agent
# or: catia-agent repl

# Same entry points as `catia`:
catia-agent run -r US_Gulf_Coast -p hurricane -p flood
catia-agent run -c examples/runs/baseline.yaml
catia-agent api --port 8000
catia-agent dashboard --port 8050
```

Try `/help`, `/run --perils hurricane flood`, or short plain phrases like *tips*, *help*, or *open dashboard* — analyses themselves require **`/`** commands so input stays deterministic. The REPL maps **RiskAnalysis** (`data_acquisition` + `risk_prediction`) and **ActuarialScience** (`financial_impact`) through `catia.agent_bridge`. For a plain-language disclosure of data sources, pipeline steps, and limits, see **[Transparency](notebooks/docs/transparency.md)** (MkDocs: *Transparency*). Use **`catia --explain`** / **`catia-agent run --explain`** (or set **`CATIA_EXPLAIN=1`**) to print the same manifest to logs before a run; every **`catia_report.json`** includes **`metadata.transparency`**.

---
## Capabilities

| Area | Features |
| ---- | -------- |
| **Data** | Open-Meteo + NOAA CDO + World Bank + USGS; live-first; mock opt-in for CI/demos |
| **Risk model** | Probability & severity models (RF, GB, optional MLP); ensemble (`CATIA_USE_ENSEMBLE=1`); model registry |
| **Simulation** | Exposure × vulnerability Monte Carlo with an indicative TIV derived from socioeconomic data; hazard frequency/severity calibrated from live events and shrunk toward peril priors; Lognormal, Pareto, Weibull, Gamma, spliced severity; parallel runs; VaR/TVaR, return periods |
| **Tail & uncertainty** | EVT/GPD (Grimshaw profile-likelihood MLE with PWM/MoM starts); BCa bootstrap confidence intervals; correlation (Gaussian/t/Clayton/Gumbel copulas) |
| **Reproducibility** | Seeded per-instance RNG streams (`SeedSequence.spawn`); default seed `42` from `SIMULATION_CONFIG`; identical metrics and CIs for a fixed seed (`--seed`, `random_seed` in run specs) |
| **Portfolio** | CSV/GeoJSON location upload; AAL/VaR accumulation; one-storm shock and live-event hit with distance-decay hazard footprints; XL reinsurance layers; export pack |
| **Site viability** | Single-site assessment using DEM and FEMA floodplain data |
| **Live intelligence** | USGS / NASA EONET / GDACS event feeds with geometry-aware enrichment |
| **Explainability** | SHAP feature importance (`CATIA_USE_SHAP=1`); written to `outputs/feature_importance.json` |
| **Mitigation** | Budget-constrained optimization; cost–benefit analysis; priority strategies |
| **API** | Health/ready; rate limiting; async jobs; request IDs; structured errors |

---

## API Overview

| Endpoint | Description |
| -------- | ----------- |
| `GET /api/v1/health` | Liveness |
| `GET /api/v1/ready` | Readiness, including a live-climate probe to Open-Meteo |
| `GET /api/v1/metrics` | Service metrics |
| `GET /api/v1/perils/` | List perils and config |
| `POST /api/v1/simulation/run` | Multi-peril Monte Carlo |
| `POST /api/v1/analysis/run` | Full analysis pipeline |
| `POST /api/v1/analysis/jobs` | Submit async job; poll `GET .../jobs/{id}` and `.../jobs/{id}/result` |
| `POST /api/v1/analysis/stress` | Solvency-II-style stress scenarios (baseline or quick sim + stressed metrics) |
| `POST /api/v1/mitigation/optimize` | Mitigation recommendations |
| `GET /api/v1/live/events`, `/live/events/enriched`, `/live/geojson`, `/live/health` | Live hazard event feeds |
| `GET /api/v1/live/exposure/regions` | Exposure by region |
| `POST /api/v1/site/assess`, `GET /api/v1/site/regions/nearest` | Site viability assessment |
| `POST /api/v1/portfolio/resolve` | Parse and geocode an uploaded portfolio |
| `POST /api/v1/portfolio/accumulate` | AAL/VaR accumulation across locations |
| `POST /api/v1/portfolio/one-storm` | One-storm shock with optional footprint and reinsurance layers |
| `POST /api/v1/portfolio/live-hit` | Apply a live event to the portfolio |
| `POST /api/v1/portfolio/export` | Export results pack |

---

## Documentation

- **`notebooks/docs/`** — Markdown guides ([updates](notebooks/docs/updates.md) — when you pull or upgrade, [transparency](notebooks/docs/transparency.md), [regions](notebooks/docs/regions.md), [perils](notebooks/docs/perils.md)). Build with [MkDocs](https://www.mkdocs.org/) (`mkdocs.yml` at repo root):

  ```bash
  pip install -e ".[docs]"
  mkdocs serve
  ```

- **[Tutorial](notebooks/tutorial.ipynb)** — Step-by-step notebook

---

## Data mode (production)

CATIA is **live-first**. Analysis and the dashboard pull real sources by default:

| Layer | Source |
| ----- | ------ |
| Climate covariates | Open-Meteo archive (NOAA CDO when `NOAA_API_TOKEN` is set) |
| Socioeconomic | World Bank indicators |
| Earthquake history | USGS FDSN catalog |
| Weather peril history | Extreme days derived from live climate (documented model, not RNG catalogs) |
| Live Earth desk | USGS / NASA EONET / GDACS event feeds |

Synthetic mock data is **opt-in** only: `catia --mock-data`, `use_mock_data: true` in a run spec, or `CATIA_USE_MOCK_DATA=1`. Live failures do **not** silently invent data unless `CATIA_ALLOW_MOCK_FALLBACK=1` (degraded demos). Reports include `metadata.data_provenance`, `metadata.loss_engine`, and `metadata.indicative_tiv`.

Total insured value (TIV) is **indicative**: it is derived from World Bank socioeconomic data, not from a client exposure schedule. Upload a portfolio for location-level results.

ECMWF is not used and is disabled in `config.py`.

---

## CLI and API security notes

- **API bind address:** `catia --api` and `catia-agent api` default to **127.0.0.1**. Use `--host 0.0.0.0` only when you mean to listen on all interfaces; pair with firewalls and proper deployment controls in production.
- **CORS:** Defaults allow common **localhost** dev origins. Set **`CATIA_CORS_ORIGINS`** (comma-separated list) for real browser origins, or **`CATIA_CORS_ALLOW_ANY=1`** for `*` with credentials disabled (development only).
- **Pickle:** Saved models and some caches use **pickle**. Treat files from others as untrusted; loading them can execute arbitrary code.
- **Long Monte Carlo runs:** If **`--iterations`** is above **`CATIA_MC_WARN`** (default `50000`), the `catia` and `catia-agent run` CLIs log a warning before starting.

---

## Common issues

### `catia-agent` or `catia` is not recognized (Windows PowerShell)

PowerShell only runs commands that are on **`PATH`**. Console scripts are installed into your virtual environment’s **`Scripts`** folder (e.g. `C:\Users\you\Projects\CATIA\.venv\Scripts\`). If that venv is not active—or you installed without editable mode—the name won’t resolve.

**Fix:**

1. **Activate the venv** from the repo root (prompt should show `(venv)` or `(.venv)`):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Reinstall the package in editable mode** so entry points are generated:

   ```powershell
   pip install -e ".[dev]"
   ```

   The **`dev`** extra includes Click and Rich (required for `catia-agent`). You can use `pip install -e ".[agent]"` instead if you only want agent dependencies.

3. **Confirm scripts exist:**

   ```powershell
   Get-Command catia-agent, catia | Format-Table Name, Source
   ```

   If `Source` is under `.venv\Scripts\`, you’re good.

**Always-available fallback (no reliance on `PATH` to `Scripts`):** run the module with the same interpreter:

```powershell
python -m catia.agent_repl
python -m catia.agent_repl run -r US_Gulf_Coast -p hurricane
python -m catia.cli --help
```

Use `python` that belongs to your venv (after `Activate.ps1`, `python` should be the venv one).

### Interactive REPL has no colors (plain text only)

The REPL uses **Rich** for the welcome panel, **`catia›`** prompt, and `/help`. Use **Windows Terminal**, **VS Code integrated terminal**, or another **ANSI-capable** console. If output is unstyled, force Rich to emit color:

```powershell
$env:RICH_FORCE_COLOR = "1"
catia-agent
```

### Agent REPL fails on `ImportError` (Click / Rich)

Install extras: `pip install -e ".[dev]"` or `pip install -e ".[agent]"`.

### Dashboard or API won’t start

- **Dashboard:** `pip install dash` (included in the main `pyproject` dependencies for a normal install).
- **API:** `pip install uvicorn` (listed with FastAPI in project dependencies; if you used a minimal env, install explicitly).

---

## Tests

```bash
pytest tests/ -v --tb=short
```

`tests/test_statistical_validity.py` checks GPD known-tail recovery, copula marginal uniformity and Kendall's tau, and fixed-seed reproducibility. Tests that need live network access are skipped when a source is unavailable.

---

## Compliance

Designed for alignment with **CAS** catastrophe modeling guidelines, **SOA** risk management frameworks, **NAIC** model act requirements for insurance applications, and **IFoA** (Institute and Faculty of Actuaries) Standards for actuarial practice and professionalism.
