
# Kinetic Model Evaluation

Here you can find Python code for evaluating kinetic model predictions against experimental data. It includes code for estimating experimental data scatter using the [Minimal Spline Fit method proposed by Nagy and Turányi](https://garfield.chem.elte.hu/Turanyi/pdf/153_Nagy_ECM21-336.pdf), and for evaluating model performance while accounting for measurement uncertainties.

This code was used in the following article (not published yet):

**Kinetic Mechanisms of Ammonia/Hydrogen Combustion: A Comparative Study**

## Method

The experimental scatter (`sigma_scatter`) is estimated using the [Minimal Spline Fit method](https://garfield.chem.elte.hu/Turanyi/pdf/153_Nagy_ECM21-336.pdf). Spline trendlines of increasing complexity are fitted to each experimental data series, and the optimal fit is selected using the corrected Akaike Information Criterion ([AICc](https://ieeexplore.ieee.org/abstract/document/1100705/)). The scatter is then calculated from the residuals of the selected spline with a degrees-of-freedom correction.

Model predictions are evaluated using the [objective function proposed by Turányi et al. (2012)](https://doi.org/10.1002/kin.20717). The method accounts for both the reported experimental uncertainty (`sigma_exp`) and the scatter of the experimental data (`sigma_scatter`). The total uncertainty is calculated as:

`sigma_total = sqrt(sigma_exp**2 + sigma_scatter**2)`

## Installation

Install the required Python packages:

```bash
pip install numpy scipy
```

## Usage

### Standalone: Estimate Experimental Scatter

Provide a CSV file with the columns `series`, `x`, and `y_exp`:

```python
from pathlib import Path
from src.scatter import estimate_scatter

scatter = estimate_scatter(Path("your_data.csv"))

for series, sigma in sorted(scatter.items()):
    print(f"{series}: sigma_scatter = {sigma:.4f}")
```

### Full Evaluation: Compute E Values

Provide a CSV file with the columns `series`, `x`, `y_exp`, `sigma_exp`, and `y_sim`:

```python
from pathlib import Path
from src.evaluation import evaluate

series_results, e_overall = evaluate(
    Path("your_data.csv"),
    Path("results.csv")
)

for s, r in sorted(series_results.items()):
    print(f"{s}: E = {r['E']:.4f} (n={r['n_points']})")

print(f"E_overall = {e_overall:.4f}")
```

### Running the Examples

```bash
python examples/scatter_only.py
python examples/full_evaluation.py
```

## Input Format

### For Scatter Estimation (`scatter.py`)

```csv
series,x,y_exp
series_1,100.0,0.5
series_1,150.0,0.7
series_2,200.0,0.3
```

### For Full Evaluation (`evaluation.py`)

```csv
series,x,y_exp,sigma_exp,y_sim
series_1,100.0,0.5,0.05,0.48
series_1,150.0,0.7,0.07,0.68
series_2,200.0,0.3,0.03,0.31
```

Each series must contain at least 4 data points for spline fitting.

## Output

The E value for each series is calculated as:

```text
E_series = mean(((y_sim - y_exp) / sigma_total)**2)
```

where:

`sigma_total = sqrt(sigma_exp**2 + sigma_scatter**2)`

The overall evaluation score is returned as `E_overall`.

The E value can be interpreted as follows:

- `E ≈ 1` means model predictions agree with experimental measurements within the expected uncertainty.
- `E >> 1` means model predictions deviate significantly from experimental measurements.
- `E << 1` means the experimental uncertainties may be overestimated.


## License

MIT License. See [LICENSE](LICENSE) for details.


