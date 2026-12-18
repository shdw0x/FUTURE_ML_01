# FUTURE_ML_01 — store sales forecasting

A forecasting playground built on the **Rossmann Store Sales** dataset: 1115 stores, 856 departments, weekly sales from February 2010 to July 2012, plus store metadata and external regressors (temperature, fuel price, promotions, CPI, unemployment).

The data is here and the notebook is open — this is the starting line for a full ML pipeline, not a finished model.

## What's in the box

| File | Rows | Columns |
| --- | --- | --- |
| `data/train.csv` (~12.8 MB) | historical weekly sales | `Store, Dept, Date, Weekly_Sales, IsHoliday` |
| `data/test.csv` (~2.6 MB) | holdout period to predict | `Store, Dept, Date, IsHoliday` |
| `data/features.csv` (~0.6 MB) | external regressors | `Store, Date, Temperature, Fuel_Price, MarkDown1–5, CPI, Unemployment, IsHoliday` |
| `data/stores.csv` | store metadata | `Store, Type, Size` |
| `Sales.ipynb` | **empty starter notebook** | one blank cell — no pipeline written yet |

Markdown columns (`MarkDown1–5`) are sparse by design: they only exist from November 2011 onward and are `NA` before that.

## A sane first pass

1. Load `train.csv`, parse `Date`, and join `stores.csv` on `Store` for `Type` and `Size`.
2. Join `features.csv` on `(Store, Date)`; treat `NA` markdowns as `0` *and* keep a "has_promo" flag so the join doesn't lie about history.
3. Build time features — week-of-year, month, days-to-next-holiday, lagged sales per `(Store, Dept)`.
4. Baseline: `Store × Dept` mean, then a gradient-boosted model (LightGBM/XGBoost) on the joined frame.
5. Evaluate with **WMSE**, the metric the original competition uses, which weights holiday weeks 5×.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scikit-learn lightgbm jupyterlab
jupyter lab Sales.ipynb
```

The CSVs are committed as-is, so no download step is needed. Note that `data/train.csv` sits comfortably inside GitHub's 100 MB file limit — worth remembering before you add bigger exports.

## Status

Dataset and notebook scaffold only. No trained model, no evaluation results, no submission file yet. Treat everything above as the plan rather than a claim.

## Data attribution

Rossmann Store Sales, originally published as a Kaggle competition dataset (2015). Check Kaggle's terms before redistributing or publishing derived models.

## License

No license specified for this repository yet.
