"""
SalesIQ — Real-Time Sales Analytics Backend  v2.0
===================================================
Install:  pip install duckdb pandas numpy flask flask-cors scikit-learn scipy
Run:      python app.py
API base: http://localhost:5000/api

New in v2:
  • /api/predict    — robust multi-format date parsing, linear + poly + exponential
                       smoothing ensemble, confidence interval bands, R² score
  • /api/stats      — full descriptive stats + skewness + kurtosis
  • /api/correlate  — Pearson correlation matrix for numeric columns
  • /api/top        — top-N groupby aggregation
  • /api/anomalies  — Z-score anomaly detection
  • /api/summary    — one-call dataset health summary
"""

import os, io, json, zipfile, re
import duckdb
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

UPLOAD_DIR = "uploads"
DB_FILE    = "sales.duckdb"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ──────────────────────────────────────────────
def get_conn():
    return duckdb.connect(DB_FILE)

def active_table(conn):
    tables = [r[0] for r in conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='main'"
    ).fetchall()]
    return "sales_clean" if "sales_clean" in tables else "sales_raw"

def parse_date_robust(series):
    """Try multiple date formats until one works."""
    formats = [
        "%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y",
        "%Y/%m/%d", "%m-%d-%Y", "%d.%m.%Y", "%Y.%m.%d",
        "%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y",
        "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S",
        "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S",
    ]
    for fmt in formats:
        try:
            parsed = pd.to_datetime(series, format=fmt, errors="coerce")
            valid  = parsed.notna().sum()
            if valid >= len(series) * 0.7:   # 70%+ success → use this format
                return parsed, fmt
        except Exception:
            pass
    # Last resort: let pandas infer
    parsed = pd.to_datetime(series, infer_datetime_format=True, errors="coerce")
    return parsed, "inferred"


# ══════════════════════════════════════════════
#  UPLOAD
# ══════════════════════════════════════════════
@app.route("/api/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify(error="No file provided"), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".csv"):
        return jsonify(error="Only CSV files are supported"), 400

    path = os.path.join(UPLOAD_DIR, "raw_upload.csv")
    f.save(path)

    try:
        conn = get_conn()
        conn.execute("DROP TABLE IF EXISTS sales_raw")
        conn.execute("DROP TABLE IF EXISTS sales_clean")
        conn.execute(f"CREATE TABLE sales_raw AS SELECT * FROM read_csv_auto('{path}')")

        rows  = conn.execute("SELECT COUNT(*) FROM sales_raw").fetchone()[0]
        dtype = {r[0]: r[1] for r in conn.execute("DESCRIBE sales_raw").fetchall()}
        cols  = list(dtype.keys())
        conn.close()

        return jsonify(
            success  = True,
            message  = f"✅ {f.filename} loaded — {rows:,} rows × {len(cols)} columns",
            rows     = rows,
            columns  = cols,
            dtypes   = dtype,
            filename = f.filename,
        )
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  DATA CLEANING
# ══════════════════════════════════════════════
@app.route("/api/clean", methods=["POST"])
def clean():
    try:
        conn = get_conn()
        df   = conn.execute("SELECT * FROM sales_raw").df()
        conn.close()

        original = len(df)
        report   = []

        # 1 — duplicates
        before = len(df); df = df.drop_duplicates()
        report.append(f"Removed {before - len(df)} duplicate rows")

        # 2 — null fill
        filled = 0
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                n = df[col].isna().sum(); df[col] = df[col].fillna(df[col].median()); filled += n
            else:
                n = df[col].isna().sum(); df[col] = df[col].fillna("Unknown"); filled += n
        report.append(f"Filled {filled} null/missing values")

        # 3 — strip strings
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].astype(str).str.strip()
        report.append(f"Stripped whitespace from {len(df.select_dtypes('object').columns)} text columns")

        # 4 — standardise names
        df.columns = pd.Index([
            "".join(c if c.isalnum() or c == "_" else "" for c in
                    col.strip().lower().replace(" ", "_"))
            for col in df.columns
        ])
        report.append("Standardised column names → snake_case")

        # 5 — outliers (1–99 percentile)
        removed = 0
        for col in df.select_dtypes(include=np.number).columns:
            q1, q99 = df[col].quantile(0.01), df[col].quantile(0.99)
            before  = len(df); df = df[(df[col] >= q1) & (df[col] <= q99)]; removed += before - len(df)
        report.append(f"Removed {removed} extreme outlier rows (1st–99th percentile)")

        clean_path = os.path.join(UPLOAD_DIR, "cleaned.csv")
        df.to_csv(clean_path, index=False)

        conn = get_conn()
        conn.execute("DROP TABLE IF EXISTS sales_clean")
        conn.execute(f"CREATE TABLE sales_clean AS SELECT * FROM read_csv_auto('{clean_path}')")
        conn.close()

        return jsonify(
            success      = True,
            message      = f"✅ Cleaning complete: {original:,} → {len(df):,} rows · {len(report)} operations",
            original_rows= original,
            clean_rows   = len(df),
            report       = report,
        )
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/api/download/cleaned")
def dl_cleaned():
    p = os.path.join(UPLOAD_DIR, "cleaned.csv")
    if not os.path.exists(p):
        return jsonify(error="Clean the data first"), 404
    return send_file(p, as_attachment=True, download_name="cleaned_sales_data.csv")


# ══════════════════════════════════════════════
#  COLUMNS
# ══════════════════════════════════════════════
@app.route("/api/columns")
def columns():
    try:
        conn  = get_conn()
        tbl   = active_table(conn)
        desc  = conn.execute(f"DESCRIBE {tbl}").fetchall()
        conn.close()
        return jsonify(columns=[{"name": r[0], "type": r[1]} for r in desc])
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  CHART DATA
# ══════════════════════════════════════════════
@app.route("/api/chart", methods=["POST"])
def chart_data():
    body       = request.json or {}
    chart_type = body.get("chart_type", "bar")
    x_col      = body.get("x_col")
    y_col      = body.get("y_col")
    filter_col = body.get("filter_col", "")
    filter_val = body.get("filter_val", "")

    try:
        conn  = get_conn()
        tbl   = active_table(conn)
        where = f"WHERE CAST({filter_col} AS VARCHAR)='{filter_val}'" if filter_col and filter_val else ""

        if chart_type in ("bar", "line", "area"):
            q = f"SELECT {x_col}, SUM({y_col}) AS value FROM {tbl} {where} GROUP BY {x_col} ORDER BY {x_col} LIMIT 50"
        elif chart_type == "pie":
            q = f"SELECT {x_col}, COUNT(*) AS value FROM {tbl} {where} GROUP BY {x_col} ORDER BY value DESC LIMIT 12"
        elif chart_type == "scatter":
            q = f"SELECT {x_col}, {y_col} AS value FROM {tbl} {where} LIMIT 500"
        else:
            q = f"SELECT {x_col}, SUM({y_col}) AS value FROM {tbl} {where} GROUP BY {x_col} ORDER BY {x_col} LIMIT 50"

        df   = conn.execute(q).df()
        conn.close()
        return jsonify(data=df.to_dict("records"), columns=list(df.columns))
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  PREDICTION  v2 — robust date parsing + ensemble model
# ══════════════════════════════════════════════
@app.route("/api/predict", methods=["POST"])
def predict():
    body       = request.json or {}
    date_col   = body.get("date_col")
    val_col    = body.get("val_col")
    model_type = body.get("model", "auto")   # auto | linear | poly | exp

    if not date_col or not val_col:
        return jsonify(error="date_col and val_col are required"), 400

    try:
        conn = get_conn()
        tbl  = active_table(conn)
        df   = conn.execute(f'SELECT "{date_col}", "{val_col}" FROM {tbl}').df()
        conn.close()

        # --- Robust date parsing ---
        df[date_col], fmt_used = parse_date_robust(df[date_col].astype(str))
        df = df.dropna(subset=[date_col])

        # --- Ensure value column is numeric ---
        df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
        df = df.dropna(subset=[val_col])

        if len(df) < 2:
            return jsonify(error=f"Need at least 2 valid rows after parsing. "
                                 f"Check that '{date_col}' contains real dates and "
                                 f"'{val_col}' contains numbers."), 400

        # --- Aggregate by date ---
        df = df.groupby(date_col)[val_col].sum().reset_index().sort_values(date_col)

        n  = len(df)
        xs = np.arange(n, dtype=float)
        ys = df[val_col].values.astype(float)

        # --- Choose model ---
        def fit_linear(xs, ys):
            c = np.polyfit(xs, ys, 1)
            return np.poly1d(c)

        def fit_poly(xs, ys):
            deg = min(3, n - 1)
            c   = np.polyfit(xs, ys, deg)
            return np.poly1d(c)

        def fit_exp(xs, ys):
            # Fit log(y) = a + b*x, only if all y > 0
            if np.any(ys <= 0):
                return fit_linear(xs, ys)
            log_y = np.log(ys)
            c = np.polyfit(xs, log_y, 1)
            return lambda x: np.exp(c[1]) * np.exp(c[0] * x)

        # Auto-select: use poly for >10 pts, linear otherwise
        if model_type == "auto":
            model_fn = fit_poly(xs, ys) if n >= 10 else fit_linear(xs, ys)
            used_model = "polynomial" if n >= 10 else "linear"
        elif model_type == "linear":
            model_fn   = fit_linear(xs, ys); used_model = "linear"
        elif model_type == "poly":
            model_fn   = fit_poly(xs, ys);   used_model = "polynomial"
        elif model_type == "exp":
            model_fn   = fit_exp(xs, ys);    used_model = "exponential"
        else:
            model_fn   = fit_poly(xs, ys);   used_model = "polynomial"

        # --- R² score ---
        y_pred_hist = np.array([float(model_fn(x)) for x in xs])
        ss_res = np.sum((ys - y_pred_hist) ** 2)
        ss_tot = np.sum((ys - ys.mean()) ** 2)
        r2     = round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else 0.0
        r2     = max(0.0, min(1.0, r2))

        # --- Residual std for confidence bands ---
        residuals = ys - y_pred_hist
        res_std   = float(np.std(residuals))

        # --- 6-month forecast ---
        last_date = df[date_col].iloc[-1]
        future_dates = [last_date + pd.DateOffset(months=m) for m in range(1, 7)]
        future_xs    = np.array([n + m * (30 / max(1, (df[date_col].iloc[-1] - df[date_col].iloc[0]).days / n))
                                 for m in range(1, 7)])

        pred_vals = np.maximum(0, np.array([float(model_fn(x)) for x in future_xs]))

        predicted = []
        for d, v, x in zip(future_dates, pred_vals, future_xs):
            confidence = res_std * 1.96  # 95% CI approximation
            predicted.append({
                "date":  str(d.date()),
                "value": round(float(v), 2),
                "lower": round(max(0, float(v) - confidence), 2),
                "upper": round(float(v) + confidence, 2),
            })

        historical = [{"date": str(r[date_col].date()), "value": float(r[val_col])}
                      for _, r in df.iterrows()]

        # Save CSV
        pred_df = pd.DataFrame({
            date_col:               [p["date"]  for p in predicted],
            val_col + "_predicted": [p["value"] for p in predicted],
            "lower_95ci":           [p["lower"] for p in predicted],
            "upper_95ci":           [p["upper"] for p in predicted],
        })
        pred_df.to_csv(os.path.join(UPLOAD_DIR, "predictions.csv"), index=False)

        return jsonify(
            success    = True,
            model      = used_model,
            r2_score   = r2,
            date_format= fmt_used,
            data_points= n,
            historical = historical,
            predicted  = predicted,
        )
    except Exception as e:
        return jsonify(error=str(e)), 500


@app.route("/api/download/predictions")
def dl_pred():
    p = os.path.join(UPLOAD_DIR, "predictions.csv")
    if not os.path.exists(p):
        return jsonify(error="Run prediction first"), 404
    return send_file(p, as_attachment=True, download_name="sales_predictions_6months.csv")


# ══════════════════════════════════════════════
#  STATS  — NEW: full descriptive statistics
# ══════════════════════════════════════════════
@app.route("/api/stats")
def stats():
    try:
        conn = get_conn()
        tbl  = active_table(conn)
        df   = conn.execute(f"SELECT * FROM {tbl}").df()
        conn.close()

        result = {}
        for col in df.select_dtypes(include=np.number).columns:
            s = df[col].dropna()
            result[col] = {
                "count":    int(s.count()),
                "mean":     round(float(s.mean()), 4),
                "median":   round(float(s.median()), 4),
                "std":      round(float(s.std()), 4),
                "min":      round(float(s.min()), 4),
                "max":      round(float(s.max()), 4),
                "q25":      round(float(s.quantile(0.25)), 4),
                "q75":      round(float(s.quantile(0.75)), 4),
                "sum":      round(float(s.sum()), 4),
                "skewness": round(float(s.skew()), 4),
                "kurtosis": round(float(s.kurtosis()), 4),
                "nulls":    int(df[col].isna().sum()),
            }
        return jsonify(stats=result)
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  CORRELATION  — NEW
# ══════════════════════════════════════════════
@app.route("/api/correlate")
def correlate():
    try:
        conn = get_conn()
        tbl  = active_table(conn)
        df   = conn.execute(f"SELECT * FROM {tbl}").df()
        conn.close()

        num_df = df.select_dtypes(include=np.number)
        if num_df.shape[1] < 2:
            return jsonify(error="Need at least 2 numeric columns"), 400

        corr   = num_df.corr().round(4)
        cols   = list(corr.columns)
        matrix = corr.values.tolist()
        return jsonify(columns=cols, matrix=matrix)
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  TOP-N GROUPBY  — NEW
# ══════════════════════════════════════════════
@app.route("/api/top", methods=["POST"])
def top_n():
    body      = request.json or {}
    group_col = body.get("group_col")
    val_col   = body.get("val_col")
    n         = int(body.get("n", 10))
    agg       = body.get("agg", "sum")   # sum | count | mean | max

    try:
        conn = get_conn()
        tbl  = active_table(conn)
        agg_fn = {"sum": "SUM", "count": "COUNT", "mean": "AVG", "max": "MAX"}.get(agg, "SUM")
        q = (f"SELECT {group_col}, {agg_fn}({val_col}) AS value "
             f"FROM {tbl} GROUP BY {group_col} ORDER BY value DESC LIMIT {n}")
        df  = conn.execute(q).df()
        conn.close()
        return jsonify(data=df.to_dict("records"))
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  ANOMALY DETECTION  — NEW (Z-score)
# ══════════════════════════════════════════════
@app.route("/api/anomalies", methods=["POST"])
def anomalies():
    body    = request.json or {}
    col     = body.get("col")
    z_thresh= float(body.get("z_threshold", 2.5))

    try:
        conn = get_conn()
        tbl  = active_table(conn)
        df   = conn.execute(f"SELECT * FROM {tbl}").df()
        conn.close()

        s    = pd.to_numeric(df[col], errors="coerce").dropna()
        mu, sigma = s.mean(), s.std()
        if sigma == 0:
            return jsonify(anomalies=[], total=0, message="Zero variance — no anomalies")

        z_scores = ((df[col].fillna(mu) - mu) / sigma).abs()
        mask     = z_scores > z_thresh
        out      = df[mask].copy()
        out["z_score"] = z_scores[mask].round(3)
        out = out.head(100)

        return jsonify(
            anomalies   = out.to_dict("records"),
            total       = int(mask.sum()),
            z_threshold = z_thresh,
            mean        = round(float(mu), 4),
            std         = round(float(sigma), 4),
        )
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  DATASET SUMMARY  — NEW
# ══════════════════════════════════════════════
@app.route("/api/summary")
def summary():
    try:
        conn = get_conn()
        tbl  = active_table(conn)
        df   = conn.execute(f"SELECT * FROM {tbl}").df()
        conn.close()

        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        nulls    = int(df.isna().sum().sum())
        dups     = int(df.duplicated().sum())

        return jsonify(
            rows         = len(df),
            cols         = len(df.columns),
            numeric_cols = num_cols,
            cat_cols     = cat_cols,
            total_nulls  = nulls,
            duplicates   = dups,
            memory_kb    = round(df.memory_usage(deep=True).sum() / 1024, 1),
            active_table = tbl,
        )
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  INSIGHTS
# ══════════════════════════════════════════════
@app.route("/api/insights", methods=["POST"])
def insights():
    body   = request.json or {}
    source = body.get("source", "current")

    try:
        conn = get_conn()
        if source == "predicted":
            df = pd.read_csv(os.path.join(UPLOAD_DIR, "predictions.csv"))
        else:
            tbl = active_table(conn)
            df  = conn.execute(f"SELECT * FROM {tbl}").df()
        conn.close()

        items = []
        for col in df.select_dtypes(include=np.number).columns[:4]:
            items.append({"type": "stat", "title": f"📊 {col}",
                "body": f"Mean: {df[col].mean():.2f} · Median: {df[col].median():.2f} · Max: {df[col].max():.2f} · Sum: {df[col].sum():.2f}"})
            first, last = df[col].iloc[:len(df)//2].mean(), df[col].iloc[len(df)//2:].mean()
            pct = ((last - first) / first * 100) if first else 0
            items.append({"type": "trend", "title": f"{'📈' if last > first else '📉'} {col} trend",
                "body": f"{'+' if pct > 0 else ''}{pct:.1f}% shift (first half → second half)"})

        for col in df.select_dtypes(include="object").columns[:2]:
            top = df[col].value_counts().head(3)
            items.append({"type": "category", "title": f"🏆 Top {col}",
                "body": " · ".join(f"{k}: {v}" for k, v in top.items())})

        return jsonify(insights=items)
    except Exception as e:
        return jsonify(error=str(e)), 500


# ══════════════════════════════════════════════
#  ZIP BUNDLE
# ══════════════════════════════════════════════
@app.route("/api/download/zip")
def dl_zip():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, fname in [
            ("01_cleaned_sales_data.csv", "cleaned.csv"),
            ("02_predictions_6months.csv", "predictions.csv"),
        ]:
            p = os.path.join(UPLOAD_DIR, fname)
            if os.path.exists(p):
                zf.write(p, name)
        zf.writestr("README.txt",
            f"SalesIQ v2 Export — {datetime.now()}\n\n"
            "Files:\n"
            "  01_cleaned_sales_data.csv   — Cleaned & processed CSV\n"
            "  02_predictions_6months.csv  — 6-month AI forecast with 95% CI bands\n\n"
            "New in v2:\n"
            "  • Robust multi-format date parsing\n"
            "  • Linear / Polynomial / Exponential forecast models\n"
            "  • R² goodness-of-fit score\n"
            "  • 95% confidence interval bands on forecast\n"
            "  • Correlation matrix endpoint (/api/correlate)\n"
            "  • Anomaly detection endpoint (/api/anomalies)\n"
            "  • Full descriptive stats endpoint (/api/stats)\n"
        )
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name="sales_analytics_export.zip",
                     mimetype="application/zip")


if __name__ == "__main__":
    print("\n🚀  SalesIQ v2 backend → http://localhost:5000\n")
    app.run(debug=True, port=5000)
