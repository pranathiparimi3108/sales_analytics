import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from fpdf import FPDF
from datetime import datetime

try:
    from google import genai
    from dotenv import load_dotenv
    load_dotenv()
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

MODEL_NAME = "gemini-flash-latest"  # auto-updating alias; currently resolves to Gemini 3.5 Flash
FREQ_MAP = {"D": "D", "W": "W", "M": "ME", "Y": "YE"}

st.set_page_config(page_title="AI Business Intelligence Platform", page_icon="📊", layout="wide")

# ============================================================
# SESSION STATE
# ============================================================
for key in ["raw_df", "clean_df", "gemini_client", "ai_insights_text"]:
    if key not in st.session_state:
        st.session_state[key] = None

# ============================================================
# DATA CLEANING FUNCTIONS
# ============================================================
def get_missing_summary(df):
    miss = df.isnull().sum()
    pct = (miss / len(df) * 100).round(2)
    return pd.DataFrame({"Column": df.columns, "Missing Values": miss.values,
                          "Missing %": pct.values, "Data Type": df.dtypes.astype(str).values}
                         ).sort_values("Missing Values", ascending=False).reset_index(drop=True)

def get_duplicate_summary(df):
    d = df.duplicated().sum()
    return {"total_rows": len(df), "duplicate_rows": int(d), "unique_rows": len(df) - int(d)}

def detect_date_columns(df):
    name_matches = [c for c in df.columns if "date" in c.lower()]
    content_matches = guess_date_like_columns(df)
    return list(dict.fromkeys(name_matches + content_matches))  # dedupe, preserve order

def clean_column_names(df):
    df = df.copy()
    df.columns = df.columns.str.strip().str.replace(" ", "_").str.replace("-", "_")
    return df

def handle_missing_values(df, strategy="drop", fill_value=None):
    df = df.copy()
    if strategy == "drop":
        df = df.dropna()
    elif strategy == "mean":
        cols = df.select_dtypes(include=np.number).columns
        df[cols] = df[cols].fillna(df[cols].mean())
    elif strategy == "median":
        cols = df.select_dtypes(include=np.number).columns
        df[cols] = df[cols].fillna(df[cols].median())
    elif strategy == "mode":
        for c in df.columns:
            if df[c].isnull().sum() > 0:
                m = df[c].mode()
                if not m.empty:
                    df[c] = df[c].fillna(m[0])
    elif strategy == "constant":
        df = df.fillna(fill_value if fill_value is not None else "Unknown")
    return df

def convert_date_columns(df, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def fix_numeric_types(df):
    df = df.copy()
    for c in df.select_dtypes(include="object").columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        nn = df[c].notnull().sum()
        if nn > 0 and conv.notnull().sum() / nn >= 0.9:
            df[c] = conv
    return df

def remove_outliers_iqr(df, cols):
    df = df.copy()
    for c in cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
            iqr = q3 - q1
            df = df[(df[c] >= q1 - 1.5 * iqr) & (df[c] <= q3 + 1.5 * iqr)]
    return df.reset_index(drop=True)

def clean_data(df, missing_strategy="drop", fill_value=None, drop_duplicates=True,
               standardize_columns=True, auto_convert_dates=True, fix_numeric=True,
               remove_outliers=False, outlier_columns=None):
    report = {}
    original_shape = df.shape
    if standardize_columns:
        df = clean_column_names(df)
    if fix_numeric:
        df = fix_numeric_types(df)
    if auto_convert_dates:
        date_cols = detect_date_columns(df)
        df = convert_date_columns(df, date_cols)
        report["date_columns_converted"] = date_cols
    before = len(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = before - len(df)
    before2 = len(df)
    df = handle_missing_values(df, missing_strategy, fill_value)
    report["rows_removed_missing"] = before2 - len(df) if missing_strategy == "drop" else 0
    if remove_outliers and outlier_columns:
        before3 = len(df)
        df = remove_outliers_iqr(df, outlier_columns)
        report["outliers_removed"] = before3 - len(df)
    else:
        report["outliers_removed"] = 0
    report["original_shape"] = original_shape
    report["final_shape"] = df.shape
    return df, report

# ============================================================
# EDA FUNCTIONS
# ============================================================
def get_numeric_columns(df): return df.select_dtypes(include=np.number).columns.tolist()
def get_categorical_columns(df): return df.select_dtypes(include=["object", "category"]).columns.tolist()
def get_date_columns(df): return df.select_dtypes(include=["datetime64[ns]", "datetime64", "datetimetz"]).columns.tolist()

def guess_date_like_columns(df, min_success=0.8, sample_size=200):
    """Find object/string columns that AREN'T yet parsed as datetime but whose
    values mostly parse as dates - catches date columns whose name doesn't
    contain 'date' (so auto-cleaning's name-based detection missed them)."""
    candidates = []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) or pd.api.types.is_numeric_dtype(df[c]):
            continue
        sample = df[c].dropna().astype(str).head(sample_size)
        if sample.empty:
            continue
        try:
            parsed = pd.to_datetime(sample, errors="coerce")
        except Exception:
            continue
        if parsed.notna().mean() >= min_success:
            candidates.append(c)
    return candidates
def _resolve_freq(freq): return FREQ_MAP.get(freq, freq)

def plot_sales_trend(df, date_col, value_col, freq="M"):
    temp = df[[date_col, value_col]].dropna().set_index(date_col)
    resampled = temp.resample(_resolve_freq(freq))[value_col].sum().reset_index()
    fig = px.line(resampled, x=date_col, y=value_col, markers=True, title=f"{value_col} Trend Over Time")
    return fig

def plot_top_categories(df, category_col, value_col, top_n=10):
    g = df.groupby(category_col)[value_col].sum().sort_values(ascending=False).head(top_n).reset_index()
    return px.bar(g, x=category_col, y=value_col, title=f"Top {top_n} {category_col} by {value_col}",
                  color=value_col, color_continuous_scale="Blues")

def plot_top_n_bar(df, category_col, value_col, top_n=10, ascending=False):
    g = df.groupby(category_col)[value_col].sum().sort_values(ascending=ascending).head(top_n).reset_index()
    fig = px.bar(g, x=value_col, y=category_col, orientation="h",
                 title=f"{'Bottom' if ascending else 'Top'} {top_n} {category_col} by {value_col}",
                 color=value_col, color_continuous_scale="Viridis")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig

def plot_correlation_heatmap(df, numeric_cols):
    corr = df[numeric_cols].corr()
    return px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Correlation Heatmap")

def plot_distribution(df, column, bins=30):
    return px.histogram(df, x=column, nbins=bins, title=f"Distribution of {column}", marginal="box")

def plot_category_share(df, category_col, value_col, top_n=8):
    g = df.groupby(category_col)[value_col].sum().sort_values(ascending=False).head(top_n).reset_index()
    return px.pie(g, names=category_col, values=value_col, title=f"{value_col} Share by {category_col}", hole=0.4)

def plot_scatter(df, x_col, y_col, color_col=None):
    return px.scatter(df, x=x_col, y=y_col, color=color_col, title=f"{y_col} vs {x_col}", opacity=0.6)

def plot_box(df, category_col, value_col):
    fig = px.box(df, x=category_col, y=value_col, title=f"{value_col} Spread by {category_col}", color=category_col)
    fig.update_layout(showlegend=False)
    return fig

# ============================================================
# DASHBOARD FUNCTIONS
# ============================================================
def compute_kpis(df, sales_col=None, profit_col=None, order_col=None, customer_col=None):
    kpis = {}
    if sales_col and sales_col in df.columns:
        kpis["Total Sales"] = df[sales_col].sum()
        kpis["Avg Sale Value"] = df[sales_col].mean()
    if profit_col and profit_col in df.columns:
        kpis["Total Profit"] = df[profit_col].sum()
        if sales_col and df[sales_col].sum() != 0:
            kpis["Profit Margin %"] = (df[profit_col].sum() / df[sales_col].sum()) * 100
    if order_col and order_col in df.columns:
        kpis["Total Orders"] = df[order_col].nunique()
    else:
        kpis["Total Rows"] = len(df)
    if customer_col and customer_col in df.columns:
        kpis["Unique Customers"] = df[customer_col].nunique()
    return kpis

def apply_filters(df, filters):
    filtered = df.copy()
    for col, values in filters.items():
        if values and col in filtered.columns:
            filtered = filtered[filtered[col].isin(values)]
    return filtered

def format_number(value):
    if value is None: return "N/A"
    a = abs(value)
    if a >= 1_000_000: return f"{value/1_000_000:.2f}M"
    if a >= 1_000: return f"{value/1_000:.2f}K"
    return f"{value:,.2f}"

# ============================================================
# CUSTOMER ANALYTICS
# ============================================================
def top_customers_fn(df, customer_col, value_col, top_n=10):
    return df.groupby(customer_col)[value_col].sum().sort_values(ascending=False).head(top_n).reset_index()

def plot_top_customers(df, customer_col, value_col, top_n=10):
    data = top_customers_fn(df, customer_col, value_col, top_n)
    fig = px.bar(data, x=value_col, y=customer_col, orientation="h",
                 title=f"Top {top_n} Customers by {value_col}", color=value_col, color_continuous_scale="Teal")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig

def compute_rfm(df, customer_col, date_col, order_col, value_col, reference_date=None):
    temp = df[[customer_col, date_col, order_col, value_col]].dropna(subset=[customer_col, date_col])
    if reference_date is None:
        reference_date = temp[date_col].max()
    rfm = temp.groupby(customer_col).agg(
        Recency=(date_col, lambda x: (reference_date - x.max()).days),
        Frequency=(order_col, "nunique"),
        Monetary=(value_col, "sum")).reset_index()
    rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5,4,3,2,1], duplicates="drop").astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1,2,3,4,5], duplicates="drop").astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetary"], 5, labels=[1,2,3,4,5], duplicates="drop").astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    def seg(s):
        if s >= 13: return "Champions"
        if s >= 10: return "Loyal Customers"
        if s >= 7: return "Potential Loyalists"
        if s >= 5: return "At Risk"
        return "Lost"
    rfm["Segment"] = rfm["RFM_Score"].apply(seg)
    return rfm.sort_values("RFM_Score", ascending=False).reset_index(drop=True)

def plot_rfm_segments(rfm_df):
    counts = rfm_df["Segment"].value_counts().reset_index()
    counts.columns = ["Segment", "Customers"]
    return px.bar(counts, x="Segment", y="Customers", color="Segment", title="Customer Segments (RFM)")

def repeat_vs_new(df, customer_col, order_col):
    opc = df.groupby(customer_col)[order_col].nunique()
    return {"repeat_customers": int((opc > 1).sum()), "one_time_customers": int((opc == 1).sum())}

# ============================================================
# PRODUCT ANALYTICS
# ============================================================
def product_performance(df, product_col, sales_col, profit_col=None):
    agg = {sales_col: "sum"}
    if profit_col: agg[profit_col] = "sum"
    result = df.groupby(product_col).agg(agg).reset_index()
    if profit_col:
        result["Profit Margin %"] = (result[profit_col] / result[sales_col].replace(0, pd.NA)) * 100
    return result.sort_values(sales_col, ascending=False).reset_index(drop=True)

def plot_top_products(df, product_col, sales_col, top_n=10):
    perf = product_performance(df, product_col, sales_col).head(top_n)
    fig = px.bar(perf, x=sales_col, y=product_col, orientation="h",
                 title=f"Top {top_n} Products by {sales_col}", color=sales_col, color_continuous_scale="Purples")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig

def plot_least_profitable(df, product_col, sales_col, profit_col, bottom_n=10):
    perf = product_performance(df, product_col, sales_col, profit_col).sort_values(profit_col).head(bottom_n)
    fig = px.bar(perf, x=profit_col, y=product_col, orientation="h",
                 title=f"Bottom {bottom_n} Products by Profit", color=profit_col, color_continuous_scale="Reds")
    fig.update_layout(yaxis={"categoryorder": "total descending"})
    return fig

def plot_category_treemap(df, category_col, sub_category_col, sales_col):
    path = [category_col]
    if sub_category_col and sub_category_col != category_col:
        path.append(sub_category_col)
    return px.treemap(df, path=path, values=sales_col, title=f"{sales_col} by {' > '.join(path)}")

# ============================================================
# REGIONAL ANALYTICS
# ============================================================
def regional_summary(df, region_col, sales_col, profit_col=None):
    agg = {sales_col: "sum"}
    if profit_col: agg[profit_col] = "sum"
    return df.groupby(region_col).agg(agg).reset_index().sort_values(sales_col, ascending=False).reset_index(drop=True)

def plot_regional_bar(df, region_col, sales_col):
    data = regional_summary(df, region_col, sales_col)
    return px.bar(data, x=region_col, y=sales_col, color=sales_col, title=f"{sales_col} by {region_col}",
                  color_continuous_scale="Blues")

def plot_region_category_heatmap(df, region_col, category_col, sales_col):
    pivot = df.pivot_table(index=region_col, columns=category_col, values=sales_col, aggfunc="sum", fill_value=0)
    return px.imshow(pivot, text_auto=".0f", aspect="auto", title=f"{sales_col}: {region_col} vs {category_col}",
                      color_continuous_scale="YlGnBu")

# ============================================================
# FORECASTING
# ============================================================
def prepare_time_series(df, date_col, value_col, freq="M"):
    temp = df[[date_col, value_col]].dropna().set_index(date_col)
    series = temp.resample(_resolve_freq(freq))[value_col].sum().reset_index()
    return series.sort_values(date_col).reset_index(drop=True)

def forecast_linear(series_df, date_col, value_col, periods=6, freq="M", degree=1):
    data = series_df.copy()
    data["t"] = np.arange(len(data))
    X = data[["t"]].values
    y = data[value_col].values
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)
    future_t = np.arange(len(data), len(data) + periods).reshape(-1, 1)
    future_values = np.clip(model.predict(poly.transform(future_t)), 0, None)
    last_date = data[date_col].max()
    future_dates = pd.date_range(start=last_date, periods=periods + 1, freq=_resolve_freq(freq))[1:]
    historical = data[[date_col, value_col]].rename(columns={value_col: "Value"})
    historical["Type"] = "Actual"
    forecast = pd.DataFrame({date_col: future_dates, "Value": future_values})
    forecast["Type"] = "Forecast"
    return pd.concat([historical, forecast], ignore_index=True)

def split_train_test(series_df, test_size):
    test_size = max(1, min(test_size, len(series_df) - 1))
    train = series_df.iloc[:-test_size].reset_index(drop=True)
    test = series_df.iloc[-test_size:].reset_index(drop=True)
    return train, test

def fit_trend_model(train_df, value_col, degree=1):
    data = train_df.copy()
    data["t"] = np.arange(len(data))
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(data[["t"]].values)
    y = data[value_col].values
    model = LinearRegression().fit(X_poly, y)
    return model, poly

def evaluate_model(model, poly, train_len, test_df, value_col):
    t_test = np.arange(train_len, train_len + len(test_df)).reshape(-1, 1)
    preds = np.clip(model.predict(poly.transform(t_test)), 0, None)
    actual = test_df[value_col].values.astype(float)
    mae = float(np.mean(np.abs(actual - preds)))
    rmse = float(np.sqrt(np.mean((actual - preds) ** 2)))
    denom = np.where(actual == 0, np.nan, actual)
    mape = float(np.nanmean(np.abs((actual - preds) / denom)) * 100)
    return preds, mae, rmse, mape

def plot_forecast(combined_df, date_col, title="Sales Forecast"):
    actual = combined_df[combined_df["Type"] == "Actual"]
    forecast = combined_df[combined_df["Type"] == "Forecast"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=actual[date_col], y=actual["Value"], mode="lines+markers", name="Actual"))
    fig.add_trace(go.Scatter(x=forecast[date_col], y=forecast["Value"], mode="lines+markers", name="Forecast",
                              line=dict(dash="dash")))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Value")
    return fig

# ============================================================
# AI INSIGHTS (GEMINI)
# ============================================================
def configure_gemini(api_key=None):
    if not GEMINI_AVAILABLE:
        return False
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        return False
    try:
        st.session_state.gemini_client = genai.Client(api_key=key)
        return True
    except Exception as e:
        st.session_state.gemini_client = None
        st.sidebar.error(f"⚠️ Could not initialize Gemini client: {e}")
        return False

def build_data_summary(df, max_cols=15):
    lines = [f"Rows: {df.shape[0]}, Columns: {df.shape[1]}",
             f"Column names: {', '.join(df.columns[:max_cols])}"]
    ndf = df.select_dtypes(include="number")
    if not ndf.empty:
        lines.append("\nNumeric summary:")
        for c in ndf.columns[:max_cols]:
            lines.append(f"- {c}: mean={ndf[c].mean():.2f}, min={ndf[c].min():.2f}, max={ndf[c].max():.2f}")
    cdf = df.select_dtypes(include="object")
    if not cdf.empty:
        lines.append("\nTop categorical values:")
        for c in cdf.columns[:max_cols]:
            vc = cdf[c].value_counts()
            lines.append(f"- {c}: most common = {vc.idxmax() if not vc.empty else 'N/A'}")
    return "\n".join(lines)

def generate_business_insights(df, focus_area="overall business performance"):
    if not GEMINI_AVAILABLE:
        return "⚠️ Gemini support isn't installed. Run: pip install google-genai python-dotenv"
    if st.session_state.gemini_client is None and not configure_gemini():
        return "⚠️ No Gemini API key found. Enter one in the sidebar to enable AI insights."
    summary = build_data_summary(df)
    prompt = f"""You are a senior business analyst. Based on the dataset summary below, provide
5-7 concise, actionable business insights focused on: {focus_area}.
Use bullet points, reference numbers where possible, avoid generic advice.

Dataset Summary:
{summary}"""
    try:
        response = st.session_state.gemini_client.models.generate_content(model=MODEL_NAME, contents=prompt)
        return response.text
    except Exception as e:
        return f"⚠️ Error generating insights: {e}"

import re as _re

def _clean_generated_code(raw_text):
    code = raw_text.strip()
    # Strip ```python ... ``` or ``` ... ``` fences if Gemini added them anyway
    fence_match = _re.search(r"```(?:python)?\s*(.*?)```", code, flags=_re.DOTALL)
    if fence_match:
        code = fence_match.group(1)
    code = code.strip().strip("`").strip()
    # If multiple lines came back, use the last non-empty line (the actual expression)
    lines = [l for l in code.splitlines() if l.strip()]
    if lines:
        code = lines[-1].strip()
    return code

def ask_question(df, question):
    if not GEMINI_AVAILABLE:
        return None, "⚠️ Gemini support isn't installed. Run: pip install google-genai python-dotenv", None
    if st.session_state.gemini_client is None and not configure_gemini():
        return None, "⚠️ No Gemini API key configured. Enter one in the sidebar.", None
    client = st.session_state.gemini_client
    columns_info = ", ".join([f"{c} ({df[c].dtype})" for c in df.columns])
    prompt = f"""Write a SINGLE line of pandas code answering a question about a dataframe `df`
with columns: {columns_info}.
Rules: output ONLY the expression, no markdown/backticks/explanation, no imports, no exec/eval, don't modify df.
Question: {question}"""
    try:
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
        raw_text = getattr(response, "text", None)
        if not raw_text:
            return None, "⚠️ Gemini returned an empty response. Try rephrasing your question.", None
        code = _clean_generated_code(raw_text)
        if not code:
            return None, "⚠️ Gemini didn't return any usable code. Try rephrasing your question.", None
    except Exception as e:
        return None, f"⚠️ Error contacting Gemini: {e}", None
    try:
        safe_globals = {"__builtins__": {"len": len, "sum": sum, "min": min, "max": max,
                                          "round": round, "abs": abs, "sorted": sorted, "list": list}}
        result = eval(code, safe_globals, {"df": df, "pd": pd, "np": np})
    except Exception as e:
        return None, f"⚠️ Could not execute the generated code ({e}).\nGenerated code: {code}", code
    return result, "Answer generated using pandas.", code

# ============================================================
# PDF REPORT
# ============================================================
_UNICODE_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u2022": "-",
    "\u2192": "->", "\u2713": "v", "\u2714": "v", "\u00a0": " ",
    "\u2028": " ", "\u2029": " ",
}

def pdf_safe_text(text):
    """Make text safe for FPDF's core (latin-1 only) fonts: swap common
    'smart' punctuation/emoji for ASCII equivalents, then drop anything
    else that latin-1 still can't encode (e.g. emoji) instead of crashing."""
    if text is None:
        return ""
    text = str(text)
    for bad, good in _UNICODE_REPLACEMENTS.items():
        text = text.replace(bad, good)
    return text.encode("latin-1", "replace").decode("latin-1")

class ReportPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 16)
        self.cell(0, 10, "AI Business Intelligence Report", ln=True, align="C")
        self.set_font("Helvetica", "", 9)
        self.cell(0, 6, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
        self.ln(4)
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")
    def section_title(self, title):
        self.set_font("Helvetica", "B", 13)
        self.set_fill_color(230, 240, 255)
        self.cell(0, 9, pdf_safe_text(title), ln=True, fill=True)
        self.ln(2)
    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, pdf_safe_text(text))
        self.ln(1)
    def kpi_row(self, kpis):
        self.set_font("Helvetica", "", 10)
        for label, value in kpis.items():
            self.cell(0, 6, pdf_safe_text(f"- {label}: {value}"), ln=True)
        self.ln(2)
    def table(self, df, max_rows=15):
        self.set_font("Helvetica", "B", 9)
        w = 190 / max(len(df.columns), 1)
        for col in df.columns:
            self.cell(w, 7, pdf_safe_text(str(col)[:20]), border=1)
        self.ln()
        self.set_font("Helvetica", "", 8)
        for _, row in df.head(max_rows).iterrows():
            for val in row:
                self.cell(w, 6, pdf_safe_text(str(val)[:20]), border=1)
            self.ln()
        self.ln(3)

def generate_report(df, kpis=None, ai_insights_text=None, top_products_df=None,
                     top_customers_df=None, output_path="reports/business_report.pdf"):
    pdf = ReportPDF()
    pdf.add_page()
    pdf.section_title("1. Dataset Overview")
    pdf.body_text(f"Total Rows: {df.shape[0]}\nTotal Columns: {df.shape[1]}\n"
                  f"Missing Values: {int(df.isnull().sum().sum())}\nDuplicate Rows: {int(df.duplicated().sum())}")
    if kpis:
        pdf.section_title("2. Key Performance Indicators")
        formatted = {k: (f"{v:,.2f}" if isinstance(v, (int, float)) else v) for k, v in kpis.items()}
        pdf.kpi_row(formatted)
    if top_products_df is not None and not top_products_df.empty:
        pdf.section_title("3. Top Products")
        pdf.table(top_products_df)
    if top_customers_df is not None and not top_customers_df.empty:
        pdf.section_title("4. Top Customers")
        pdf.table(top_customers_df)
    if ai_insights_text:
        pdf.section_title("5. AI-Generated Business Insights")
        pdf.body_text(ai_insights_text)
    pdf.output(output_path)
    return output_path

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio("Go to", [
    "Data Explorer", "Data Cleaning", "Exploratory Data Analysis", "Dashboard",
    "Customer Analytics", "Product Analytics", "Regional Analytics",
    "Sales Forecasting", "AI Business Insights", "Chat with Data",
    "PDF Report", "About / Advantages / Usage"
])

st.sidebar.divider()
st.sidebar.subheader("🔑 Gemini API Key")
api_key_input = st.sidebar.text_input("Enter your Gemini API key (or set GEMINI_API_KEY in .env)", type="password")
if api_key_input:
    configure_gemini(api_key_input)

st.sidebar.divider()
st.sidebar.subheader("👩‍💻 About Me")
st.sidebar.write("**Parimi Venkata Pranathi**")
st.sidebar.markdown("[LinkedIn](https://www.linkedin.com/in/venkata-pranathi-parimi-1b9790321)")
st.sidebar.markdown("[GitHub](https://github.com/pranathiparimi3108)")

# ============================================================
# TITLE + UPLOAD
# ============================================================
st.title("📊 AI Business Intelligence & Sales Analytics Platform")

df = st.session_state.raw_df
active_df = st.session_state.clean_df if st.session_state.clean_df is not None else df

# ============================================================
# PAGE 1: DATA EXPLORER
# ============================================================
if page == "Data Explorer":
    uploaded_file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                st.session_state.raw_df = pd.read_csv(uploaded_file, encoding="latin1")
            else:
                st.session_state.raw_df = pd.read_excel(uploaded_file)
            st.success("Dataset Uploaded Successfully!")
            st.session_state.clean_df = None
            df = st.session_state.raw_df
            active_df = df
        except Exception as e:
            st.error(f"⚠️ Could not read the uploaded file: {e}")

    if df is not None:
        st.header("Dataset Preview"); st.dataframe(df.head(10))
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0]); col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())
        st.header("Column Names"); st.write(df.columns.tolist())
        st.header("Data Types"); st.dataframe(df.dtypes.astype(str))
        st.header("Summary Statistics"); st.dataframe(df.describe(include="all"))
        st.header("Missing Values"); st.dataframe(get_missing_summary(df))
        st.header("Duplicate Rows"); st.write(get_duplicate_summary(df))
        st.header("Unique Values")
        st.dataframe(pd.DataFrame({"Column": df.columns, "Unique Values": [df[c].nunique() for c in df.columns]}))
    else:
        st.info("Please upload a dataset in the file uploader above to continue.")

# ============================================================
# PAGE 2: DATA CLEANING
# ============================================================
elif page == "Data Cleaning":
    if df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("🧹 Automatic Data Cleaning")
        missing_strategy = st.selectbox("Missing value strategy", ["drop", "mean", "median", "mode", "constant", "none"])
        fill_value = st.text_input("Constant fill value", "Unknown") if missing_strategy == "constant" else None
        drop_duplicates = st.checkbox("Remove duplicate rows", True)
        standardize_columns = st.checkbox("Standardize column names", True)
        auto_convert_dates = st.checkbox("Auto-convert date columns", True)
        fix_numeric = st.checkbox("Auto-fix numeric columns stored as text", True)
        remove_outliers = st.checkbox("Remove outliers (IQR)", False)
        outlier_columns = []
        if remove_outliers:
            outlier_columns = st.multiselect("Numeric columns to check", df.select_dtypes(include="number").columns.tolist())
        if st.button("🚀 Run Cleaning", type="primary"):
            cleaned_df, report = clean_data(df, missing_strategy, fill_value, drop_duplicates,
                                             standardize_columns, auto_convert_dates, fix_numeric,
                                             remove_outliers, outlier_columns)
            st.session_state.clean_df = cleaned_df
            st.success("Cleaning complete!")
            c1, c2, c3 = st.columns(3)
            c1.metric("Original Rows", report["original_shape"][0])
            c2.metric("Final Rows", report["final_shape"][0])
            c3.metric("Duplicates Removed", report["duplicates_removed"])
            st.dataframe(cleaned_df.head(20))
            st.download_button("⬇️ Download Cleaned CSV", cleaned_df.to_csv(index=False).encode("utf-8"),
                                "cleaned_dataset.csv", "text/csv")
        elif st.session_state.clean_df is not None:
            st.dataframe(st.session_state.clean_df.head(20))

# ============================================================
# PAGE 3: EDA
# ============================================================
elif page == "Exploratory Data Analysis":
    if df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        eda_df = active_df
        numeric_cols, categorical_cols, date_cols = get_numeric_columns(eda_df), get_categorical_columns(eda_df), get_date_columns(eda_df)
        st.header("📈 Exploratory Data Analysis")
        if date_cols and numeric_cols:
            c1, c2, c3 = st.columns(3)
            date_col = c1.selectbox("Date column", date_cols)
            value_col = c2.selectbox("Value column", numeric_cols, key="tv")
            freq = c3.selectbox("Frequency", ["D", "W", "M", "Y"], index=2)
            st.plotly_chart(plot_sales_trend(eda_df, date_col, value_col, freq), use_container_width=True)
        if categorical_cols and numeric_cols:
            c1, c2, c3 = st.columns(3)
            cat_col = c1.selectbox("Category", categorical_cols, key="tc")
            val_col = c2.selectbox("Value", numeric_cols, key="tvv")
            top_n = c3.slider("Top N", 3, 20, 10)
            st.plotly_chart(plot_top_categories(eda_df, cat_col, val_col, top_n), use_container_width=True)
            st.plotly_chart(plot_category_share(eda_df, cat_col, val_col), use_container_width=True)
        if len(numeric_cols) >= 2:
            sel = st.multiselect("Correlation columns", numeric_cols, default=numeric_cols[:6])
            if len(sel) >= 2:
                st.plotly_chart(plot_correlation_heatmap(eda_df, sel), use_container_width=True)
        if numeric_cols:
            dc = st.selectbox("Distribution column", numeric_cols, key="dc")
            st.plotly_chart(plot_distribution(eda_df, dc), use_container_width=True)
        if categorical_cols and numeric_cols:
            c1, c2 = st.columns(2)
            bc = c1.selectbox("Box category", categorical_cols, key="bc")
            bv = c2.selectbox("Box value", numeric_cols, key="bv")
            st.plotly_chart(plot_box(eda_df, bc, bv), use_container_width=True)

# ============================================================
# PAGE 4: DASHBOARD
# ============================================================
elif page == "Dashboard":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("🧭 Interactive Dashboard")
        num_cols = active_df.select_dtypes(include="number").columns.tolist()
        cat_cols = active_df.select_dtypes(include="object").columns.tolist()
        c1, c2, c3, c4 = st.columns(4)
        sales_col = c1.selectbox("Sales column", ["None"] + num_cols)
        profit_col = c2.selectbox("Profit column", ["None"] + num_cols)
        order_col = c3.selectbox("Order ID column", ["None"] + active_df.columns.tolist())
        customer_col = c4.selectbox("Customer column", ["None"] + active_df.columns.tolist())
        filters = {}
        if cat_cols:
            fcols = st.multiselect("Filter columns", cat_cols)
            for fc in fcols:
                filters[fc] = st.multiselect(f"Filter: {fc}", active_df[fc].dropna().unique().tolist())
        filtered_df = apply_filters(active_df, filters)
        kpis = compute_kpis(filtered_df, None if sales_col == "None" else sales_col,
                             None if profit_col == "None" else profit_col,
                             None if order_col == "None" else order_col,
                             None if customer_col == "None" else customer_col)
        if kpis:
            cols = st.columns(len(kpis))
            for c, (label, value) in zip(cols, kpis.items()):
                c.metric(label, format_number(value) if isinstance(value, (int, float)) else value)
        st.dataframe(filtered_df.head(20))

# ============================================================
# PAGE 5: CUSTOMER ANALYTICS
# ============================================================
elif page == "Customer Analytics":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("👥 Customer Analytics")
        all_cols = active_df.columns.tolist()
        num_cols = active_df.select_dtypes(include="number").columns.tolist()
        date_cols = get_date_columns(active_df)
        c1, c2 = st.columns(2)
        customer_col = c1.selectbox("Customer column", all_cols)
        value_col = c2.selectbox("Value column", num_cols)
        top_n = st.slider("Top N", 3, 25, 10)
        st.plotly_chart(plot_top_customers(active_df, customer_col, value_col, top_n), use_container_width=True)
        c3, c4 = st.columns(2)
        date_col = c3.selectbox("Order date column", ["None"] + date_cols)
        order_col = c4.selectbox("Order ID column", ["None"] + all_cols)
        if date_col != "None" and order_col != "None" and st.button("Compute RFM Segments"):
            rfm = compute_rfm(active_df, customer_col, date_col, order_col, value_col)
            st.dataframe(rfm.head(50))
            st.plotly_chart(plot_rfm_segments(rfm), use_container_width=True)
            rvn = repeat_vs_new(active_df, customer_col, order_col)
            c5, c6 = st.columns(2)
            c5.metric("Repeat Customers", rvn["repeat_customers"])
            c6.metric("One-Time Customers", rvn["one_time_customers"])

# ============================================================
# PAGE 6: PRODUCT ANALYTICS
# ============================================================
elif page == "Product Analytics":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("📦 Product Analytics")
        all_cols = active_df.columns.tolist()
        num_cols = active_df.select_dtypes(include="number").columns.tolist()
        c1, c2, c3 = st.columns(3)
        product_col = c1.selectbox("Product column", all_cols)
        sales_col = c2.selectbox("Sales column", num_cols)
        profit_col = c3.selectbox("Profit column (optional)", ["None"] + num_cols)
        top_n = st.slider("Top N", 3, 25, 10, key="pn")
        st.plotly_chart(plot_top_products(active_df, product_col, sales_col, top_n), use_container_width=True)
        if profit_col != "None":
            st.plotly_chart(plot_least_profitable(active_df, product_col, sales_col, profit_col, top_n), use_container_width=True)
        cat_cols = active_df.select_dtypes(include="object").columns.tolist()
        if cat_cols:
            c4, c5 = st.columns(2)
            main_cat = c4.selectbox("Category column", cat_cols)
            sub_cat = c5.selectbox("Sub-category (optional)", ["None"] + cat_cols)
            st.plotly_chart(plot_category_treemap(active_df, main_cat, main_cat if sub_cat == "None" else sub_cat, sales_col), use_container_width=True)

# ============================================================
# PAGE 7: REGIONAL ANALYTICS
# ============================================================
elif page == "Regional Analytics":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("🌍 Regional Analytics")
        cat_cols = active_df.select_dtypes(include="object").columns.tolist()
        num_cols = active_df.select_dtypes(include="number").columns.tolist()
        if cat_cols:
            c1, c2 = st.columns(2)
            region_col = c1.selectbox("Region column", cat_cols)
            sales_col = c2.selectbox("Sales column", num_cols)
            st.plotly_chart(plot_regional_bar(active_df, region_col, sales_col), use_container_width=True)
            st.dataframe(regional_summary(active_df, region_col, sales_col))
            other = [c for c in cat_cols if c != region_col]
            if other:
                category_col = st.selectbox("Category column", other)
                st.plotly_chart(plot_region_category_heatmap(active_df, region_col, category_col, sales_col), use_container_width=True)

# ============================================================
# PAGE 8: SALES FORECASTING
# ============================================================
elif page == "Sales Forecasting":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("🔮 Sales Forecasting")
        date_cols = get_date_columns(active_df)
        num_cols = active_df.select_dtypes(include="number").columns.tolist()

        if not date_cols:
            guessed = guess_date_like_columns(active_df)
            if not guessed:
                st.info("No date columns detected. Convert one on the Data Cleaning page first, "
                        "or make sure a column with date values is present in your dataset.")
            else:
                st.warning("No column is currently stored as a proper date type, but this looks like a date column:")
                col_to_convert = st.selectbox("Convert this column to a date", guessed)
                if st.button("📅 Convert & Use for Forecasting", type="primary"):
                    converted_df = active_df.copy()
                    converted_df[col_to_convert] = pd.to_datetime(converted_df[col_to_convert], errors="coerce")
                    st.session_state.clean_df = converted_df
                    st.rerun()
        else:
            c1, c2 = st.columns(2)
            date_col = c1.selectbox("Date column", date_cols)
            value_col = c2.selectbox("Value column", num_cols)
            c3, c4, c5 = st.columns(3)
            freq = c3.selectbox("Frequency", ["D", "W", "M", "Y"], index=2)
            periods = c4.slider("Periods to forecast", 1, 24, 6)
            degree = c5.selectbox("Trend", [1, 2], format_func=lambda x: "Linear" if x == 1 else "Curved")

            series = prepare_time_series(active_df, date_col, value_col, freq)

            if len(series) < 3:
                st.warning("Not enough historical periods for a reliable forecast.")
            else:
                st.divider()
                st.subheader("🏋️ Model Validation (Train / Test)")
                max_test = max(1, len(series) - 2)
                test_periods = st.slider("Holdout (test) periods", 1, max_test, min(3, max_test))
                tcol1, tcol2 = st.columns(2)
                do_train = tcol1.button("🏋️ Train Model")
                do_test = tcol2.button("🧪 Test Model")

                if do_train:
                    train_df, _ = split_train_test(series, test_periods)
                    model, poly = fit_trend_model(train_df, value_col, degree)
                    st.session_state["trained_forecast"] = {
                        "model": model, "poly": poly, "train_len": len(train_df),
                        "test_periods": test_periods, "value_col": value_col,
                        "date_col": date_col, "series": series, "degree": degree,
                    }
                    st.success(f"Model trained on {len(train_df)} periods, holding out the last {test_periods} for testing.")

                if do_test:
                    tf = st.session_state.get("trained_forecast")
                    if not tf:
                        st.warning("Train the model first, then click Test Model.")
                    else:
                        _, test_df = split_train_test(tf["series"], tf["test_periods"])
                        preds, mae, rmse, mape = evaluate_model(tf["model"], tf["poly"], tf["train_len"], test_df, tf["value_col"])
                        m1, m2, m3 = st.columns(3)
                        m1.metric("MAE", f"{mae:,.2f}")
                        m2.metric("RMSE", f"{rmse:,.2f}")
                        m3.metric("MAPE", f"{mape:,.2f}%")
                        result_df = test_df[[tf["date_col"]]].copy()
                        result_df["Actual"] = test_df[tf["value_col"]].values
                        result_df["Predicted"] = preds
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=result_df[tf["date_col"]], y=result_df["Actual"],
                                                  mode="lines+markers", name="Actual"))
                        fig.add_trace(go.Scatter(x=result_df[tf["date_col"]], y=result_df["Predicted"],
                                                  mode="lines+markers", name="Predicted", line=dict(dash="dash")))
                        fig.update_layout(title="Test Set: Actual vs Predicted", xaxis_title="Date", yaxis_title=tf["value_col"])
                        st.plotly_chart(fig, use_container_width=True)
                        st.dataframe(result_df)

                st.divider()
                st.subheader("🔮 Forecast Future Periods")
                if st.button("Run Forecast", type="primary"):
                    combined = forecast_linear(series, date_col, value_col, periods, freq, degree)
                    st.plotly_chart(plot_forecast(combined, date_col), use_container_width=True)
                    st.dataframe(combined.tail(periods + 5))

# ============================================================
# PAGE 9: AI BUSINESS INSIGHTS
# ============================================================
elif page == "AI Business Insights":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("🤖 AI Business Insights")
        focus_area = st.text_input("Focus area", "overall business performance, top opportunities, and risks")
        if st.button("Generate Insights", type="primary"):
            with st.spinner("Analyzing with Gemini..."):
                insights = generate_business_insights(active_df, focus_area)
            st.session_state.ai_insights_text = insights
            st.markdown(insights)
        elif st.session_state.ai_insights_text:
            st.markdown(st.session_state.ai_insights_text)

# ============================================================
# PAGE 10: CHAT WITH DATA
# ============================================================
elif page == "Chat with Data":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("💬 Chat with Your Data")
        question = st.text_input("Your question")
        if st.button("Ask", type="primary") and question:
            with st.spinner("Thinking..."):
                result, explanation, code = ask_question(active_df, question)
            st.write(explanation)
            if code: st.code(code, language="python")
            if isinstance(result, pd.DataFrame): st.dataframe(result)
            elif result is not None: st.write(result)

# ============================================================
# PAGE 11: PDF REPORT
# ============================================================
elif page == "PDF Report":
    if active_df is None:
        st.info("Please upload a dataset first in the 📂 Data Explorer section.")
    else:
        st.header("📄 PDF Report Generation")
        num_cols = active_df.select_dtypes(include="number").columns.tolist()
        all_cols = active_df.columns.tolist()
        c1, c2 = st.columns(2)
        sales_col = c1.selectbox("Sales column", ["None"] + num_cols)
        profit_col = c2.selectbox("Profit column", ["None"] + num_cols)
        c3, c4 = st.columns(2)
        product_col = c3.selectbox("Product column", ["None"] + all_cols)
        customer_col = c4.selectbox("Customer column", ["None"] + all_cols)
        include_ai = st.checkbox("Include AI insights (Gemini)", False)
        if st.button("Generate PDF Report", type="primary"):
            try:
                os.makedirs("reports", exist_ok=True)
                kpis = compute_kpis(active_df, None if sales_col == "None" else sales_col,
                                     None if profit_col == "None" else profit_col, None,
                                     None if customer_col == "None" else customer_col)
                top_products_df = product_performance(active_df, product_col, sales_col).head(10) if product_col != "None" and sales_col != "None" else None
                top_customers_df = top_customers_fn(active_df, customer_col, sales_col, 10) if customer_col != "None" and sales_col != "None" else None
                ai_text = None
                if include_ai:
                    with st.spinner("Generating AI insights with Gemini..."):
                        ai_text = generate_business_insights(active_df)
                    if isinstance(ai_text, str) and ai_text.startswith("⚠️"):
                        st.warning(ai_text)
                        ai_text = None
                with st.spinner("Building PDF..."):
                    path = generate_report(active_df, kpis, ai_text, top_products_df, top_customers_df)
                st.success("Report generated!")
                with open(path, "rb") as f:
                    st.download_button("⬇️ Download PDF Report", f.read(), "business_report.pdf", "application/pdf")
            except Exception as e:
                st.error(f"⚠️ Could not generate the PDF report: {e}")

# ============================================================
# PAGE 12: ABOUT / ADVANTAGES / USAGE
# ============================================================
elif page == "About / Advantages / Usage":
    st.header("👩‍💻 About Me")
    st.write("**Name:** Parimi Venkata Pranathi")
    st.markdown("🔗 [LinkedIn](https://www.linkedin.com/in/venkata-pranathi-parimi-1b9790321)")
    st.markdown("💻 [GitHub](https://github.com/pranathiparimi3108)")

    st.divider()
    st.header("✅ Advantages of This Platform")
    st.markdown("""
- **All-in-one tool** — cleaning, EDA, dashboards, forecasting, and AI insights in a single app, no need to switch between Excel/Python scripts.
- **No-code interaction** — every option (missing value handling, chart columns, forecast horizon) is chosen via dropdowns and sliders, not code edits.
- **Reusable on any sales dataset** — works with any CSV/Excel that has categorical, numeric, and date columns, not just Superstore.
- **AI-powered** — Gemini turns raw numbers into plain-English business insights and answers natural-language questions about your data.
- **Exportable results** — cleaned data, charts, and a full PDF report can all be downloaded and shared.
- **Portfolio-ready** — demonstrates data cleaning, visualization, ML forecasting, and LLM integration in one project, ideal for resumes and academic submissions.
- **Transparent forecasting** — uses interpretable linear/polynomial regression rather than a black-box model, so the logic is easy to explain.
""")

    st.divider()
    st.header("📘 Usage Guide")
    st.markdown("""
1. **Upload** your CSV/Excel file using the uploader at the top of the app.
2. **Data Explorer** — check shape, column types, missing values, and duplicates.
3. **Data Cleaning** — choose how to handle missing values/duplicates/outliers, then click Run Cleaning. All later pages automatically use this cleaned data.
4. **Exploratory Data Analysis** — view trends, top categories, correlations, and distributions.
5. **Dashboard** — pick your Sales/Profit/Order/Customer columns to see live KPI cards, with optional filters.
6. **Customer Analytics** — see top customers and RFM (Recency, Frequency, Monetary) segments.
7. **Product Analytics** — see best- and worst-performing products, plus a category treemap.
8. **Regional Analytics** — compare sales/profit across regions.
9. **Sales Forecasting** — project future sales using linear or curved trend models.
10. **AI Business Insights** — enter your Gemini API key in the sidebar, then generate narrative insights.
11. **Chat with Data** — ask plain-English questions; Gemini writes and runs the pandas query for you.
12. **PDF Report** — generate and download a complete summary report.

**Getting a free Gemini API key:** visit https://aistudio.google.com/app/apikey, sign in with a Google account, and create a key. Paste it into the sidebar box, or save it in a `.env` file as `GEMINI_API_KEY=your_key_here` in the same folder as `app.py`.
""")