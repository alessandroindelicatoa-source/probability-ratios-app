"""
Conditional Probability Ratios (Eq. 9)

R_AB = P(A ∩ B) / [P(A) P(B)]

A is any category of a target variable (a Pure Apostle category, a TOPSIS
level, a GDP tercile, a waste-generation quartile, ...). B is any group of a
covariate. 95% percentile intervals come from a nonparametric bootstrap.

Run with:  streamlit run app_ratios.py
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Core computation (no Streamlit dependency, so it can be imported and tested)
# ---------------------------------------------------------------------------

DISCRETIZE_METHODS = [
    "Use values as categories",
    "Quantiles",
    "Median split",
    "Mean split",
    "Equal-width intervals",
    "Custom cut points",
]


def is_continuous(s: pd.Series, max_levels: int = 10) -> bool:
    """Numeric column with more distinct values than a sensible category count."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().sum() < 0.9 * s.notna().sum():
        return False
    return num.nunique(dropna=True) > max_levels


def _fmt(x: float) -> str:
    if pd.isna(x):
        return "NA"
    ax = abs(x)
    if ax >= 1e6 or (ax < 1e-3 and ax > 0):
        return f"{x:.3g}"
    if ax >= 100:
        return f"{x:,.0f}"
    return f"{x:.4g}"


def discretize(
    s: pd.Series,
    method: str,
    k: int = 4,
    cuts: list[float] | None = None,
    prefix: str = "Q",
    lo: float | None = None,
    hi: float | None = None,
) -> pd.Series:
    """Return an ordered categorical with readable interval labels."""
    if method == "Use values as categories":
        out = s.where(s.notna())
        num = pd.to_numeric(out, errors="coerce")
        if num.notna().sum() == out.notna().sum() and out.notna().any():
            levels = sorted(num.dropna().unique())
            lab = {v: (str(int(v)) if float(v).is_integer() else str(v)) for v in levels}
            out = num.map(lab)
            return pd.Categorical(out, categories=[lab[v] for v in levels], ordered=True)
        levels = sorted(out.dropna().astype(str).unique())
        return pd.Categorical(out.astype("string"), categories=levels, ordered=True)

    x = pd.to_numeric(s, errors="coerce")
    xv = x.dropna()
    if xv.empty:
        return pd.Categorical([np.nan] * len(s))

    if method == "Quantiles":
        qs = np.linspace(0, 1, k + 1)
        edges = np.unique(np.quantile(xv, qs))
        if len(edges) < 2:
            edges = np.array([xv.min(), xv.max()])
        names = [f"{prefix}{i + 1}" for i in range(len(edges) - 1)]
    elif method in ("Median split", "Mean split"):
        c = xv.median() if method == "Median split" else xv.mean()
        edges = np.array([xv.min(), c, xv.max()])
        names = ["Low", "High"]
    elif method == "Equal-width intervals":
        a = xv.min() if lo is None else lo
        b = xv.max() if hi is None else hi
        edges = np.linspace(a, b, k + 1)
        names = [f"I{i + 1}" for i in range(k)]
    elif method == "Custom cut points":
        inner = sorted(v for v in (cuts or []) if xv.min() < v < xv.max())
        edges = np.array([xv.min(), *inner, xv.max()])
        names = (["Low", "High"] if len(inner) == 1
                 else [f"G{i + 1}" for i in range(len(edges) - 1)])
    else:
        raise ValueError(method)

    bins = edges.astype(float).copy()
    bins[0] = -np.inf
    bins[-1] = np.inf
    labels = []
    for i, nm in enumerate(names):
        lo, hi = edges[i], edges[i + 1]
        left = "[" if i == 0 else "("
        labels.append(f"{nm} {left}{_fmt(lo)}, {_fmt(hi)}]")
    cat = pd.cut(x, bins=bins, labels=labels, right=True, include_lowest=True)
    return pd.Categorical(cat, categories=labels, ordered=True)


def classify(lo: float, hi: float) -> str:
    if pd.isna(lo) or pd.isna(hi):
        return "Undefined"
    if lo > 1:
        return "Driver"
    if hi < 1:
        return "Barrier"
    return "Independent"


def ratio_table(
    a: pd.Categorical,
    b: pd.Categorical,
    a_name: str,
    b_name: str,
    n_boot: int = 1000,
    conf: float = 0.95,
    seed: int = 12345,
    a_keep: list[str] | None = None,
) -> pd.DataFrame:
    """R_AB for every category of A by every group of B, with bootstrap CIs."""
    a = pd.Categorical(a)
    b = pd.Categorical(b)
    ok = (a.codes >= 0) & (b.codes >= 0)
    ac = a.codes[ok].astype(np.int64)
    bc = b.codes[ok].astype(np.int64)
    n = ac.size
    ka, kb = len(a.categories), len(b.categories)
    if n == 0 or ka == 0 or kb == 0:
        return pd.DataFrame()

    K = ka * kb
    joint = ac * kb + bc

    def ratios(counts: np.ndarray) -> np.ndarray:
        # counts: (m, ka, kb)
        p_ab = counts / n
        p_a = p_ab.sum(axis=2, keepdims=True)
        p_b = p_ab.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            r = p_ab / (p_a * p_b)
        r[~np.isfinite(r)] = np.nan
        return r

    obs_counts = np.bincount(joint, minlength=K).reshape(1, ka, kb)
    r_obs = ratios(obs_counts)[0]

    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, ka, kb))
    chunk = max(1, min(n_boot, int(4_000_000 // max(n, 1))))
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        jj = joint[idx] + (np.arange(m)[:, None] * K)
        cnt = np.bincount(jj.ravel(), minlength=m * K).reshape(m, ka, kb)
        boot[done : done + m] = ratios(cnt)
        done += m

    alpha = (1 - conf) / 2
    with np.errstate(all="ignore"):
        lo = np.nanquantile(boot, alpha, axis=0)
        hi = np.nanquantile(boot, 1 - alpha, axis=0)
        se = np.nanstd(boot, axis=0, ddof=1)

    n_a = obs_counts[0].sum(axis=1)
    n_b = obs_counts[0].sum(axis=0)
    rows = []
    for i, acat in enumerate(a.categories):
        if a_keep is not None and str(acat) not in a_keep:
            continue
        for j, bcat in enumerate(b.categories):
            rows.append(
                {
                    "A variable": a_name,
                    "A category": str(acat),
                    "B variable": b_name,
                    "B group": str(bcat),
                    "n": n,
                    "n_A": int(n_a[i]),
                    "n_B": int(n_b[j]),
                    "n_AB": int(obs_counts[0, i, j]),
                    "P(A)": n_a[i] / n,
                    "P(B)": n_b[j] / n,
                    "P(A∩B)": obs_counts[0, i, j] / n,
                    "R_AB": r_obs[i, j],
                    "CI lower": lo[i, j],
                    "CI upper": hi[i, j],
                    "Bootstrap SE": se[i, j],
                    "Result": classify(lo[i, j], hi[i, j]),
                }
            )
    return pd.DataFrame(rows)


def run_all(
    df: pd.DataFrame,
    a_col: str,
    a_spec: dict,
    b_specs: dict[str, dict],
    n_boot: int,
    conf: float,
    seed: int,
    sample: str = "pairwise",
    a_keep: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Discretize A and each B as specified, then compute every A x B table."""
    a_cat = pd.Series(discretize(df[a_col], **a_spec), index=df.index)
    b_cats = {
        c: pd.Series(discretize(df[c], **spec), index=df.index) for c, spec in b_specs.items()
    }
    if sample == "common":
        mask = a_cat.notna()
        for s in b_cats.values():
            mask &= s.notna()
    else:
        mask = pd.Series(True, index=df.index)

    out, info = [], {}
    for p, (c, bs) in enumerate(b_cats.items()):
        m = mask & a_cat.notna() & bs.notna()
        info[c] = int(m.sum())
        t = ratio_table(
            pd.Categorical(a_cat[m], categories=a_cat.cat.categories, ordered=True),
            pd.Categorical(bs[m], categories=bs.cat.categories, ordered=True),
            a_col,
            c,
            n_boot=n_boot,
            conf=conf,
            seed=seed + p,
            a_keep=a_keep,
        )
        out.append(t)
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    return res, info


def read_any(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raw = file.getvalue()
    for enc in ("utf-8", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.StringIO(txt), sep=None, engine="python")


def to_excel_bytes(res: pd.DataFrame, settings: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        res.to_excel(xw, sheet_name="Ratios", index=False)
        settings.to_excel(xw, sheet_name="Settings", index=False)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------------------------

METHOD_TEXT = r"""
Implementation of the conditional probability ratios in Section 2 of Indelicato,
Moral-Cuadra, Orgaz-Agüera & Martín (2026), *International Journal of Sustainable
Transportation*, 20(1), 1–15, extended to any target variable.

- $R_{AB} = P(A\cap B)/[P(A)\,P(B)]$ (Eq. 9). A is a category of the target
  variable, B a group of a covariate. $R_{AB}=1$ when A and B are independent.
- The target can be a Pure Apostle category, a TOPSIS level, or any other
  variable in the file (GDP, waste per capita, age, region...). Numeric
  variables with many values are cut into groups (quantiles, median or mean
  split, equal-width intervals, or your own cut points); categorical
  variables are used as they are. For an index between 0 and 1, equal-width
  intervals give fixed bands (0–0.25, 0.25–0.5...) and a single cut point
  such as 0.5 gives Low and High.
- 95% percentile intervals from bootstrap resamples of respondents
  (1,000 in the paper). Each resample recomputes $P(A)$, $P(B)$ and
  $P(A\cap B)$.
- Driver: lower bound > 1. Barrier: upper bound < 1. Independent: the
  interval contains 1. Undefined: a cell empty in too many resamples to
  form an interval.
- Missing values: pairwise uses every respondent with A and that covariate
  observed; common sample keeps only respondents observed on A and all
  selected covariates, so every table has the same n.

**How to prepare and upload the file**

1. One row per respondent (or per unit: municipality, firm, country-year...)
   and one column per variable. The first row holds the column names.
2. Accepted formats: CSV (comma or semicolon separator, detected
   automatically) and Excel (.xlsx, .xls; only the first sheet is read).
3. The target variable A goes in its own column. It can be text
   (Pure Apostle, Mercenary...), a scale (1–5) or a number (GDP, waste
   per capita). If it comes from the TOPSIS / Apostle app, upload that
   app's exported results directly.
4. Covariates can be text categories (sex, region, education) or numbers
   (age, income, GDP). Numbers are grouped in step 2 of this app, so there
   is no need to recode them beforehand.
5. Leave missing values as empty cells (NA also works). Codes such as
   "-" or "missing" turn a numeric column into text, and numeric codes
   such as 99 or -9 are read as real values, so remove them first.
6. Use a dot or a comma as decimal mark consistently within a column.
   For CSV files saved from Spanish Excel (semicolon separator, decimal
   comma), save as .xlsx instead to avoid misreading.
7. Drag the file onto the upload box below or click Browse files.
   The data stay in the session and are not stored.

You can download an example file below to see the expected layout.
"""


def example_data(n: int = 1200, seed: int = 2026) -> pd.DataFrame:
    """Synthetic survey with planted associations, for testing the app."""
    rng = np.random.default_rng(seed)
    countries = {
        "Spain": (30000, 470), "Italy": (33000, 490), "Portugal": (25000, 510),
        "Greece": (21000, 520), "Germany": (48000, 630), "Netherlands": (56000, 520),
        "Sweden": (52000, 440), "Poland": (19000, 360), "Romania": (15000, 300),
        "Lithuania": (23000, 480),
    }
    c = rng.choice(list(countries), n)
    gdp = np.array([countries[k][0] for k in c]) * rng.normal(1, 0.08, n)
    waste = np.array([countries[k][1] for k in c]) * rng.normal(1, 0.10, n)
    edu = rng.choice(["Primary", "Secondary", "University"], n, p=[0.2, 0.45, 0.35])
    area = rng.choice(["Urban", "Rural"], n, p=[0.7, 0.3])
    z = (gdp - gdp.mean()) / gdp.std()
    x = 0.6 * z + 0.5 * (edu == "University") - 0.3 * (edu == "Primary") + rng.normal(0, 1, n)
    y = -0.6 * (waste - waste.mean()) / waste.std() + 0.3 * (area == "Rural") + rng.normal(0, 1, n)
    hx, hy = x > np.median(x), y > np.median(y)
    cat = np.select([hx & hy, hx & ~hy, ~hx & hy, ~hx & ~hy],
                    ["Apostle", "Mercenary", "Hostage", "Defector"], default="")
    apostle = np.where(rng.random(n) < 0.6, "Pure " + cat, "Mixed")
    df = pd.DataFrame({
        "id": range(1, n + 1), "country": c, "gdp_pc": gdp.round(0),
        "waste_kg_pc": waste.round(1), "age": rng.integers(18, 80, n),
        "sex": rng.choice(["Female", "Male"], n), "education": edu, "area": area,
        "income_level_1_5": np.clip(np.round(3 + 0.8 * z + rng.normal(0, 1, n)), 1, 5).astype(int),
        "topsis_X": (1 / (1 + np.exp(-x))).round(3), "topsis_Y": (1 / (1 + np.exp(-y))).round(3),
        "apostle_category": apostle,
    })
    for col, frac in [("income_level_1_5", 0.04), ("education", 0.02), ("waste_kg_pc", 0.03)]:
        df.loc[rng.random(n) < frac, col] = np.nan
    return df


def spec_widgets(st, col: str, s: pd.Series, key: str, default_prefix: str = "Q") -> dict:
    cont = is_continuous(s)
    default = "Quantiles" if cont else "Use values as categories"
    c1, c2 = st.columns([2, 3])
    method = c1.selectbox(
        "Grouping",
        DISCRETIZE_METHODS,
        index=DISCRETIZE_METHODS.index(default),
        key=f"{key}_m",
    )
    spec = {"method": method, "prefix": default_prefix}
    if method == "Quantiles":
        spec["k"] = c2.number_input("Number of groups", 2, 10, 4 if cont else 3, key=f"{key}_k")
    elif method == "Equal-width intervals":
        x = pd.to_numeric(s, errors="coerce")
        unit = bool(x.min() >= 0 and x.max() <= 1)
        d1, d2, d3 = c2.columns(3)
        spec["k"] = d1.number_input("Intervals", 2, 10, 4, key=f"{key}_ek")
        spec["lo"] = d2.number_input("From", value=0.0 if unit else float(x.min()), key=f"{key}_lo", format="%.4g")
        spec["hi"] = d3.number_input("To", value=1.0 if unit else float(x.max()), key=f"{key}_hi", format="%.4g")
        if spec["hi"] <= spec["lo"]:
            c2.error("'To' must be greater than 'From'.")
            spec["hi"] = spec["lo"] + 1
    elif method == "Custom cut points":
        txt = c2.text_input(
            "Cut points (comma-separated)",
            key=f"{key}_c",
            placeholder="e.g. 20000, 30000",
        )
        try:
            spec["cuts"] = [float(v) for v in txt.replace(";", ",").split(",") if v.strip()]
        except ValueError:
            c2.error("Cut points must be numbers.")
            spec["cuts"] = []
    elif method == "Use values as categories" and s.nunique(dropna=True) > 20:
        c2.warning(f"{s.nunique()} distinct values: consider grouping this variable.")
    return spec


def heatmap(alt, res: pd.DataFrame):
    d = res.copy()
    d["Column"] = d["B variable"] + " · " + d["B group"]
    d["log2R"] = np.log2(d["R_AB"].clip(lower=1e-6))
    lim = float(np.nanmax(np.abs(d["log2R"].replace([np.inf, -np.inf], np.nan)))) if len(d) else 1
    lim = max(lim, 0.5)
    d["Label"] = d["R_AB"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}") + d["Result"].map(
        {"Driver": " ▲", "Barrier": " ▼"}
    ).fillna("")
    order = list(dict.fromkeys(d["Column"]))
    base = alt.Chart(d).encode(
        x=alt.X("Column:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40, labelLimit=220)),
        y=alt.Y("A category:N", sort=list(dict.fromkeys(d["A category"])), title=None),
    )
    rect = base.mark_rect(stroke="white").encode(
        color=alt.Color(
            "log2R:Q",
            scale=alt.Scale(scheme="redblue", domain=[-lim, lim], reverse=False),
            legend=alt.Legend(title="log₂ R"),
        ),
        tooltip=[
            "A category", "B variable", "B group", "n_AB",
            alt.Tooltip("R_AB:Q", format=".3f"),
            alt.Tooltip("CI lower:Q", format=".3f"),
            alt.Tooltip("CI upper:Q", format=".3f"),
            "Result",
        ],
    )
    text = base.mark_text(fontSize=11).encode(text="Label:N")
    return (rect + text).properties(height=max(120, 42 * d["A category"].nunique()))


def forest(alt, d: pd.DataFrame):
    d = d.copy()
    d["Row"] = d["B variable"] + " · " + d["B group"]
    d = d[d["R_AB"] > 0]
    order = list(dict.fromkeys(d["Row"]))
    lo = max(min(d["CI lower"].min(), d["R_AB"].min(), 0.9) * 0.9, 1e-3)
    hi = max(d["CI upper"].max(), d["R_AB"].max(), 1.1) * 1.1
    scale = alt.Scale(type="log", domain=[lo, hi])
    colors = alt.Scale(
        domain=["Driver", "Barrier", "Independent", "Undefined"],
        range=["#1f6fb2", "#c0392b", "#8c8c8c", "#cccccc"],
    )
    base = alt.Chart(d).encode(y=alt.Y("Row:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    rules = base.mark_rule().encode(
        x=alt.X("CI lower:Q", scale=scale, title="R_AB (log scale)"),
        x2="CI upper:Q",
        color=alt.Color("Result:N", scale=colors),
    )
    pts = base.mark_point(filled=True, size=60).encode(
        x=alt.X("R_AB:Q", scale=scale),
        color=alt.Color("Result:N", scale=colors),
        tooltip=["Row", "n_AB", alt.Tooltip("R_AB:Q", format=".3f"),
                 alt.Tooltip("CI lower:Q", format=".3f"), alt.Tooltip("CI upper:Q", format=".3f"), "Result"],
    )
    one = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(strokeDash=[4, 4], color="black").encode(x="x:Q")
    return (rules + pts + one).properties(height=max(120, 24 * len(order)))


def app() -> None:
    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="Conditional Probability Ratios", layout="wide")
    st.title("Conditional Probability Ratios")
    st.caption(
        "R_AB = P(A∩B) / [P(A)P(B)] with bootstrap intervals, for any target variable "
        "and any set of covariates."
    )
    with st.expander("Method used in this app", expanded=False):
        st.markdown(METHOD_TEXT)
        st.download_button(
            "Download example file (CSV)",
            example_data().to_csv(index=False).encode("utf-8"),
            "example_probability_ratios.csv",
            "text/csv",
        )

    up = st.file_uploader("Data file (CSV or Excel), one row per respondent or unit", type=["csv", "txt", "xlsx", "xls"])
    if up is None:
        st.info("Upload a file to start. It can be the output of the TOPSIS / Apostle app or any other dataset.")
        return
    try:
        df = read_any(up)
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the file: {e}")
        return
    st.write(f"{len(df):,} rows · {df.shape[1]} columns")
    with st.expander("Preview"):
        st.dataframe(df.head(50), use_container_width=True)

    cols = list(df.columns)

    st.subheader("1 · Target variable (A)")
    a_col = st.selectbox("Variable that defines the A categories", cols, key="a_col")
    a_spec = spec_widgets(st, a_col, df[a_col], "A", default_prefix="Q")
    a_levels = list(pd.Categorical(discretize(df[a_col], **a_spec)).categories.astype(str))
    a_keep = st.multiselect(
        "A categories to report",
        a_levels,
        default=a_levels,
        help="All categories are used to estimate the probabilities; this only filters the output "
        "(e.g. keep only the Pure categories).",
    )
    with st.expander("A category counts"):
        st.dataframe(
            pd.Series(discretize(df[a_col], **a_spec)).value_counts(sort=False, dropna=False)
            .rename("n").to_frame(),
            use_container_width=True,
        )

    st.subheader("2 · Covariates (B)")
    b_cols = st.multiselect(
        "Covariates",
        [c for c in cols if c != a_col],
        help="Categorical or numeric. GDP, waste, income, age... are grouped below.",
    )
    b_specs = {}
    for i, c in enumerate(b_cols):
        with st.expander(f"{c}  ·  {'numeric' if is_continuous(df[c]) else 'categorical'}"):
            b_specs[c] = spec_widgets(st, c, df[c], f"B{i}_{c}")
            st.dataframe(
                pd.Series(discretize(df[c], **b_specs[c])).value_counts(sort=False, dropna=False)
                .rename("n").to_frame(),
                use_container_width=True,
            )

    st.subheader("3 · Bootstrap")
    c1, c2, c3, c4 = st.columns(4)
    n_boot = c1.number_input("Resamples", 100, 20000, 1000, step=100)
    conf = c2.selectbox("Interval", [0.90, 0.95, 0.99], index=1, format_func=lambda v: f"{int(v * 100)}%")
    seed = c3.number_input("Seed", 0, 10**9, 12345)
    sample = c4.radio("Missing values", ["pairwise", "common"], format_func=lambda v: {"pairwise": "Pairwise", "common": "Common sample"}[v])

    if not b_cols:
        st.info("Select at least one covariate.")
        return
    if not a_keep:
        st.info("Select at least one A category.")
        return

    if st.button("Compute ratios", type="primary"):
        with st.spinner("Bootstrapping..."):
            res, info = run_all(df, a_col, a_spec, b_specs, int(n_boot), float(conf), int(seed), sample, a_keep)
        st.session_state["res"] = res
        st.session_state["info"] = info
        st.session_state["settings"] = pd.DataFrame(
            [{"Variable": a_col, "Role": "A", **{k: str(v) for k, v in a_spec.items()}}]
            + [{"Variable": c, "Role": "B", **{k: str(v) for k, v in s.items()}} for c, s in b_specs.items()]
            + [{"Variable": "bootstrap", "Role": "", "method": f"{int(n_boot)} resamples, {int(conf * 100)}% percentile, seed {int(seed)}, {sample}"}]
        )

    res = st.session_state.get("res")
    if res is None or res.empty:
        return

    st.subheader("Results")
    info = st.session_state["info"]
    st.caption("n per covariate: " + " · ".join(f"{k}: {v:,}" for k, v in info.items()))
    counts = res["Result"].value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Drivers", int(counts.get("Driver", 0)))
    m2.metric("Barriers", int(counts.get("Barrier", 0)))
    m3.metric("Independent", int(counts.get("Independent", 0)))
    m4.metric("Undefined", int(counts.get("Undefined", 0)))

    small = res[res["n_AB"] < 5]
    if len(small):
        st.warning(f"{len(small)} cells have fewer than 5 respondents in A∩B; their intervals are unstable.")

    tab1, tab2, tab3 = st.tabs(["Heatmap", "Intervals", "Table"])
    with tab1:
        st.altair_chart(heatmap(alt, res), use_container_width=True)
        st.caption("Cell text: R_AB. ▲ Driver, ▼ Barrier. Blue above 1, red below 1.")
    with tab2:
        a_sel = st.selectbox("A category", list(dict.fromkeys(res["A category"])))
        st.altair_chart(forest(alt, res[res["A category"] == a_sel]), use_container_width=True)
    with tab3:
        only_sig = st.checkbox("Show only Drivers and Barriers")
        show = res[res["Result"].isin(["Driver", "Barrier"])] if only_sig else res
        st.dataframe(
            show.style.format(
                {c: "{:.3f}" for c in ["P(A)", "P(B)", "P(A∩B)", "R_AB", "CI lower", "CI upper", "Bootstrap SE"]}
            ),
            use_container_width=True,
            hide_index=True,
        )

    d1, d2 = st.columns(2)
    d1.download_button("Download CSV", res.to_csv(index=False).encode("utf-8"), "probability_ratios.csv", "text/csv")
    d2.download_button(
        "Download Excel",
        to_excel_bytes(res, st.session_state["settings"]),
        "probability_ratios.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


if __name__ == "__main__":
    app()
