from pathlib import Path
from io import BytesIO
import re

import numpy as np
import pandas as pd
import requests
import streamlit as st


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="Iron Alloy Recommender",
    page_icon="⚙️",
    layout="wide",
)


# ------------------------------------------------------------
# Dataset and input configuration
# ------------------------------------------------------------

DATA_FILE = Path(__file__).parent / (
    "iron_alloys_revised_for_material_recommendation.csv"
)
PRICE_FILE = Path(__file__).parent / "raw material price.csv"
WORLD_BANK_MONTHLY_URL = (
    "https://thedocs.worldbank.org/en/doc/"
    "74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/"
    "CMO-Historical-Data-Monthly.xlsx"
)
USD_INR_URL = "https://api.frankfurter.app/latest?from=USD&to=INR"

NAME_COL = "iron_alloy_name"

# Base metal price is intentionally excluded.
PROPERTY_SPECS = {
    "Brinell hardness average (HBW)": {
        "label": "Brinell hardness",
        "unit": "HBW",
    },
    "Poisson's ratio average": {
        "label": "Poisson's ratio",
        "unit": "unitless",
    },
    "Density average (kg/m^3)": {
        "label": "Density",
        "unit": "kg/m³",
    },
    "Young's modulus (GPa)": {
        "label": "Young's modulus",
        "unit": "GPa",
    },
    "Elongation at break (%)": {
        "label": "Elongation at break",
        "unit": "%",
    },
    "Shear modulus (GPa)": {
        "label": "Shear modulus",
        "unit": "GPa",
    },
    "Ultimate tensile strength (MPa)": {
        "label": "Ultimate tensile strength",
        "unit": "MPa",
    },
    "Yield strength (MPa)": {
        "label": "Yield strength",
        "unit": "MPa",
    },
    "Melting point (K)": {
        "label": "Melting point",
        "unit": "K",
    },
    "Thermal conductivity (W/(m·K))": {
        "label": "Thermal conductivity",
        "unit": "W/(m·K)",
    },
    "Linear thermal expansion coefficient (1/K)": {
        "label": "Linear thermal expansion coefficient",
        "unit": "1/K",
    },
    "Ultimate resilience average (MJ/m^3)": {
        "label": "Ultimate resilience",
        "unit": "MJ/m³",
    },
}

COMPOSITION_SUFFIXES = ("_min_wt_pct", "_max_wt_pct")


# ------------------------------------------------------------
# Data loading and similarity ranking
# ------------------------------------------------------------

@st.cache_data
def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the cleaned alloy dataset and check required columns."""
    df = pd.read_csv(csv_path)

    required_columns = [NAME_COL, *PROPERTY_SPECS.keys()]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The cleaned CSV is missing required columns: "
            + ", ".join(missing_columns)
        )

    for col in PROPERTY_SPECS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fit_property_scales(df: pd.DataFrame) -> pd.Series:
    """
    Fit each property's scale using the observed range in the dataset.

    Dividing differences by these ranges makes properties with different
    units comparable in the distance calculation.
    """
    scales = {}

    for col in PROPERTY_SPECS:
        values = df[col].dropna()

        if values.empty:
            scales[col] = 1.0
            continue

        observed_range = float(values.max() - values.min())
        scales[col] = observed_range if observed_range > 0 else 1.0

    return pd.Series(scales, dtype=float)


def rank_alloys(
    df: pd.DataFrame,
    user_values: dict[str, float | None],
    scales: pd.Series,
    number_to_recommend: int,
) -> pd.DataFrame:
    """
    Rank alloys using weighted Euclidean distance.

    Each entered property has equal weight after scaling by its dataset
    range. Blank user inputs are omitted from the distance calculation.
    Results are sorted from the smallest distance to the largest.
    """
    provided_values = {
        col: value
        for col, value in user_values.items()
        if value is not None
    }

    if not provided_values:
        raise ValueError("Enter at least one application property.")

    # Compare only alloys with recorded values for all entered properties.
    candidates = df.dropna(subset=list(provided_values)).copy()

    if candidates.empty:
        return candidates

    squared_scaled_differences = []

    for col, target_value in provided_values.items():
        scale = float(scales[col])
        difference = (candidates[col] - target_value) / scale
        squared_scaled_differences.append(difference.pow(2))

    mean_squared_distance = (
        sum(squared_scaled_differences) / len(squared_scaled_differences)
    )
    candidates["similarity_distance"] = np.sqrt(mean_squared_distance)
    # Monotonic, easy-to-read score: distance 0 maps to 100%, and the
    # score decreases as normalized weighted Euclidean distance increases.
    # This is a similarity score, not a probability or model confidence.
    candidates["similarity_percent"] = (
        100.0 / (1.0 + candidates["similarity_distance"])
    )

    # Lowest distance means closest match, so rank in ascending order.
    candidates = candidates.sort_values(
        "similarity_distance",
        ascending=True,
    )

    return candidates.head(number_to_recommend)


def get_composition_columns(df: pd.DataFrame) -> list[str]:
    """Find the composition min/max columns in the cleaned dataset."""
    return [
        col
        for col in df.columns
        if col.endswith(COMPOSITION_SUFFIXES)
    ]


def _month_number(value) -> int | None:
    """Convert common World Bank monthly labels into sortable YYYYMM values."""
    text = str(value).strip()
    match = re.fullmatch(r"(\d{4})\s*M\s*(\d{1,2})", text, flags=re.I)
    if match:
        return int(match.group(1)) * 100 + int(match.group(2))
    match = re.fullmatch(
        r"(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2}(?:\s+.*)?)?", text
    )
    if match:
        return int(match.group(1)) * 100 + int(match.group(2))
    if isinstance(value, (pd.Timestamp,)):
        return int(value.year) * 100 + int(value.month)
    return None


def _extract_world_bank_prices(workbook_bytes: bytes) -> tuple[dict, str]:
    """Read latest available monthly prices for elements covered by Pink Sheet."""
    mapping = {
        "aluminum": "Al",
        "aluminium": "Al",
        "copper": "Cu",
        "lead": "Pb",
        "nickel": "Ni",
        "tin": "Sn",
        "zinc": "Zn",
    }
    sheets = pd.read_excel(
        BytesIO(workbook_bytes),
        sheet_name=None,
        header=None,
        engine="openpyxl",
    )
    found = {}
    latest_month = None

    for raw in sheets.values():
        grid = raw.fillna("").astype(str)
        # Layout A: commodities down rows, monthly dates across columns.
        for row_index in range(min(len(grid), 30)):
            date_columns = {
                col_index: _month_number(value)
                for col_index, value in enumerate(grid.iloc[row_index].tolist())
                if _month_number(value) is not None
            }
            if not date_columns:
                continue
            date_col = max(date_columns, key=date_columns.get)
            month = date_columns[date_col]
            if latest_month is None or month > latest_month:
                latest_month = month
            for data_index in range(row_index + 1, len(grid)):
                labels = [
                    str(value).strip().lower()
                    for value in grid.iloc[data_index, :3].tolist()
                ]
                element = next(
                    (mapping[label] for label in labels if label in mapping),
                    None,
                )
                if not element:
                    continue
                raw_value = pd.to_numeric(
                    pd.Series([grid.iat[data_index, date_col]]), errors="coerce"
                ).iloc[0]
                if pd.isna(raw_value):
                    continue
                unit_text = " ".join(grid.iloc[data_index, :3].tolist()).lower()
                # World Bank metal series are generally quoted in USD/metric ton.
                # Convert to USD/kg; preserve per-kg series if the unit says so.
                usd_per_kg = float(raw_value)
                if "/kg" not in unit_text and "per kg" not in unit_text:
                    usd_per_kg /= 1000.0
                found[element] = (usd_per_kg, month)

        # Layout B: monthly dates down rows, commodities across columns.
        for row_index in range(len(grid)):
            month = _month_number(grid.iat[row_index, 0]) if grid.shape[1] else None
            if month is None:
                continue
            if latest_month is None or month > latest_month:
                latest_month = month
            column_elements = {}
            for header_row in range(max(0, row_index - 10), row_index):
                for col_index in range(1, grid.shape[1]):
                    label = str(grid.iat[header_row, col_index]).strip().lower()
                    if label in mapping:
                        column_elements[col_index] = mapping[label]
            for col_index in range(1, grid.shape[1]):
                element = column_elements.get(col_index)
                if not element:
                    continue
                raw_value = pd.to_numeric(
                    pd.Series([grid.iat[row_index, col_index]]), errors="coerce"
                ).iloc[0]
                if pd.notna(raw_value):
                    found[element] = (float(raw_value) / 1000.0, month)

    if not found or latest_month is None:
        raise ValueError("Could not find monthly metal price series in workbook.")

    date_text = f"{latest_month // 100}-{latest_month % 100:02d}"
    return found, date_text


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def fetch_world_bank_monthly_prices() -> tuple[dict, str]:
    """Fetch the World Bank monthly workbook; recheck at most every 6 hours."""
    response = requests.get(WORLD_BANK_MONTHLY_URL, timeout=15)
    response.raise_for_status()
    return _extract_world_bank_prices(response.content)


@st.cache_data(ttl=6 * 60 * 60, show_spinner=False)
def fetch_usd_inr_rate() -> tuple[float, str]:
    """Fetch the latest daily USD/INR reference rate."""
    response = requests.get(USD_INR_URL, timeout=8)
    response.raise_for_status()
    result = response.json()
    return float(result["rates"]["INR"]), str(result["date"])


def refresh_price_file() -> str:
    """Refresh World Bank-covered elements and INR conversions when online."""
    prices = pd.read_csv(PRICE_FILE)
    changes = []

    try:
        monthly_prices, monthly_date = fetch_world_bank_monthly_prices()
        for element, (usd_per_kg, observed_month) in monthly_prices.items():
            mask = prices["element"].eq(element)
            if not mask.any():
                continue
            current_values = prices.loc[mask, "price_date"].astype(str)
            current_month = current_values.str.slice(0, 7).max()
            current_source = str(prices.loc[mask, "source_url"].iloc[0])
            if (
                not current_month
                or observed_month > current_month
                or (
                    observed_month == current_month
                    and "CMO-Historical-Data-Monthly.xlsx" not in current_source
                )
            ):
                prices.loc[mask, "price_usd_per_kg"] = usd_per_kg
                prices.loc[mask, "price_date"] = observed_month
                prices.loc[mask, "price_basis"] = (
                    "World Bank Pink Sheet monthly benchmark, converted to USD/kg"
                )
                prices.loc[mask, "source_url"] = (
                    "https://thedocs.worldbank.org/en/doc/"
                    "74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/"
                    "CMO-Historical-Data-Monthly.xlsx"
                )
                prices.loc[mask, "notes"] = (
                    "Automatically refreshed from the latest available monthly series"
                )
                changes.append(f"{element} ({observed_month})")
    except Exception:
        # Keep the last saved snapshot if the source is temporarily unavailable.
        pass

    try:
        fx_rate, fx_date = fetch_usd_inr_rate()
        existing_fx_date = str(prices["fx_date"].dropna().iloc[0])
        existing_fx_rate = pd.to_numeric(
            prices["usd_to_inr_rate"], errors="coerce"
        ).dropna()
        fx_changed = (
            existing_fx_date != fx_date
            or existing_fx_rate.empty
            or not np.isclose(float(existing_fx_rate.iloc[0]), fx_rate)
        )
        prices["usd_to_inr_rate"] = fx_rate
        prices["fx_date"] = fx_date
        prices["fx_source_url"] = USD_INR_URL
        prices["price_inr_per_kg"] = (
            pd.to_numeric(prices["price_usd_per_kg"], errors="coerce") * fx_rate
        )
        if fx_changed:
            changes.append(f"USD/INR rate ({fx_date})")
    except Exception:
        pass

    if changes:
        temporary_file = PRICE_FILE.with_suffix(".tmp")
        prices.to_csv(temporary_file, index=False)
        temporary_file.replace(PRICE_FILE)
        return "Updated " + ", ".join(changes)
    return "Using saved price snapshot; online refresh was unavailable or had no newer data."


def load_element_prices(csv_path: str) -> pd.DataFrame:
    """Load the dated element price snapshot, preserving blank prices."""
    prices = pd.read_csv(csv_path)
    required = {
        "element", "price_inr_per_kg", "price_date", "source_url", "notes"
    }
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(
            "The raw material price CSV is missing columns: "
            + ", ".join(sorted(missing))
        )
    prices["price_inr_per_kg"] = pd.to_numeric(
        prices["price_inr_per_kg"], errors="coerce"
    )
    return prices


def estimate_raw_material_cost(
    alloy: pd.Series,
    composition_cols: list[str],
    element_prices: pd.DataFrame,
) -> tuple[float, float]:
    """Return priced-element subtotal INR/kg and composition coverage (%)."""
    price_map = element_prices.set_index("element")["price_inr_per_kg"].to_dict()
    midpoint_by_element = {}

    for col in composition_cols:
        if col.endswith("_min_wt_pct"):
            element = col.removesuffix("_min_wt_pct")
            max_col = f"{element}_max_wt_pct"
            if max_col not in alloy.index:
                continue
            low, high = alloy[col], alloy[max_col]
            if pd.isna(low) or pd.isna(high):
                continue
            midpoint_by_element[element] = (float(low) + float(high)) / 2.0

    cost = 0.0
    priced_composition_pct = 0.0
    total_composition_pct = sum(
        max(0.0, value) for value in midpoint_by_element.values()
    )

    for element, midpoint_pct in midpoint_by_element.items():
        price = price_map.get(element)
        if pd.notna(price) and midpoint_pct > 0:
            cost += (midpoint_pct / 100.0) * float(price)
            priced_composition_pct += midpoint_pct

    coverage_pct = (
        100.0 * priced_composition_pct / total_composition_pct
        if total_composition_pct > 0
        else 0.0
    )
    return cost, coverage_pct


def composition_for_display(
    alloy: pd.Series,
    composition_cols: list[str],
) -> pd.DataFrame:
    """Build a table of non-zero composition ranges for one alloy."""
    elements = {}

    for col in composition_cols:
        if col.endswith("_min_wt_pct"):
            symbol = col.removesuffix("_min_wt_pct")
            elements.setdefault(symbol, {})["min"] = alloy[col]

        elif col.endswith("_max_wt_pct"):
            symbol = col.removesuffix("_max_wt_pct")
            elements.setdefault(symbol, {})["max"] = alloy[col]

    rows = []

    for symbol, bounds in elements.items():
        min_value = bounds.get("min", np.nan)
        max_value = bounds.get("max", np.nan)

        if pd.isna(min_value) or pd.isna(max_value):
            continue

        # Omit elements whose minimum and maximum are both zero.
        if float(min_value) == 0 and float(max_value) == 0:
            continue

        rows.append(
            {
                "Element": symbol,
                "Minimum (wt.%)": min_value,
                "Maximum (wt.%)": max_value,
            }
        )

    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Page styling
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    /* Use a consistent, high-contrast app palette regardless of OS theme. */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #eef3f8 !important;
        color: #172b3f !important;
    }

    [data-testid="stHeader"] {
        background-color: #eef3f8 !important;
    }

    [data-testid="stMainBlockContainer"] {
        color: #172b3f !important;
    }

    /* Explicit heading and body text colors prevent theme-dependent contrast. */
    h1, h2, h3, h4, p, label,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: #172b3f;
    }

    .main-title {
        font-size: 2.25rem;
        font-weight: 750;
        color: #12304a !important;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        color: #40566d !important;
        font-size: 1.05rem;
        margin-bottom: 1.3rem;
    }

    .unit-label {
        color: #40566d !important;
        padding-top: 2rem;
        white-space: nowrap;
    }

    /* Keep Streamlit's labels readable even when the browser uses dark mode. */
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stWidgetLabel"] label,
    .stTextInput label,
    .stNumberInput label {
        color: #172b3f !important;
        font-weight: 600 !important;
    }

    /* Light input fields with dark, legible text. */
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {
        background-color: #ffffff !important;
        color: #172b3f !important;
        -webkit-text-fill-color: #172b3f !important;
        border: 1px solid #a9b9c9 !important;
        border-radius: 8px !important;
        caret-color: #12304a !important;
    }

    div[data-baseweb="input"] input::placeholder,
    div[data-baseweb="textarea"] textarea::placeholder {
        color: #66788a !important;
        opacity: 1 !important;
    }

    div[data-baseweb="input"] input:focus,
    div[data-baseweb="textarea"] textarea:focus {
        border-color: #1687c9 !important;
        box-shadow: 0 0 0 2px rgba(22, 135, 201, 0.18) !important;
    }

    /* Replace the default bright-blue info box with a calm, readable panel. */
    [data-testid="stAlert"] {
        background-color: #e1edf5 !important;
        border: 1px solid #c2d5e4 !important;
        color: #263f55 !important;
    }

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] svg {
        color: #263f55 !important;
        fill: #263f55 !important;
    }

    /* Clear primary action with strong contrast in either system theme. */
    [data-testid="stFormSubmitButton"] button,
    [data-testid="stFormSubmitButton"] button p {
        background-color: #176b70 !important;
        color: #ffffff !important;
        border: 1px solid #12585c !important;
        font-weight: 700 !important;
    }

    [data-testid="stFormSubmitButton"] button:hover {
        background-color: #12585c !important;
        border-color: #0e484b !important;
    }

    .result-card {
        background: #e2f0ed;
        color: #173b38;
        border: 1px solid #b9d8d1;
        border-left: 6px solid #258276;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0 1rem 0;
    }

    .result-card strong {
        color: #123b37 !important;
    }

    /* Dark mode: dark page and panels, light controls, high-contrast text. */
    @media (prefers-color-scheme: dark) {
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: #111a24 !important;
            color: #e8eff6 !important;
        }

        [data-testid="stHeader"] {
            background-color: #111a24 !important;
        }

        [data-testid="stMainBlockContainer"] {
            color: #e8eff6 !important;
        }

        h1, h2, h3, h4, p, label,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: #e8eff6;
        }

        .main-title,
        .subtitle {
            color: #e8eff6 !important;
        }

        .unit-label {
            color: #c5d6e5 !important;
        }

        div[data-testid="stWidgetLabel"] p,
        div[data-testid="stWidgetLabel"] label,
        .stTextInput label,
        .stNumberInput label {
            color: #e8eff6 !important;
        }

        /* Style the BaseWeb wrapper as well as its input element. */
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {
            background-color: #f1f5f8 !important;
            border-color: #aab9c7 !important;
        }

        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea {
            background-color: #f1f5f8 !important;
            color: #172b3f !important;
            -webkit-text-fill-color: #172b3f !important;
            border-color: #aab9c7 !important;
            caret-color: #172b3f !important;
        }

        div[data-baseweb="input"] input::placeholder,
        div[data-baseweb="textarea"] textarea::placeholder {
            color: #526579 !important;
            opacity: 1 !important;
        }

        [data-testid="stAlert"] {
            background-color: #203447 !important;
            border-color: #3c5b73 !important;
            color: #edf4fa !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] div,
        [data-testid="stAlert"] svg {
            color: #edf4fa !important;
            fill: #edf4fa !important;
        }

        .result-card {
            background-color: #203b38 !important;
            color: #edf7f4 !important;
            border-color: #3e6c63 !important;
            border-left-color: #58b6a5 !important;
        }

        .result-card strong {
            color: #f2fbf8 !important;
        }

        [data-testid="stDataFrame"] {
            color: #172b3f !important;
        }
    }

    /* Also follow Streamlit's own selected theme when it differs from the OS. */
    :root[data-theme="dark"] .stApp,
    :root[data-theme="dark"] [data-testid="stAppViewContainer"],
    :root[data-theme="dark"] [data-testid="stMain"] {
        background-color: #111a24 !important;
        color: #e8eff6 !important;
    }

    :root[data-theme="dark"] [data-testid="stHeader"] {
        background-color: #111a24 !important;
    }

    :root[data-theme="dark"] h1,
    :root[data-theme="dark"] h2,
    :root[data-theme="dark"] h3,
    :root[data-theme="dark"] h4,
    :root[data-theme="dark"] p,
    :root[data-theme="dark"] label,
    :root[data-theme="dark"] [data-testid="stMarkdownContainer"] p,
    :root[data-theme="dark"] div[data-testid="stWidgetLabel"] p {
        color: #e8eff6 !important;
    }

    :root[data-theme="dark"] .main-title,
    :root[data-theme="dark"] .subtitle {
        color: #e8eff6 !important;
    }

    :root[data-theme="dark"] .unit-label {
        color: #c5d6e5 !important;
    }

    :root[data-theme="dark"] div[data-baseweb="input"] > div,
    :root[data-theme="dark"] div[data-baseweb="base-input"],
    :root[data-theme="dark"] div[data-baseweb="input"] input {
        background-color: #f1f5f8 !important;
        color: #172b3f !important;
        -webkit-text-fill-color: #172b3f !important;
        border-color: #aab9c7 !important;
    }

    :root[data-theme="dark"] [data-testid="stAlert"] {
        background-color: #203447 !important;
        border-color: #3c5b73 !important;
        color: #edf4fa !important;
    }

    :root[data-theme="dark"] [data-testid="stAlert"] p,
    :root[data-theme="dark"] [data-testid="stAlert"] div {
        color: #edf4fa !important;
    }

    :root[data-theme="dark"] .result-card {
        background-color: #203b38 !important;
        color: #edf7f4 !important;
        border-color: #3e6c63 !important;
    }

    :root[data-theme="dark"] .result-card strong {
        color: #f2fbf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

st.markdown(
    '<div class="main-title">Iron Alloy Material Recommender</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    "Enter the application’s required properties to find similar alloys "
    "and view their composition ranges."
    "</div>",
    unsafe_allow_html=True,
)

if not DATA_FILE.exists():
    st.error(
        "Could not find the cleaned dataset. Place "
        "`iron_alloys_revised_for_material_recommendation.csv` "
        "in the same folder as app.py."
    )
    st.stop()

price_refresh_status = refresh_price_file()
st.caption(price_refresh_status)

try:
    dataset = load_dataset(str(DATA_FILE))
    element_prices = load_element_prices(str(PRICE_FILE))
except Exception as exc:
    st.error(f"Could not load the project data files: {exc}")
    st.stop()

property_scales = fit_property_scales(dataset)
composition_columns = get_composition_columns(dataset)


# ------------------------------------------------------------
# Input form
# ------------------------------------------------------------

st.info(
    "You may leave up to 4 of the 12 property inputs blank. "
    "Enter at least 8 properties. Units are shown beside each input."
)

with st.form("recommendation_form"):
    st.subheader("Application requirements")

    property_columns = st.columns(2)
    user_values = {}

    for index, (column, spec) in enumerate(PROPERTY_SPECS.items()):
        with property_columns[index % 2]:
            input_col, unit_col = st.columns([4, 1])

            with input_col:
                raw_value = st.text_input(
                    spec["label"],
                    value="",
                    placeholder="Leave blank if unknown",
                    key=f"property_input_{index}",
                )

            with unit_col:
                st.markdown(
                    f"""
                    <div class="unit-label">
                        {spec["unit"]}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if raw_value.strip() == "":
                user_values[column] = None
            else:
                try:
                    user_values[column] = float(raw_value)
                except ValueError:
                    user_values[column] = "INVALID"

    st.markdown("#### Recommendation count")

    number_to_recommend = st.number_input(
        "How many alloys should be suggested?",
        min_value=1,
        max_value=50,
        value=None,
        step=1,
        placeholder="Enter a number",
        help="The app returns this many of the closest alloy matches.",
    )

    result_order = st.selectbox(
        "Sort these recommendations by",
        [
            "Similarity (closest first)",
            "Approx. raw-material cost (low to high)",
            "Approx. raw-material cost (high to low)",
        ],
        help=(
            "The app first selects the requested number of closest matches, "
            "then orders those matches using this choice."
        ),
    )

    submitted = st.form_submit_button(
        "Find matching alloys",
        type="primary",
        use_container_width=True,
    )


# ------------------------------------------------------------
# Validate input and display ranked results
# ------------------------------------------------------------

if submitted:
    if number_to_recommend is None:
        st.error("Enter how many alloys you want suggested.")
        st.stop()

    invalid_fields = [
        PROPERTY_SPECS[col]["label"]
        for col, value in user_values.items()
        if value == "INVALID"
    ]

    if invalid_fields:
        st.error(
            "Enter a valid number or leave the field blank for: "
            + ", ".join(invalid_fields)
        )
        st.stop()

    entered_count = sum(
        value is not None for value in user_values.values()
    )
    blank_count = len(PROPERTY_SPECS) - entered_count

    if blank_count > 4:
        st.error(
            f"You left {blank_count} properties blank. "
            "At most 4 may be blank, so enter at least 8 properties."
        )
        st.stop()

    try:
        recommendations = rank_alloys(
            df=dataset,
            user_values=user_values,
            scales=property_scales,
            number_to_recommend=int(number_to_recommend),
        )
    except Exception as exc:
        st.error(f"Could not calculate recommendations: {exc}")
        st.stop()

    if recommendations.empty:
        st.warning(
            "No alloys have recorded values for every property you entered. "
            "Try leaving some optional properties blank."
        )
        st.stop()

    cost_results = recommendations.apply(
        lambda alloy: estimate_raw_material_cost(
            alloy,
            composition_columns,
            element_prices,
        ),
        axis=1,
    )
    recommendations["approx_raw_material_cost_inr_per_kg"] = [
        value[0] for value in cost_results
    ]
    recommendations["priced_composition_coverage_pct"] = [
        value[1] for value in cost_results
    ]

    if result_order == "Approx. raw-material cost (low to high)":
        recommendations = recommendations.sort_values(
            "approx_raw_material_cost_inr_per_kg",
            ascending=True,
            na_position="last",
            kind="stable",
        )
    elif result_order == "Approx. raw-material cost (high to low)":
        recommendations = recommendations.sort_values(
            "approx_raw_material_cost_inr_per_kg",
            ascending=False,
            na_position="last",
            kind="stable",
        )
    else:
        recommendations = recommendations.sort_values(
            "similarity_distance",
            ascending=True,
            kind="stable",
        )

    st.subheader("Recommended alloys")
    st.caption(f"Results ordered by: {result_order}.")

    for rank, (_, alloy) in enumerate(
        recommendations.iterrows(),
        start=1,
    ):
        st.markdown(
            f"""
            <div class="result-card">
                <strong>#{rank} — {alloy[NAME_COL]}</strong><br>
                Similarity: {alloy["similarity_percent"]:.1f}%<br>
                Approx. priced-element cost: ₹{alloy["approx_raw_material_cost_inr_per_kg"]:.2f}/kg<br>
                Composition coverage in estimate: {alloy["priced_composition_coverage_pct"]:.2f}%
            </div>
            """,
            unsafe_allow_html=True,
        )

        composition_table = composition_for_display(
            alloy,
            composition_columns,
        )

        if composition_table.empty:
            st.caption("No non-zero composition ranges are available.")
        else:
            st.dataframe(
                composition_table,
                hide_index=True,
                use_container_width=True,
            )

st.markdown(
    "---\n"
    "*Approximate raw-material cost is a priced-elements subtotal in INR/kg, "
    "calculated using midpoint composition values.*\n\n"
    "*Price references: [World Bank Pink Sheet monthly data]"
    "(https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx) "
    "is checked automatically when the app loads (with a six-hour cache) for "
    "Al, Cu, Pb, Ni, Sn, and Zn. [SMM chromium benchmark]"
    "(https://www-old.metal.com/Chromium/) (19 Nov 2026) and [ferrous scrap "
    "benchmark](https://commodityscope.com/prices/ferrous-scrap) (17 Nov 2026; "
    "Fe proxy) remain dated snapshots. USD prices are converted using the "
    "[Frankfurter USD/INR reference rate](https://api.frankfurter.app/latest?from=USD&to=INR); "
    "elements without a price are excluded from the estimate.*"
)
