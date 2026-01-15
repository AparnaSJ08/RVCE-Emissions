import streamlit as st
import numpy as np
import pandas as pd
from streamlit_folium import st_folium

from fetchLST import initialize_ee, fetch_lst
from anomaly import analyze_anomalies, calculate_emission_score, compute_basic_stats, download_npy
from folium_map import create_map

st.set_page_config(page_title="RVCE Emissions Dashboard", layout="wide")

# ----------------------------------------------------------
# Department Coordinates
# ----------------------------------------------------------
DEPARTMENTS = {
    "Mechanical": (12.923824, 77.498915),
    "Chemical": (12.926252, 77.499187),
    "Civil": (12.924818, 77.498150),
    "ECE": (12.925735, 77.499716),
    "EEE": (12.925470, 77.500150),
    "Telecom": (12.925910, 77.500425),
    "IEM": (12.924510, 77.499470),
    "Aerospace": (12.926530, 77.498620),
    "ISE": (12.926160, 77.497960),
    "CSE": (12.926930, 77.498920),
    "Canteen (Big Mingos)": (12.924260, 77.497450),
    "Admin Block": (12.924905, 77.499910),
}

# ----------------------------------------------------------
# Persistent Analysis Results
# ----------------------------------------------------------
if "results" not in st.session_state:
    st.session_state.results = None

# ----------------------------------------------------------
# Sidebar: Earth Engine Setup
# ----------------------------------------------------------
with st.sidebar.expander("Earth Engine Settings"):
    sa_email = st.text_input("Service Account Email (optional)")
    key_file = st.text_input("Key file path", value="key.json")
    project = st.text_input("Project ID (optional)")
    radius_m = st.slider("Sampling Radius (meters)", 150, 600, 300, 50)

if st.sidebar.button("Initialize Earth Engine"):
    try:
        if sa_email:
            initialize_ee(service_account_email=sa_email, key_file=key_file, project=project)
        else:
            initialize_ee()
        st.sidebar.success("Earth Engine Initialized")
    except Exception as e:
        st.sidebar.error(f"Error initializing EE: {e}")

# ----------------------------------------------------------
# Sidebar: Department Selection
# ----------------------------------------------------------
with st.sidebar:
    st.header("RVCE Departments")
    dept_name = st.selectbox("Department", list(DEPARTMENTS.keys()))
    lat, lon = DEPARTMENTS[dept_name]
    run_btn = st.button("Analyze Department")

# ----------------------------------------------------------
# Main: If user runs analysis
# ----------------------------------------------------------
if run_btn:
    try:
        with st.spinner("Fetching satellite LST data…"):
            npy_url = fetch_lst(lat, lon, radius_m=radius_m, start_days=60)

        with st.spinner("Processing and analyzing…"):
            lst_array = download_npy(npy_url)
            arr, anomaly_idx = analyze_anomalies(lst_array)
            stats = compute_basic_stats(arr)
            score = calculate_emission_score(arr, anomaly_idx)

        # Store results persistently
        st.session_state.results = {
            "dept_name": dept_name,
            "lat": lat,
            "lon": lon,
            "arr": arr,
            "anomaly_idx": anomaly_idx,
            "stats": stats,
            "score": score,
            "radius_m": radius_m
        }

        st.success("Analysis complete!")

    except Exception as e:
        st.error(f"Error: {e}")

# ----------------------------------------------------------
# Display persistent map + metrics (ONLY if results exist)
# ----------------------------------------------------------
if st.session_state.results:
    res = st.session_state.results

    # ---- MAP (Persistent) ----
    m = create_map(
        res["lat"],
        res["lon"],
        res["arr"],
        res["anomaly_idx"],
        radius_m=res["radius_m"]
    )
    st_folium(m, width=900, height=700)

    # ---- METRICS ----
    st.subheader(f"Analysis Summary — {res['dept_name']}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Hotspot Count", len(res["anomaly_idx"]))
    col2.metric("Max LST (°C)", f"{res['stats']['max']:.2f}")
    col3.metric("Min LST (°C)", f"{res['stats']['min']:.2f}")
    col4.metric("Mean LST (°C)", f"{res['stats']['mean']:.2f}")
    st.markdown(f"### Emission Score: **{res['score']}**")

# ----------------------------------------------------------
# Comparison Table
# ----------------------------------------------------------
st.header("📊 Department Comparison Table")

if st.checkbox("Show comparison table"):
    rows = []
    progress = st.progress(0)
    total = len(DEPARTMENTS)

    for i, (name, (dlat, dlon)) in enumerate(DEPARTMENTS.items()):
        try:
            url = fetch_lst(dlat, dlon, radius_m=radius_m, start_days=60)
            arr = download_npy(url)
            _, idx = analyze_anomalies(arr)
            stats = compute_basic_stats(arr)
            score = calculate_emission_score(arr, idx)

            rows.append({
                "Department": name,
                "Mean LST": round(stats["mean"], 2),
                "Max LST": round(stats["max"], 2),
                "Min LST": round(stats["min"], 2),
                "Hotspot Count": len(idx),
                "Emission Score": score,
            })

        except:
            rows.append({
                "Department": name,
                "Mean LST": None,
                "Max LST": None,
                "Min LST": None,
                "Hotspot Count": None,
                "Emission Score": None,
            })

        progress.progress((i + 1) / total)

    df = pd.DataFrame(rows)
    st.dataframe(df)

    if df["Emission Score"].notna().any():
        # Find all departments with max emission score
        max_score = df["Emission Score"].max()
        top_depts = df[df["Emission Score"] == max_score]["Department"].tolist()
        
        # Find all departments with min emission score
        min_score = df["Emission Score"].min()
        low_depts = df[df["Emission Score"] == min_score]["Department"].tolist()
        
        st.write(f"🔥 **Highest-emitting department(s)**: {', '.join(top_depts)}")
        st.write(f"🧊 **Lowest-emitting department(s)**: {', '.join(low_depts)}")