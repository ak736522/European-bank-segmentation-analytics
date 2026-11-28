from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="European Banking Churn Analytics", page_icon="🏦", layout="wide")

@st.cache_data
def load_data():
    if Path("Segmented_European_Bank_Customers.csv").exists():
        df = pd.read_csv("Segmented_European_Bank_Customers.csv")
    else:
        raw = "European_Bank (1).csv" if Path("European_Bank (1).csv").exists() else "European_Bank.csv"
        raw_df = pd.read_csv(raw).drop_duplicates()
        df = raw_df.drop(columns=[c for c in ["Year", "CustomerId", "Surname"] if c in raw_df.columns])
        df["Age_Segment"] = pd.cut(df["Age"], bins=[0, 29, 45, 60, 120], labels=["<30", "30-45", "46-60", "60+"])
        df["Credit_Band"] = pd.cut(df["CreditScore"], bins=[0, 579, 699, 900], labels=["Low (<580)", "Medium (580-699)", "High (700+)"])
        df["Tenure_Group"] = pd.cut(df["Tenure"], bins=[-1, 2, 6, 15], labels=["New (0-2 Yrs)", "Mid-Term (3-6 Yrs)", "Long-Term (7-10 Yrs)"])
        df["Balance_Segment"] = np.where(df["Balance"] == 0, "Zero-Balance", np.where(df["Balance"] <= 100000, "Low-Balance", "High-Balance"))
    df["Exited"] = df["Exited"].astype(int)
    df["IsActiveMember"] = df["IsActiveMember"].astype(int)
    df["Churn_Label"] = df["Exited"].map({1: "Churned", 0: "Retained"})
    df["Activity_Label"] = df["IsActiveMember"].map({1: "Active", 0: "Inactive"})
    return df

df = load_data()
st.sidebar.title("Segment Filters")
sel_geo = st.sidebar.multiselect("Geography", sorted(df["Geography"].dropna().unique()), default=sorted(df["Geography"].dropna().unique()))
sel_age = st.sidebar.multiselect("Age Segment", sorted(df["Age_Segment"].dropna().astype(str).unique()), default=sorted(df["Age_Segment"].dropna().astype(str).unique()))
sel_bal = st.sidebar.multiselect("Balance Segment", sorted(df["Balance_Segment"].dropna().astype(str).unique()), default=sorted(df["Balance_Segment"].dropna().unique()))
sel_act = st.sidebar.multiselect("Activity", ["Active", "Inactive"], default=["Active", "Inactive"])

f = df[
    df["Geography"].isin(sel_geo)
    & df["Age_Segment"].astype(str).isin(sel_age)
    & df["Balance_Segment"].astype(str).isin(sel_bal)
    & df["Activity_Label"].isin(sel_act)
].copy()

st.title("Customer Segmentation & Churn Pattern Analytics")
if f.empty:
    st.warning("No matching rows.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Overall Churn Rate", f"{f['Exited'].mean()*100:.2f}%")
hv_mask = f["Balance_Segment"] == "High-Balance"
c2.metric("High-Value Churn", f"{f.loc[hv_mask, 'Exited'].mean()*100:.2f}%" if hv_mask.any() else "N/A")
geo_r = f.groupby("Geography")["Exited"].mean() * 100
c3.metric("Top Churn Country", f"{geo_r.idxmax()} ({geo_r.max():.1f}%)" if not geo_r.empty else "N/A")
c4.metric("Balance at Risk", f"€{f.loc[f['Exited']==1, 'Balance'].sum()/1e6:.2f}M")

t1, t2, t3 = st.tabs(["Geography & Age", "High-Value Explorer", "Drill-Down"])
with t1:
    geo_df = f.groupby("Geography", as_index=False).agg(Churn=("Exited", lambda s: round(s.mean() * 100, 2)))
    st.plotly_chart(px.bar(geo_df, x="Geography", y="Churn", title="Churn % by Geography"), use_container_width=True)
    age_df = f.groupby("Age_Segment", as_index=False, observed=False).agg(Churn=("Exited", lambda s: round(s.mean() * 100, 2)))
    st.plotly_chart(px.bar(age_df, x="Age_Segment", y="Churn", title="Churn % by Age"), use_container_width=True)
with t2:
    st.plotly_chart(px.scatter(f.sample(min(1500, len(f)), random_state=42), x="Balance", y="EstimatedSalary", color="Churn_Label", title="Balance vs Estimated Salary"), use_container_width=True)
    st.dataframe(f.groupby("Churn_Label")[["Age", "Balance", "EstimatedSalary", "Tenure"]].mean().round(2), use_container_width=True)
with t3:
    dim = st.selectbox("Dimension", ["Geography", "Age_Segment", "Balance_Segment", "Tenure_Group", "Credit_Band", "Gender"])
    rows = []
    for k, grp in f.groupby(dim, observed=False):
        rows.append({
            dim: str(k),
            "Customers": len(grp),
            "Churn_Pct": round(grp["Exited"].mean() * 100, 2),
            "Balance_at_Risk": round(grp.loc[grp["Exited"] == 1, "Balance"].sum(), 2),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
