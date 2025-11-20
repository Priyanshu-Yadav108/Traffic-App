# streamlit_traffic_app.py
# City Mobility & Pollution Insights Platform
# Save this file and run: streamlit run streamlit_traffic_app.py

"""
Features included:
- Load CSV (default path or upload)
- Clean data (normalize columns, drop duplicates, handle missing values)
- Time parsing and transforms (datetime, hour, weekday, month, week)
- String manipulation & feature extraction
- Regression (linear regression to predict pollution from traffic/weather)
- Data wrangling & combining (merge uploaded files, group/aggregate)
- Feature engineering (rolling means, lag features)
- Pivoting & reshaping (hour x area heatmap)
- Visualizations (Altair + Streamlit charts)
- Pages answering image questions (computed from data):
    1. How do traffic patterns relate to pollution?
    2. Does rain reduce traffic but not pollution?
    3. Which time of the day & area is worst?
- Save & retrieve cleaned data to MongoDB (configured via Streamlit secrets)

Requirements:
- Python 3.9+
- pip install streamlit pandas numpy scikit-learn altair pymongo python-dateutil

Secrets for MongoDB (set in Streamlit Cloud or .streamlit/secrets.toml):

["mongodb"]
uri = "your_mongodb_connection_uri_here"
database = "traffic_db"
collection = "cleaned_data"

Replace the URI with your MongoDB connection string. If you run locally you can instead set env vars:
- MONGODB_URI
- MONGODB_DB
- MONGODB_COLLECTION

"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import altair as alt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from pymongo import MongoClient
import os

st.set_page_config(page_title="City Mobility & Pollution Insights", layout="wide")

# ---------- Constants ----------
DEFAULT_CSV = '/mnt/data/ca259b19-3549-49e7-bd40-447a74dd514d-project3-traffic-raw-dataset.csv'

# ---------- Helpers ----------
@st.cache_data
def load_csv_from_path(path: str):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed to read CSV at {path}: {e}")
        return None

@st.cache_data
def read_uploaded(uploaded_file):
    try:
        return pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Failed to read uploaded CSV: {e}")
        return None

@st.cache_data
def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Normalize column names
    df.columns = [str(c).strip().lower().replace(' ', '_') for c in df.columns]

    # Drop fully duplicate rows
    df = df.drop_duplicates()

    # Convert common NA tokens to np.nan
    df = df.replace(['na', 'n/a', 'none', 'null', ''], np.nan)

    # Trim string columns
    obj_cols = df.select_dtypes(include='object').columns.tolist()
    for c in obj_cols:
        df[c] = df[c].astype(str).str.strip()
        # convert numeric-like strings
        try:
            df[c] = pd.to_numeric(df[c].str.replace(',', ''), errors='ignore')
        except Exception:
            pass

    return df

@st.cache_data
def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Heuristics to find datetime
    datetime_candidates = [c for c in df.columns if any(k in c for k in ['date', 'time', 'timestamp'])]
    parsed = False
    for c in datetime_candidates:
        try:
            dt = pd.to_datetime(df[c], errors='coerce')
            if dt.notna().sum() > 0:
                df['datetime'] = dt
                parsed = True
                break
        except Exception:
            continue

    # If no single column, try combine date + time
    if not parsed and 'date' in df.columns and 'time' in df.columns:
        try:
            df['datetime'] = pd.to_datetime(df['date'].astype(str) + ' ' + df['time'].astype(str), errors='coerce')
            parsed = df['datetime'].notna().sum() > 0
        except Exception:
            parsed = False

    if not parsed:
        # give user ability to choose columns later; return with no datetime
        return df

    df['date'] = df['datetime'].dt.date
    df['hour'] = df['datetime'].dt.hour
    df['weekday'] = df['datetime'].dt.day_name()
    df['month'] = df['datetime'].dt.month
    df['week'] = df['datetime'].dt.isocalendar().week
    df['is_weekend'] = df['weekday'].isin(['Saturday', 'Sunday'])
    return df

@st.cache_data
def detect_columns(df: pd.DataFrame):
    cols = df.columns.tolist()
    detection = {}
    detection['pollution'] = [c for c in cols if any(k in c for k in ['pm2', 'pm25', 'pm_25', 'pm_2'])]
    detection['no2'] = [c for c in cols if 'no2' in c]
    detection['co'] = [c for c in cols if c == 'co' or 'co2' in c]
    detection['traffic'] = [c for c in cols if any(k in c for k in ['traffic', 'vehicle', 'vehicles', 'count', 'flow'])]
    detection['mode'] = [c for c in cols if any(k in c for k in ['mode', 'transport', 'vehicle_type'])]
    detection['area'] = [c for c in cols if any(k in c for k in ['area', 'location', 'zone', 'site'])]
    detection['weather'] = [c for c in cols if any(k in c for k in ['temp', 'temperature', 'rain', 'precip', 'humidity', 'wind'])]
    detection['datetime_candidates'] = [c for c in cols if any(k in c for k in ['date', 'time', 'timestamp'])]
    return detection

# MongoDB helpers
def get_mongo_client():
    uri = None
    # first try streamlit secrets
    try:
        uri = st.secrets.get('mongodb', {}).get('uri')
        dbn = st.secrets.get('mongodb', {}).get('database')
        colln = st.secrets.get('mongodb', {}).get('collection')
    except Exception:
        uri = None
        dbn = None
        colln = None

    # fallback to env vars
    if uri is None:
        uri = os.environ.get('MONGODB_URI')
        dbn = os.environ.get('MONGODB_DB', 'traffic_db')
        colln = os.environ.get('MONGODB_COLLECTION', 'cleaned_data')

    if not uri:
        return None, None, None

    client = MongoClient(uri)
    return client, dbn, colln

def save_df_to_mongo(df: pd.DataFrame, replace: bool = False):
    client, dbn, colln = get_mongo_client()
    if client is None:
        st.warning('MongoDB URI not configured. Set st.secrets or env vars to enable saving to MongoDB.')
        return False
    db = client[dbn]
    col = db[colln]
    if replace:
        col.delete_many({})
    records = df.replace({np.nan: None}).to_dict(orient='records')
    if records:
        col.insert_many(records)
    return True

def load_df_from_mongo(limit=10000):
    client, dbn, colln = get_mongo_client()
    if client is None:
        st.warning('MongoDB URI not configured. Set st.secrets or env vars to enable loading from MongoDB.')
        return None
    db = client[dbn]
    col = db[colln]
    docs = list(col.find().limit(limit))
    if not docs:
        return pd.DataFrame()
    # drop _id
    for d in docs:
        d.pop('_id', None)
    return pd.DataFrame(docs)

# ---------- App UI ----------
st.title('City Mobility & Pollution Insights — Full Pipeline with MongoDB')

with st.sidebar:
    st.header('Data input')
    uploaded = st.file_uploader('Upload CSV(s) (you can upload multiple)', type=['csv'], accept_multiple_files=True)
    use_default = st.checkbox('Use default CSV on server', value=True if not uploaded else False)
    st.markdown('---')
    st.header('MongoDB (optional)')
    st.write('Configure MongoDB via Streamlit secrets or environment variables.')
    if st.button('Test MongoDB connection'):
        client, dbn, colln = get_mongo_client()
        if client is None:
            st.error('MongoDB not configured or URI missing.')
        else:
            try:
                client.admin.command('ping')
                st.success(f'Connected to MongoDB database: {dbn}, collection: {colln}')
            except Exception as e:
                st.error(f'Failed to connect to MongoDB: {e}')

    st.markdown('---')
    st.header('Pages')
    page = st.radio('Choose page', ['Load & Clean', 'Overview & Questions', 'Mode of Transport Insights', 'Weather Impact Analysis', 'Regression & Features', 'Pivot & Reshape', 'MongoDB'])

# Load data
if uploaded:
    # merge multiple uploads
    dfs = [read_uploaded(f) for f in uploaded]
    df = pd.concat([d for d in dfs if d is not None], ignore_index=True)
elif use_default and Path(DEFAULT_CSV).exists():
    df = load_csv_from_path(DEFAULT_CSV)
else:
    st.info('Upload one or more CSV files or toggle "Use default CSV" to use the file on the server.')
    df = None

if df is None:
    st.stop()

st.write('Raw data preview:')
st.dataframe(df.head(100))

detect = detect_columns(df)
st.sidebar.markdown('**Detected columns (heuristics)**')
for k, v in detect.items():
    st.sidebar.write(f'{k}: {v}')

# Provide cleaning controls
if st.button('Run full cleaning pipeline'):
    df = basic_cleaning(df)
    df = parse_datetime(df)
    st.success('Cleaning & datetime parsing complete')

# Allow manual steps
if st.checkbox('Show cleaned preview (run after cleaning)'):
    st.dataframe(df.head(200))

# ---------- Pages ----------

# Helper: find best column
def choose_col(candidates, label):
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    return st.selectbox(label, candidates)

poll_col = choose_col(detect['pollution'], 'Select pollution column (if multiple)')
traffic_col = choose_col(detect['traffic'], 'Select traffic column (if multiple)')
area_col = choose_col(detect['area'], 'Select area/location column (if multiple)')
mode_col = choose_col(detect['mode'], 'Select mode-of-transport column (if multiple)')
weather = detect['weather']

if page == 'Load & Clean':
    st.header('Load & Clean')
    st.write('Steps applied: basic cleaning and datetime parsing (use the button in main area).')
    if st.button('Save cleaned dataset to MongoDB (replace collection)'):
        ok = save_df_to_mongo(df, replace=True)
        if ok:
            st.success('Saved cleaned dataset to MongoDB')

    st.markdown('Download cleaned CSV:')
    st.download_button('Download CSV', df.to_csv(index=False).encode('utf-8'), file_name='cleaned_dataset.csv')


elif page == 'Overview & Questions':
    st.header('Traffic & Pollution Overview — Automatic answers to image questions')

    st.subheader('High level time-series')
    if 'datetime' in df.columns:
        ts_df = df.set_index('datetime').sort_index()
        # Build aggregated series
        agg_cols = {}
        if poll_col:
            agg_cols['pollution'] = poll_col
        if traffic_col:
            agg_cols['traffic'] = traffic_col

        if agg_cols:
            agg = ts_df.resample('D').agg({v: 'mean' for v in agg_cols.values()}).dropna(how='all')
            st.line_chart(agg)
        else:
            st.info('No pollution or traffic columns detected for time series.')
    else:
        st.warning('No datetime column parsed. Use cleaning pipeline to parse datetime.')

    st.markdown('---')
    st.subheader('Answering the questions from the image')
    # Question 1: How do traffic patterns relate to pollution?
    st.write('**1) How do traffic patterns relate to pollution?**')
    if poll_col and traffic_col and 'datetime' in df.columns:
        tmp = df[[ 'datetime', traffic_col, poll_col, area_col if area_col else None ]].dropna()
        # correlation overall
        corr = tmp[traffic_col].corr(tmp[poll_col])
        st.write(f'Overall Pearson correlation between `{traffic_col}` and `{poll_col}`: **{corr:.3f}**')
        # show scatter by area if available
        if area_col:
            st.write('Scatter sample (traffic vs pollution) colored by area:')
            c = alt.Chart(tmp.sample(min(len(tmp), 2000))).mark_circle(size=40).encode(
                x=traffic_col+':Q',
                y=poll_col+':Q',
                color=area_col+':N',
                tooltip=['datetime', traffic_col, poll_col, area_col]
            ).interactive()
            st.altair_chart(c, use_container_width=True)
        else:
            c = alt.Chart(tmp.sample(min(len(tmp), 2000))).mark_circle(size=40).encode(
                x=traffic_col+':Q',
                y=poll_col+':Q',
                tooltip=['datetime', traffic_col, poll_col]
            ).interactive()
            st.altair_chart(c, use_container_width=True)
        st.write('Interpretation: Positive correlation suggests higher traffic is associated with higher pollution; negative or weak correlation suggests other sources or meteorological influence.')
    else:
        st.warning('Need both a pollution column and traffic column and parsed datetime to compute relationship.')

    st.markdown('---')
    # Question 2: Does rain reduce traffic but not pollution?
    st.write('**2) Does rain reduce traffic but not pollution?**')
    rain_cols = [c for c in weather_cols if any(k in c for k in ['rain', 'precip'])]
    if rain_cols and traffic_col and poll_col and 'datetime' in df.columns:
        rain = rain_cols[0]
        tmp = df.dropna(subset=[rain, traffic_col, poll_col])
        # compare means when raining vs not raining
        raining = tmp[tmp[rain] > 0]
        not_raining = tmp[tmp[rain] == 0]
        st.write(f'Using `{rain}` as rain/precip column. Samples raining: {len(raining)}, not raining: {len(not_raining)}')
        if len(raining) > 10 and len(not_raining) > 10:
            mean_traffic_rain = raining[traffic_col].mean()
            mean_traffic_norain = not_raining[traffic_col].mean()
            mean_poll_rain = raining[poll_col].mean()
            mean_poll_norain = not_raining[poll_col].mean()
            st.write(f'Mean traffic when raining: {mean_traffic_rain:.2f}, when not raining: {mean_traffic_norain:.2f}')
            st.write(f'Mean pollution when raining: {mean_poll_rain:.2f}, when not raining: {mean_poll_norain:.2f}')
            st.write('Interpretation: If traffic decreases in rain but pollution does not decrease significantly, other pollution sources or atmospheric conditions may dominate.')
        else:
            st.warning('Not enough samples for a robust comparison.')
    else:
        st.warning('Rain/precipitation column not found or traffic/pollution columns missing.')

    st.markdown('---')
    # Question 3: Which time of day & area is worst?
    st.write('**3) Which time of the day & area is worst?**')
    if poll_col and 'hour' in df.columns and area_col:
        grp = df.groupby([area_col, 'hour'])[poll_col].mean().reset_index()
        worst = grp.sort_values(by=poll_col, ascending=False).head(10)
        st.write('Top 10 area-hour combinations with highest average pollution:')
        st.dataframe(worst)
        # heatmap
        pivot = grp.pivot(index='hour', columns=area_col, values=poll_col)
        st.write('Hour x Area heatmap (pollution)')
        heat = alt.Chart(pivot.reset_index().melt('hour')).mark_rect().encode(
            x='hour:O',
            y='variable:N',
            color='value:Q'
        ).interactive()
        st.altair_chart(heat, use_container_width=True)
    else:
        st.warning('Need pollution column, parsed hour column and area column to compute worst time/area.')


elif page == 'Mode of Transport Insights':
    st.header('Mode of Transport Insights')
    if not mode_col:
        st.warning('Mode-of-transport column not detected. Provide data or rename column to include "mode" or "transport"')
    else:
        st.write(f'Analyzing `{mode_col}`')
        counts = df[mode_col].value_counts().reset_index()
        counts.columns = [mode_col, 'count']
        st.bar_chart(counts.set_index(mode_col))
        if 'datetime' in df.columns:
            trend = df.groupby([pd.Grouper(key='datetime', freq='D'), mode_col]).size().reset_index(name='count')
            chart = alt.Chart(trend).mark_line().encode(x='datetime:T', y='count:Q', color=mode_col+':N').interactive()
            st.altair_chart(chart, use_container_width=True)


elif page == 'Weather Impact Analysis':
    st.header('Weather Impact Analysis')
    if not weather:
        st.warning('No weather columns detected. Look for columns like temp, rain, precip, humidity.')
    else:
        st.write('Detected weather columns:', weather)
        for wc in weather:
            if poll_col and wc in df.columns:
                sample = df.dropna(subset=[wc, poll_col])
                if len(sample) > 10:
                    st.write(f'Scatter: {wc} vs {poll_col}')
                    c = alt.Chart(sample.sample(min(len(sample), 2000))).mark_circle(size=40).encode(x=wc+':Q', y=poll_col+':Q', tooltip=['datetime', wc, poll_col]).interactive()
                    st.altair_chart(c, use_container_width=True)


elif page == 'Regression & Features':
    st.header('String manipulation, Regression & Feature Engineering')
    st.write('Create features and run a linear regression to predict pollution.')
    if not poll_col:
        st.warning('No pollution column detected.')
    else:
        st.write(f'Using target: `{poll_col}`')
        # Candidate predictors
        candidate_cols = [c for c in df.columns if c not in [poll_col, 'datetime'] and (np.issubdtype(df[c].dtype, np.number) or df[c].nunique() < 1000)]
        selected = st.multiselect('Select predictor columns (numeric or low-cardinality categorical)', candidate_cols, default=candidate_cols[:5])
        if st.button('Run regression with selected predictors'):
            work = df.dropna(subset=[poll_col] + selected)
            if work.empty:
                st.error('Not enough data after dropping NA for selected columns.')
            else:
                X = pd.get_dummies(work[selected], drop_first=True)
                y = work[poll_col]
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = LinearRegression()
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                r2 = r2_score(y_test, preds)
                rmse = mean_squared_error(y_test, preds, squared=False)
                st.write('R2:', r2)
                st.write('RMSE:', rmse)
                coefs = pd.Series(model.coef_, index=X.columns).sort_values(key=abs, ascending=False)
                st.write('Top coefficients')
                st.dataframe(coefs.head(30))

        st.markdown('Feature engineering suggestions:')
        st.write('- Rolling averages for pollution and traffic (1h, 6h, 24h)')
        st.write('- Lag features for traffic / pollution to capture delayed effects')
        if st.button('Create rolling features (1h,6h,24h) for detected numeric cols'):
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            rolled = df.sort_values('datetime').set_index('datetime')
            for col in num_cols:
                rolled[f'{col}_roll_1h'] = rolled[col].rolling('1H').mean()
                rolled[f'{col}_roll_6h'] = rolled[col].rolling('6H').mean()
                rolled[f'{col}_roll_24h'] = rolled[col].rolling('24H').mean()
            rolled = rolled.reset_index()
            st.success('Created rolling features — displayed head below')
            st.dataframe(rolled.head())


elif page == 'Pivot & Reshape':
    st.header('Pivoting & Reshaping')
    if 'hour' not in df.columns:
        st.warning('Hour not found. Parse datetime first.')
    elif not area_col:
        st.warning('Area/Location column not detected.')
    else:
        metric = st.selectbox('Select metric to aggregate', [traffic_col if traffic_col else None, poll_col if poll_col else None], index=0)
        if metric:
            pivot = df.groupby([area_col, 'hour'])[metric].mean().reset_index()
            st.write('Pivot table (hour x area)')
            pivot_table = pivot.pivot(index='hour', columns=area_col, values=metric).fillna(0)
            st.dataframe(pivot_table)
            pivot_long = pivot
            chart = alt.Chart(pivot_long).mark_rect().encode(x='hour:O', y=area_col+':N', color=metric+':Q').interactive()
            st.altair_chart(chart, use_container_width=True)


elif page == 'MongoDB':
    st.header('MongoDB: Save & Load cleaned datasets')
    st.write('Use this page to push cleaned data to MongoDB and load it back.')
    if st.button('Save current dataframe to MongoDB (append)'):
        ok = save_df_to_mongo(df, replace=False)
        if ok:
            st.success('Saved to MongoDB')
    if st.button('Load dataframe from MongoDB (limit 10000)'):
        loaded = load_df_from_mongo()
        if loaded is not None:
            st.write('Loaded from MongoDB — preview')
            st.dataframe(loaded.head())

# End

