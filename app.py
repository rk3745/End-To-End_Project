from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "CAR DETAILS FROM CAR DEKHO.csv"
MODEL_PATH = BASE_DIR / "car_model.pkl"

st.set_page_config(page_title="AutoMind AI | Car Price Predictor", page_icon="🚘", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
.stApp {
 background: radial-gradient(circle at 10% 5%,#22205a 0,transparent 28%),
             radial-gradient(circle at 90% 15%,#073b55 0,transparent 25%),
             linear-gradient(135deg,#070a16,#0c1228 55%,#090d1b);
 color:#f4f7ff; font-family:'DM Sans',sans-serif;
}
.block-container{max-width:1180px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;color:#f4f7ff}
.hero{padding:30px;border:1px solid #343c75;border-radius:24px;
 background:linear-gradient(110deg,rgba(22,29,68,.96),rgba(10,28,48,.92));
 box-shadow:0 0 38px #4d55ff22;margin-bottom:22px}
.eyebrow{color:#43dcff;font-size:11px;font-weight:700;letter-spacing:3px}
.hero-title{font:700 clamp(32px,5vw,50px) 'Space Grotesk';line-height:1.08;margin:10px 0}
.gradient{background:linear-gradient(90deg,#39dcff,#a17bff);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.hero-sub{color:#aebbd9;max-width:650px;font-size:15px}
.panel{background:rgba(17,24,50,.84);border:1px solid #394477;border-radius:20px;padding:22px}
.panel-title{font:700 20px 'Space Grotesk';color:#f4f7ff}
.muted{color:#9eaccb;font-size:13px;margin:5px 0 16px}
[data-testid="stWidgetLabel"] p{color:#e3eaff!important;font-weight:600}
div[data-baseweb="select"]>div,div[data-baseweb="input"]>div{
 background:#0a1025!important;border:1px solid #424e88!important;border-radius:11px!important}
div[data-baseweb="select"] span,div[data-baseweb="input"] input{color:#f4f7ff!important}
.stButton>button{width:100%;border:0;border-radius:12px;padding:13px 16px;
 color:#07101d;font-weight:800;background:linear-gradient(100deg,#39dcff,#9874ff)}
.stButton>button:hover{box-shadow:0 0 28px #6d83ff88;transform:translateY(-1px)}
.stat{background:#111a36;border:1px solid #343f75;border-radius:14px;padding:14px}
.stat small{color:#9eaccb;letter-spacing:1px;text-transform:uppercase}
.stat strong{display:block;color:#f5f7ff;font:700 19px 'Space Grotesk';margin-top:5px}
.result{background:linear-gradient(120deg,#10364b,#29204e);border:1px solid #42d9ff88;
 border-radius:18px;padding:22px;margin-top:16px;box-shadow:0 0 30px #39dcff22}
.result small{color:#a2efff;letter-spacing:2px;font-weight:700}
.price{font:700 clamp(32px,4vw,44px) 'Space Grotesk';color:white;margin:8px 0}
.note,.footer{color:#aab8d5;font-size:12px}
.footer{text-align:center;margin-top:35px;color:#7886a9}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset file not found: {DATA_PATH.name}. Keep it beside app.py.")
    data = pd.read_csv(DATA_PATH)
    required = ["name","year","selling_price","km_driven","fuel","seller_type","transmission","owner"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return data[required].drop_duplicates().dropna().reset_index(drop=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("car_model.pkl not found. Save your trained model beside app.py.")
    return joblib.load(MODEL_PATH)

try:
    df = load_data()
    model = load_model()
except Exception as exc:
    st.error(str(exc))
    st.stop()

if df.empty:
    st.error("No usable rows found in the dataset.")
    st.stop()

brands = sorted(df["name"].astype(str).str.split().str[0].unique())
brand_count = len(brands)

st.markdown("""
<div class="hero">
 <div class="eyebrow">✦ INTELLIGENT AUTOMOTIVE VALUATION</div>
 <div class="hero-title">Your Car.<br><span class="gradient">Priced by AI.</span></div>
 <div class="hero-sub">Discover an estimated resale value in seconds. Enter your vehicle details and let the machine-learning model do the analysis.</div>
</div>
""", unsafe_allow_html=True)

s1,s2,s3 = st.columns(3)
for col, label, value in [
    (s1,"VEHICLES IN DATASET",f"{len(df):,}"),
    (s2,"CAR BRANDS",f"{brand_count:,}"),
    (s3,"PREDICTION ENGINE","ML POWERED")
]:
    with col:
        st.markdown(f'<div class="stat"><small>{label}</small><strong>{value}</strong></div>',unsafe_allow_html=True)

st.write("")
form_col, info_col = st.columns([1.3,0.85],gap="large")

with form_col:
    st.markdown('<div class="panel"><div class="panel-title">01 / Vehicle configuration</div><div class="muted">Select your vehicle specifications.</div>',unsafe_allow_html=True)
    brand = st.selectbox("Car brand",brands)
    brand_df = df[df["name"].astype(str).str.split().str[0] == brand]
    car_name = st.selectbox("Car model",sorted(brand_df["name"].astype(str).unique()))
    a,b = st.columns(2)
    with a:
        years = sorted(pd.to_numeric(df["year"],errors="coerce").dropna().astype(int).unique(),reverse=True)
        year = st.selectbox("Manufacturing year",years)
    with b:
        max_km = int(pd.to_numeric(df["km_driven"],errors="coerce").max())
        km = st.number_input("Kilometres driven",min_value=0,max_value=max(1,max_km),value=min(50000,max_km),step=1000)
    c,d = st.columns(2)
    with c:
        fuel = st.selectbox("Fuel type",sorted(df["fuel"].astype(str).unique()))
        seller = st.selectbox("Seller type",sorted(df["seller_type"].astype(str).unique()))
    with d:
        transmission = st.selectbox("Transmission",sorted(df["transmission"].astype(str).unique()))
        owner = st.selectbox("Ownership history",sorted(df["owner"].astype(str).unique()))
    st.markdown("</div>",unsafe_allow_html=True)

with info_col:
    st.markdown("""
    <div class="panel">
      <div class="panel-title">02 / AI valuation</div>
      <div class="muted">A machine-learning estimate based on the supplied used-car dataset.</div>
      <div style="font-size:62px;text-align:center;padding:22px 0 12px">🚘</div>
      <div style="text-align:center;color:#b5c3e1;font-size:13px;line-height:1.7">
        Configure your car details, then generate your estimated resale value.
      </div>
    </div>
    """,unsafe_allow_html=True)
    st.write("")
    if st.button("✦  PREDICT MY CAR PRICE",type="primary"):
        features = pd.DataFrame([{
            "name":car_name,"year":int(year),"km_driven":int(km),
            "fuel":fuel,"seller_type":seller,"transmission":transmission,"owner":owner
        }])
        try:
            prediction = max(0.0,float(model.predict(features)[0]))
            st.markdown(f"""
            <div class="result">
              <small>✦ AI ESTIMATED RESALE VALUE</small>
              <div class="price">₹{prediction:,.0f}</div>
              <div class="note">Dataset-based estimate. Actual market value can vary with condition, location and demand.</div>
            </div>
            """,unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.markdown('<div class="footer">AUTOMIND AI · USED CAR PRICE ESTIMATOR<br>For guidance only — not a live dealer quote or guaranteed selling price.</div>',unsafe_allow_html=True)
