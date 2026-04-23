import streamlit as st
import pandas as pd
from geopy.distance import geodesic
import numpy as np
from sklearn.linear_model import LinearRegression

# --- ၁။ ဒေတာဖတ်ခြင်း ---
@st.cache_data
def load_data():
    # သင့် CSV ဖိုင်အမည်နှင့် ကိုက်ညီအောင် ပြင်ဆင်ပါ
    df = pd.read_csv('world_cities.csv')
    return df

df = load_data()

# --- ၂။ ရိုးရှင်းသော AI Model တည်ဆောက်ခြင်း ---
# ဤ Model သည် အကွာအဝေးပေါ်မူတည်၍ ကြာချိန်ကို ခန့်မှန်းပေးမည်
# X = Distance (km), y = Time (hours)
X_train = np.array([[100], [200], [400], [800], [1000], [2000]])
y_train = np.array([1.5, 3.0, 6.0, 12.0, 15.0, 30.0]) # ပျမ်းမျှ 65 km/h နှုန်းဖြင့် လေ့ကျင့်ထားခြင်း

model = LinearRegression()
model.fit(X_train, y_train)

# --- ၃။ UI ပိုင်းဆိုင်ရာ (Streamlit) ---
st.title("📍 မြို့များအကြား အကွာအဝေးနှင့် ကြာချိန် ခန့်မှန်းစနစ်")
st.write("Google Maps ကို အသုံးမပြုဘဲ မြို့နှစ်မြို့ကြား ကီလိုမီတာနှင့် ကြာချိန်ကို AI ဖြင့် တွက်ချက်ပေးပါသည်။")

# မြို့ရွေးချယ်ရန် Dropdown များ
# အရင်က စာကြောင်းဟောင်း - city_list = sorted(df['city_ascii'].unique())

# အစားထိုးရမည့် Code အသစ် (Error ကင်းစေရန်)
# အရင်က စာကြောင်းဟောင်းနေရာမှာ အောက်ပါအတိုင်း အစားထိုးပါ
# ၁။ မြို့အမည် မရှိတဲ့ row တွေကို ဖယ်ထုတ်လိုက်ပါ
df = df.dropna(subset=['city_ascii'])

# ၂။ ကျန်ရှိတဲ့ မြို့အမည်တွေကို string အဖြစ်ပြောင်းပြီး အက္ခရာစဉ်အလိုက် စီပါ
city_list = sorted(df['city_ascii'].astype(str).unique())

col1, col2 = st.columns(2)
with col1:
    start_city = st.selectbox("စတင်မည့်မြို့ (From):", city_list)
with col2:
    end_city = st.selectbox("သွားရောက်မည့်မြို့ (To):", city_list)

if st.button("တွက်ချက်ရန်"):
    if start_city == end_city:
        st.warning("မြို့နှစ်မြို့မှာ တူညီနေပါသည်။ ကျေးဇူးပြု၍ အခြားမြို့ကို ရွေးချယ်ပါ။")
    else:
        # မြို့များ၏ Coordinate များကို ယူခြင်း
        data1 = df[df['city_ascii'] == start_city].iloc[0]
        data2 = df[df['city_ascii'] == end_city].iloc[0]
        
        coord1 = (data1['lat'], data1['lng'])
        coord2 = (data2['lat'], data2['lng'])
        
        # အကွာအဝေး တွက်ချက်ခြင်း (Geodesic distance)
        distance_km = geodesic(coord1, coord2).kilometers
        
        # AI ဖြင့် ကြာချိန် ခန့်မှန်းခြင်း
        predicted_hours = model.predict([[distance_km]])[0]
        
        # ရလဒ်များကို ပြသခြင်း
        st.divider()
        st.subheader("တွက်ချက်မှု ရလဒ်")
        
        st.metric(label="အကွာအဝေး (Distance)", value=f"{distance_km:.2f} KM")
        
        # နာရီနှင့် မိနစ် ပြောင်းလဲခြင်း
        hours = int(predicted_hours)
        minutes = int((predicted_hours - hours) * 60)
        
        st.metric(label="ခန့်မှန်းကြာချိန် (Estimated Time)", value=f"{hours} နာရီ {minutes} မိနစ်")
        
        st.info("မှတ်ချက် - ဤကြာချိန်ကို ပျမ်းမျှယာဉ်အမြန်နှုန်း 65 km/h ဖြင့် AI မှ ခန့်မှန်းပေးထားခြင်း ဖြစ်ပါသည်။")