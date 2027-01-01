from datetime import date, timedelta
import streamlit as st
from inference import load, options, predict

st.set_page_config(page_title="Hotel cancellation estimator", page_icon="🛎️")
p = st.cache_resource(load)()
st.markdown("""
<style>
.block-container {max-width:1040px;padding-top:3.6rem}
.hotel {background:linear-gradient(115deg,#162e48,#234e60);color:#fff9ef;padding:28px 32px;border-radius:18px;margin-bottom:8px}
.hotel small,.ticket small {letter-spacing:2px;font-weight:700;font-size:11px}
.hotel small {color:#ffce91}
.hotel div {font:normal clamp(29px,4vw,43px) Georgia;margin-top:12px}
.ticket {background:#fff2df;color:#23354b;padding:24px;border-radius:16px}
.ticket strong {display:block;font:normal 54px Georgia;margin:8px 0}
</style>
<header class="hotel"><small>HOTEL ANALYTICS　 /　 06</small>
<div>Will the guest cancel?</div>Explore how booking details change the model’s estimate.</header>
""", unsafe_allow_html=True)

left, right = st.columns([1.6,1],gap="large")
with left:
    st.subheader("Reservation")
    st.caption("Try a booking window or enter your own lead time.")
    for col, days in zip(st.columns(3), [3, 30, 180]):
        if col.button(f"{days} days", use_container_width=True):
            st.session_state.lead = days
    st.session_state.setdefault("lead", 30)
    a, b = st.columns(2)
    arrival = a.date_input("Check-in", date(2018,8,17), date(2017,1,1), date(2018,12,31))
    nights = b.number_input("Nights",1,21,3)
    lead = a.number_input("Days booked ahead",0,500,key="lead")
    price = b.number_input("Average room price",0.,500.,115.,5.)
    adults = a.number_input("Adults",1,4,2)
    children = b.number_input("Children",0,3,0)
    requests = st.slider("Special requests",0,5,1)
    parking = st.checkbox("Parking required")
    with st.expander("Room, meal plan and guest history"):
        st.caption("Numbers are the category codes used in the competition.")
        codes = {k: st.selectbox(label, options(p,k),key=k)
                 for k,label in zip(p["categorical_columns"],["Meal plan","Room type","Market segment"])}
        repeat = st.checkbox("Returning guest")
        canceled = st.number_input("Previous cancellations",0,20,0)
        kept = st.number_input("Previous bookings kept",0,60,0)

weekend = sum((arrival + timedelta(days=i)).weekday() >= 5 for i in range(nights))
row = dict(no_of_adults=adults, no_of_children=children, no_of_weekend_nights=weekend,
           no_of_week_nights=nights-weekend, required_car_parking_space=int(parking),
           lead_time=lead, arrival_year=arrival.year, arrival_month=arrival.month,
           arrival_date=arrival.day, repeated_guest=int(repeat), no_of_previous_cancellations=canceled,
           no_of_previous_bookings_not_canceled=kept, avg_price_per_room=price,
           no_of_special_requests=requests, **codes)
risk = predict(p,row)
with right:
    st.subheader("Model estimate")
    st.markdown(f"""
    <div class="ticket"><small>CANCELLATION</small><strong>{risk:.1%}</strong>
    <div style="background:#e4d7c6;border-radius:8px;overflow:hidden;margin:14px 0">
    <div style="background:#b44f30;height:10px;width:{risk:.4%}"></div></div>
    No cancellation · {1-risk:.1%}<hr style="border-top:1px dashed #947e68;margin:20px 0">
    {arrival:%d %b %Y} → {arrival+timedelta(days=nights):%d %b %Y}<br>
    {nights-weekend} weekday · {weekend} weekend nights</div>
    """, unsafe_allow_html=True)
    st.caption("Historical simulation using 2017–2018 dates. Saturday and Sunday count as weekend nights.")
    st.caption("The demo treats booking_status = 1 as cancellation. Estimates are for learning only.")
    with st.expander("About the model"):
        st.write("XGBoost · 30 encoded features · 42,100 training rows")
        st.write("Original validation ROC-AUC 0.8967 · Accuracy 82.17%")
        st.markdown("[Kaggle competition](https://www.kaggle.com/competitions/playground-series-s3e7)")
st.caption("Murat Cetin　 /　 Machine Learning Portfolio")
