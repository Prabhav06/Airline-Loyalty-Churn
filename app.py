"""
Airline Loyalty Intelligence Dashboard
Run with: streamlit run app.py
Make sure to run pipeline.py first!
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loyalty Intelligence Hub",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid #e94560;
        margin: 5px 0;
    }
    .risk-critical { color: #ff4444; font-weight: bold; }
    .risk-high { color: #ff8800; font-weight: bold; }
    .risk-medium { color: #ffcc00; font-weight: bold; }
    .risk-low { color: #44ff88; font-weight: bold; }
    .stDataFrame { font-size: 13px; }
    h1 { color: #ffffff; }
    .segment-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: bold;
        margin: 2px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────

def load_data():
    master = pd.read_csv("outputs/master_output.csv", index_col=0)
    seg_summary = pd.read_csv("outputs/segment_summary.csv", index_col=0)
    feat_imp = pd.read_csv("outputs/feature_importance.csv", index_col=0)
    feat_imp.columns = ['importance']
    return master, seg_summary, feat_imp

try:
    master, seg_summary, feat_imp = load_data()
except FileNotFoundError:
    st.error("⚠️ Run `python pipeline.py` first to generate model outputs!")
    st.stop()

# ── SIDEBAR FILTERS ───────────────────────────────────────────────────────────
with open("evaluation.json") as file:
    report = json.load(file)
st.caption("2018 retrospective evaluation on unseen members. Risk scores are uncalibrated.")
with st.expander("Model validation and hypothetical retention costs"):
    st.dataframe(pd.DataFrame({m:{k:v for k,v in report[m].items() if k != 'scenarios'}
                               for m in ('forest','xgboost')}))
    st.bar_chart(pd.Series(report['xgb_mean_absolute_shap_log_odds'], name='Mean absolute SHAP'))
    st.caption("Top decile by risk. Assumes 25 per contact and a fraction of churned CLV recovered. No measured uplift.")
    st.dataframe(pd.DataFrame(report['forest']['scenarios']))
st.sidebar.title("✈️ Loyalty Intelligence")
st.sidebar.markdown("---")

st.sidebar.subheader("🔍 Filters")

card_filter = st.sidebar.multiselect(
    "Loyalty Card Tier",
    options=['Star', 'Nova', 'Aurora'],
    default=['Star', 'Nova', 'Aurora']
)

risk_filter = st.sidebar.multiselect(
    "Risk Level",
    options=['Critical', 'High Risk', 'Medium Risk', 'Low Risk'],
    default=['Critical', 'High Risk', 'Medium Risk', 'Low Risk']
)

segment_filter = st.sidebar.multiselect(
    "Customer Segment",
    options=master['segment_name'].unique().tolist(),
    default=master['segment_name'].unique().tolist()
)

min_clv, max_clv = float(master['CLV'].min()), float(master['CLV'].max())
clv_range = st.sidebar.slider("CLV Range ($)", min_clv, max_clv, (min_clv, max_clv), step=500.0)

st.sidebar.markdown("---")
st.sidebar.caption("📊 Data: 2017 flight activity → 2018 churn prediction")

# ── APPLY FILTERS ─────────────────────────────────────────────────────────────
filtered = master[
    (master['Loyalty Card'].isin(card_filter)) &
    (master['risk_tier'].isin(risk_filter)) &
    (master['segment_name'].isin(segment_filter)) &
    (master['CLV'] >= clv_range[0]) &
    (master['CLV'] <= clv_range[1])
]

if filtered.empty:
    st.info("No members match the filters")
    st.stop()

# ── HEADER ────────────────────────────────────────────────────────────────────
st.title("✈️ Airline Loyalty Intelligence Dashboard")
st.markdown("*Identify who's at risk, understand your best customers, and take action — before it's too late.*")
st.markdown("---")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", "🚨 Churn Risk", "👥 Segments", "💡 Retention Actions"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Program Health at a Glance")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Members", f"{len(filtered):,}")
    with col2:
        critical_count = (filtered['risk_tier'] == 'Critical').sum()
        st.metric("🔴 Critical Risk", f"{critical_count:,}", delta=f"{critical_count/len(filtered)*100:.1f}% of members", delta_color="inverse")
    with col3:
        st.metric("Avg CLV", f"${filtered['CLV'].mean():,.0f}")
    with col4:
        churn_rate = filtered['churn'].mean() * 100
        st.metric("Historical Churn", f"{churn_rate:.1f}%")
    with col5:
        avg_flights = filtered['flights'].mean()
        st.metric("Avg Flights/Year", f"{avg_flights:.1f}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Risk Distribution")
        risk_counts = filtered['risk_tier'].value_counts().reset_index()
        risk_counts.columns = ['Risk Level', 'Count']
        color_map = {
            'Critical': '#ff4444',
            'High Risk': '#ff8800',
            'Medium Risk': '#ffcc00',
            'Low Risk': '#44ff88'
        }
        fig_risk = px.pie(
            risk_counts, names='Risk Level', values='Count',
            color='Risk Level', color_discrete_map=color_map,
            hole=0.45
        )
        fig_risk.update_traces(textposition='outside', textinfo='percent+label')
        fig_risk.update_layout(showlegend=False, margin=dict(t=0, b=0))
        st.plotly_chart(fig_risk, use_container_width=True)

    with col_b:
        st.subheader("CLV by Card Tier")
        fig_clv = px.box(
            filtered, x='Loyalty Card', y='CLV',
            color='Loyalty Card',
            color_discrete_map={'Star': '#C0C0C0', 'Nova': '#FFD700', 'Aurora': '#00CED1'},
            category_orders={'Loyalty Card': ['Star', 'Nova', 'Aurora']}
        )
        fig_clv.update_layout(showlegend=False, margin=dict(t=0))
        st.plotly_chart(fig_clv, use_container_width=True)

    col_c, col_d = st.columns(2)

    with col_c:
        st.subheader("Flight Activity Distribution")
        fig_flights = px.histogram(
            filtered, x='flights', nbins=40,
            color_discrete_sequence=['#4f8ef7'],
            labels={'flights': 'Flights in 2017'}
        )
        fig_flights.update_layout(margin=dict(t=0))
        st.plotly_chart(fig_flights, use_container_width=True)

    with col_d:
        st.subheader("Churn Rate by Card Tier")
        churn_by_card = filtered.groupby('Loyalty Card')['churn'].mean().reset_index()
        churn_by_card.columns = ['Card', 'Churn Rate']
        churn_by_card['Churn Rate %'] = (churn_by_card['Churn Rate'] * 100).round(1)
        fig_churn_card = px.bar(
            churn_by_card, x='Card', y='Churn Rate %',
            color='Card',
            color_discrete_map={'Star': '#C0C0C0', 'Nova': '#FFD700', 'Aurora': '#00CED1'},
            text='Churn Rate %'
        )
        fig_churn_card.update_layout(showlegend=False, margin=dict(t=0))
        st.plotly_chart(fig_churn_card, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: CHURN RISK
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("🚨 Member Churn Risk Scores")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("**Top predictors of churn:**")
        top_features = feat_imp.head(8).reset_index()
        top_features.columns = ['Feature', 'Importance']
        feature_labels = {
            'CLV': 'Customer Lifetime Value',
            'tenure_years': 'Years as Member',
            'salary_filled': 'Annual Salary',
            'distance': 'Distance Flown (km)',
            'avg_distance_per_flight': 'Avg Distance/Flight',
            'pts_acc': 'Points Accumulated',
            'active_months': 'Active Months/Year',
            'avg_flights_per_month': 'Avg Flights/Month',
            'flights': 'Total Flights',
            'card_rank': 'Card Tier'
        }
        top_features['Feature Label'] = top_features['Feature'].map(lambda x: feature_labels.get(x, x))

        fig_imp = px.bar(
            top_features, x='Importance', y='Feature Label',
            orientation='h', color='Importance',
            color_continuous_scale='Reds'
        )
        fig_imp.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            coloraxis_showscale=False,
            margin=dict(t=0)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with col2:
        st.markdown("**Risk Tier Breakdown**")
        for tier, color in [('Critical', '🔴'), ('High Risk', '🟠'), ('Medium Risk', '🟡'), ('Low Risk', '🟢')]:
            count = (filtered['risk_tier'] == tier).sum()
            pct = count / len(filtered) * 100
            st.metric(f"{color} {tier}", f"{count:,} members", f"{pct:.1f}%")

    st.markdown("---")
    st.subheader("👀 Members Needing Immediate Attention")

    # Show critical + high risk members
    urgent = filtered[filtered['risk_tier'].isin(['Critical', 'High Risk'])].copy()
    urgent_display = urgent[[
        'Loyalty Card', 'risk_tier', 'churn_prob_pct', 'CLV',
        'flights', 'active_months', 'segment_name'
    ]].sort_values('churn_prob_pct', ascending=False).head(50)

    urgent_display.columns = [
        'Card Tier', 'Risk Level', 'Churn Score %', 'CLV ($)',
        'Flights (2017)', 'Active Months', 'Segment'
    ]
    urgent_display.index.name = 'Member ID'
    urgent_display['CLV ($)'] = urgent_display['CLV ($)'].round(0)

    st.dataframe(urgent_display, use_container_width=True, height=400)

    # Download button
    csv = urgent.to_csv(index=True)
    st.download_button(
        "⬇️ Download At-Risk Member List (CSV)",
        csv, "at_risk_members.csv", "text/csv"
    )

    st.markdown("---")
    st.subheader("Churn Score Distribution")
    fig_dist = px.histogram(
        filtered, x='churn_prob', nbins=50,
        color='risk_tier',
        color_discrete_map={
            'Critical': '#ff4444', 'High Risk': '#ff8800',
            'Medium Risk': '#ffcc00', 'Low Risk': '#44ff88'
        },
        labels={'churn_prob': 'Churn Score', 'risk_tier': 'Risk Level'},
        barmode='overlay'
    )
    fig_dist.update_layout(margin=dict(t=0))
    st.plotly_chart(fig_dist, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: SEGMENTS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("👥 Customer Segments")

    segment_colors = {
        'Champions': '#00CED1',
        'High-Value Sleepers': '#FFD700',
        'Active Budget Flyers': '#4f8ef7',
        'At-Risk Inactives': '#ff4444'
    }

    # Segment cards
    segs = filtered.groupby('segment_name').agg(
        count=('CLV', 'count'),
        avg_clv=('CLV', 'mean'),
        avg_flights=('flights', 'mean'),
        churn_rate=('churn', 'mean'),
        avg_churn_prob=('churn_prob', 'mean')
    ).round(2)

    cols = st.columns(len(segs))
    for i, (seg, row) in enumerate(segs.iterrows()):
        color = segment_colors.get(seg, '#888888')
        with cols[i]:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, {color}22, {color}11);
                border: 2px solid {color};
                border-radius: 12px;
                padding: 15px;
                text-align: center;
                margin-bottom: 10px;
            ">
                <h3 style="color:{color}; margin:0; font-size:16px;">{seg}</h3>
                <h2 style="margin:5px 0;">{int(row['count']):,}</h2>
                <p style="margin:2px; font-size:13px;">members</p>
                <hr style="border-color:{color}44; margin:8px 0;">
                <p style="margin:2px; font-size:12px;">💰 Avg CLV: <b>${row['avg_clv']:,.0f}</b></p>
                <p style="margin:2px; font-size:12px;">✈️ Avg Flights: <b>{row['avg_flights']:.1f}</b></p>
                <p style="margin:2px; font-size:12px;">⚠️ Churn Risk: <b>{row['avg_churn_prob']*100:.0f}%</b></p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Segments: CLV vs Flights")
        fig_scatter = px.scatter(
            filtered.sample(min(3000, len(filtered))),
            x='flights', y='CLV',
            color='segment_name',
            color_discrete_map=segment_colors,
            size='churn_prob',
            hover_data=['Loyalty Card', 'risk_tier', 'churn_prob_pct'],
            labels={'flights': 'Flights in 2017', 'CLV': 'Customer Lifetime Value ($)'},
            opacity=0.7
        )
        fig_scatter.update_layout(margin=dict(t=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with col_b:
        st.subheader("Card Tier by Segment")
        card_seg = filtered.groupby(['segment_name', 'Loyalty Card']).size().reset_index(name='count')
        fig_stack = px.bar(
            card_seg, x='segment_name', y='count',
            color='Loyalty Card',
            color_discrete_map={'Star': '#C0C0C0', 'Nova': '#FFD700', 'Aurora': '#00CED1'},
            barmode='stack'
        )
        fig_stack.update_layout(margin=dict(t=0))
        st.plotly_chart(fig_stack, use_container_width=True)

    st.subheader("Segment Radar Comparison")
    radar_metrics = ['avg_flights', 'avg_clv', 'churn_rate', 'avg_churn_prob']
    radar_labels = ['Avg Flights', 'Avg CLV', 'Churn Rate', 'Avg Churn Prob']

    # Normalize for radar
    radar_df = segs[['avg_flights', 'avg_clv', 'churn_rate', 'avg_churn_prob']].copy()
    radar_norm = (radar_df - radar_df.min()) / (radar_df.max() - radar_df.min() + 1e-9)

    fig_radar = go.Figure()
    for seg in radar_norm.index:
        values = radar_norm.loc[seg].tolist()
        values += values[:1]
        fig_radar.add_trace(go.Scatterpolar(
            r=values,
            theta=radar_labels + [radar_labels[0]],
            fill='toself',
            name=seg,
            line_color=segment_colors.get(seg, '#888')
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True, margin=dict(t=30)
    )
    st.plotly_chart(fig_radar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: RETENTION ACTIONS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("💡 Smart Retention Playbook")
    st.markdown("*Specific actions for each segment and risk tier — ready to hand to your operations team.*")

    actions = {
        "🔴 Critical Risk — Champions": {
            "who": "Aurora/Nova card holders with churn prob > 65%, CLV > $10,000, who had high 2017 activity",
            "what": "Personal outreach from a Loyalty Manager (phone call or personalized email), offer a complimentary upgrade on their next booking, 500 bonus points per flight for next 3 months",
            "when": "Within 48 hours of identification",
            "why": "These are your highest-value customers. A $50 retention incentive vs $10k+ CLV is an obvious ROI.",
            "kpi": "Measure re-engagement within 60 days. Target: 40% book at least 1 flight.",
            "color": "#ff4444"
        },
        "🟠 High Risk — High-Value Sleepers": {
            "who": "Members with high CLV but <4 active months in 2017, no flights in Q4 2017",
            "what": "Send a 'We miss you' campaign with a seasonal offer (e.g. 20% off next booking), targeted to their preferred route (based on historical distance patterns)",
            "when": "Start campaign in January — before they mentally 'switch off'",
            "why": "They have spending power but have gone quiet. Price sensitivity is low — convenience and recognition matter.",
            "kpi": "Email open rate > 35%, booking rate > 15% within 30 days.",
            "color": "#ff8800"
        },
        "🟡 Medium Risk — Active Budget Flyers": {
            "who": "Star card holders, 8-15 flights/year, low redemption rate, salary < median",
            "what": "Offer a card upgrade path: 'Fly 5 more flights this quarter → earn Nova status'. Show them the concrete benefits of Nova (lounge access, priority boarding).",
            "when": "Q1 email campaign, reinforce mid-quarter with progress tracker",
            "why": "These members are active but disengaged from the loyalty value proposition. Gamification keeps them coming.",
            "kpi": "Nova card upgrade rate of 8% among targeted group within 90 days.",
            "color": "#ffcc00"
        },
        "🟢 At-Risk Inactives": {
            "who": "Members with 0-2 flights in 2017, enrolled > 2 years ago, points balance > 500 but never redeemed",
            "what": "Send a 'Your points are expiring' alert (even if they aren't yet) + a low-friction redemption offer: 'Redeem 200 points for a $10 travel voucher — valid 60 days'. Force a touchpoint.",
            "when": "Monthly batch outreach, prioritize those with highest un-redeemed point balances",
            "why": "They're enrolled but not engaged. A redemption event creates psychological re-commitment to the program.",
            "kpi": "Redemption rate > 20%. Secondary: 10% book a flight within 90 days of redemption.",
            "color": "#44ff88"
        }
    }

    for title, action in actions.items():
        with st.expander(f"{title}", expanded=True):
            cols = st.columns([1, 1, 1])
            with cols[0]:
                st.markdown(f"**👤 Who:**\n{action['who']}")
                st.markdown(f"**⏰ When:**\n{action['when']}")
            with cols[1]:
                st.markdown(f"**🎯 What to do:**\n{action['what']}")
            with cols[2]:
                st.markdown(f"**💭 Why it works:**\n{action['why']}")
                st.info(f"📈 **KPI:** {action['kpi']}")

    st.markdown("---")
    st.subheader("📤 Export Action Lists")

    col1, col2, col3 = st.columns(3)

    with col1:
        critical = filtered[filtered['risk_tier'] == 'Critical']
        st.download_button(
            f"🔴 Critical Risk List ({len(critical):,} members)",
            critical.to_csv(index=True),
            "critical_risk_members.csv", "text/csv"
        )
    with col2:
        high_risk = filtered[filtered['risk_tier'] == 'High Risk']
        st.download_button(
            f"🟠 High Risk List ({len(high_risk):,} members)",
            high_risk.to_csv(index=True),
            "high_risk_members.csv", "text/csv"
        )
    with col3:
        sleepers = filtered[filtered['segment_name'] == 'High-Value Sleepers']
        st.download_button(
            f"💤 High-Value Sleepers ({len(sleepers):,} members)",
            sleepers.to_csv(index=True),
            "high_value_sleepers.csv", "text/csv"
        )

# ── FOOTER ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("✈️ Airline Loyalty Intelligence Dashboard | Model: Random Forest | Data: 2017 Flight Activity → 2018 Churn")
