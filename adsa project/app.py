"""
=============================================================================
 INDUSTRIAL MICROGRID OPTIMIZER — Streamlit Dashboard
 app.py  —  Full UI with all features
=============================================================================
Run:  streamlit run app.py
=============================================================================
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys, io, random
sys.path.insert(0, '.')
from energy_model import (
    FACTORY_BLOCKS, generate_24h_profile, aggregate_block_loads,
    run_all_algorithms, optimize_blocks, detect_anomalies,
    forecast_next_24h, sliding_window_peak, compute_carbon, compute_roi
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Industrial Microgrid Optimizer",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
  .main { background: #0a0e14; }

  .metric-card {
    background: #0f1520;
    border: 1px solid rgba(99,179,255,0.15);
    border-radius: 12px;
    padding: 18px 20px;
    margin: 6px 0;
    border-top: 3px solid;
  }
  .metric-val { font-size: 28px; font-weight: 800; line-height: 1.1; }
  .metric-lbl { font-size: 11px; color: #7a9bc4; font-family: 'JetBrains Mono'; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
  .metric-sub { font-size: 12px; color: #4a6b8a; font-family: 'JetBrains Mono'; margin-top: 4px; }
  .metric-savings { font-size: 13px; font-weight: 700; color: #00c875; font-family: 'JetBrains Mono'; }

  .block-card {
    background: #0f1520;
    border: 1px solid rgba(99,179,255,0.12);
    border-radius: 10px;
    padding: 14px 16px;
    margin: 6px 0;
  }
  .priority-1 { border-left: 4px solid #ff4444; }
  .priority-2 { border-left: 4px solid #ff9b00; }
  .priority-3 { border-left: 4px solid #3b9eff; }
  .priority-4 { border-left: 4px solid #888; }

  .algo-tag {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 10px;
    font-family: 'JetBrains Mono';
    font-weight: 600;
    margin-right: 6px;
  }
  .theory-box {
    background: rgba(59,158,255,0.06);
    border: 1px solid rgba(59,158,255,0.18);
    border-radius: 8px;
    padding: 10px 14px;
    font-family: 'JetBrains Mono';
    font-size: 11px;
    color: #7ab3e0;
    margin-top: 8px;
    line-height: 1.7;
  }
  .anomaly-high { color: #ff4444; font-weight: 700; }
  .anomaly-med  { color: #ff9b00; font-weight: 600; }
  .best-badge {
    background: rgba(0,229,176,0.15);
    color: #00e5b0;
    border: 1px solid rgba(0,229,176,0.3);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 10px;
    font-family: 'JetBrains Mono';
    font-weight: 700;
  }
  div[data-testid="stSidebar"] { background: #0a0e14 !important; border-right: 1px solid rgba(99,179,255,0.1); }
  .stTabs [data-baseweb="tab-list"] { background: #0f1520; border-radius: 10px; gap: 4px; }
  .stTabs [data-baseweb="tab"] { color: #7a9bc4; font-family: 'JetBrains Mono'; font-size: 12px; }
  .stTabs [aria-selected="true"] { color: #3b9eff !important; background: rgba(59,158,255,0.1) !important; border-radius: 8px; }

  .header-bar {
    background: linear-gradient(135deg,#0f1520,#141d2b);
    border: 1px solid rgba(99,179,255,0.15);
    border-radius: 14px;
    padding: 20px 28px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 16px;
  }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CURRENCY / LANG HELPERS
# ─────────────────────────────────────────────
CURR_SYMBOLS = {'INR (₹)':'₹','USD ($)':'$','EUR (€)':'€'}
CURR_RATES   = {'INR (₹)':1.0,'USD ($)':0.012,'EUR (€)':0.011}

def fmt(v, curr='INR (₹)'):
    s = CURR_SYMBOLS.get(curr,'₹')
    r = CURR_RATES.get(curr,1.0)
    val = v*r
    if curr=='INR (₹)': return f"{s}{val:,.0f}"
    return f"{s}{val:,.2f}"

PLOT_THEME = dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='JetBrains Mono', color='#7a9bc4', size=11),
    margin=dict(l=10,r=10,t=30,b=10),
    xaxis=dict(gridcolor='rgba(99,179,255,0.08)', linecolor='rgba(99,179,255,0.15)'),
    yaxis=dict(gridcolor='rgba(99,179,255,0.08)', linecolor='rgba(99,179,255,0.15)')
)

ALGO_COLORS = {'baseline':'#ff6b35','greedy':'#3b9eff','dp':'#9b59ff',
               'dc':'#ff9b00','bt':'#ffd700','bnb':'#00e5b0'}
PRIORITY_COLORS = {1:'#ff4444',2:'#ff9b00',3:'#3b9eff',4:'#888888'}
PRIORITY_LABELS = {1:'Critical',2:'High',3:'Normal',4:'Low'}

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Microgrid Optimizer")
    st.markdown("---")

    currency = st.selectbox("💱 Currency", list(CURR_SYMBOLS.keys()), index=0)
    lang = st.selectbox("🌐 Language", ["English","हिंदी (Hindi)","தமிழ் (Tamil)"], index=0)
    st.markdown("---")

    st.markdown("### 📊 Data Input")
    input_type = st.radio("Input Method", ["🎲 Random Generation","✏️ Manual Entry","📁 CSV Upload"], index=0)

    if "🎲" in input_type:
        st.markdown("**Generation Parameters**")
        max_load  = st.slider("Max Total Load (kW)", 200, 1500, 700)
        max_solar = st.slider("Max Solar Capacity (kW)", 50, 600, 300)
        rand_seed = st.number_input("Random Seed", 0, 9999, 42)
    elif "✏️" in input_type:
        st.markdown("Enter 24 comma-separated values:")
        manual_load  = st.text_area("Load (kW)", "120,100,90,85,100,150,300,450,520,550,540,510,490,500,510,530,540,500,420,350,280,200,160,130")
        manual_solar = st.text_area("Solar (kW)", "0,0,0,0,0,0,30,80,150,200,230,250,240,220,180,140,80,30,0,0,0,0,0,0")
        manual_price = st.text_area("Price (₹/kWh)", "3.5,3.2,3.1,3.0,3.2,3.8,5.0,5.5,6.0,6.2,6.0,5.8,5.5,5.8,6.0,6.2,8.5,11.0,12.5,11.5,10.0,7.0,5.0,4.0")
    else:
        uploaded = st.file_uploader("Upload CSV (columns: hour,load,solar,price)", type=['csv','xlsx'])

    st.markdown("---")
    st.markdown("### 🔋 Battery Parameters")
    bat_cap  = st.slider("Capacity (kWh)", 50, 2000, 500)
    bat_cost = st.slider("Cost (₹/kWh)", 0.5, 10.0, 2.0, 0.5)
    init_soc = st.slider("Initial SOC (%)", 0, 100, 50) / 100.0
    max_cr   = st.slider("Max Charge Rate (kW)", 20, 400, 100)

    st.markdown("---")
    st.markdown("### ⚙️ Algorithm Settings")
    dp_levels = st.slider("DP Discretization Levels", 5, 20, 10)
    bt_ms     = st.slider("Backtracking Time Limit (ms)", 100, 2000, 800)
    peak_thr  = st.slider("Peak Demand Threshold (kW)", 100, 1200, 500)
    peak_pen  = st.slider("Peak Penalty Multiplier", 1.0, 5.0, 1.5, 0.1)

    st.markdown("---")
    st.markdown("### 🏭 Factory Blocks")
    use_blocks = st.checkbox("Enable Block-Level Optimization", True)
    enable_dr  = st.checkbox("Enable Demand Response", True)

    st.markdown("---")
    run_btn = st.button("⚡ RUN OPTIMIZATION", type="primary", use_container_width=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-bar">
  <span style="font-size:36px">⚡</span>
  <div>
    <div style="font-size:22px;font-weight:800;color:#e2eaf7">Industrial Energy Microgrid Optimization System</div>
    <div style="font-size:12px;color:#4a6b8a;font-family:'JetBrains Mono'">
      SOLAR · BATTERY · GRID · 8 FACTORY BLOCKS · 6 ALGORITHMS · CARBON TRACKING · DR AUTOMATION
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
def load_data():
    if "🎲" in input_type:
        return generate_24h_profile(max_load, max_solar, seed=rand_seed)
    elif "✏️" in input_type:
        def parse(s): v=[float(x) for x in s.split(',')]; v.extend([v[-1]]*(24-len(v))); return v[:24]
        return parse(manual_load), parse(manual_solar), parse(manual_price)
    else:
        if uploaded is None:
            return generate_24h_profile(700, 300, seed=42)
        try:
            if uploaded.name.endswith('.csv'):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
            df = df.head(24)
            cols = df.columns.tolist()
            return (list(df[cols[1]])[:24], list(df[cols[2]])[:24], list(df[cols[3]])[:24])
        except Exception as e:
            st.sidebar.error(f"CSV error: {e}")
            return generate_24h_profile(700, 300, seed=42)

# ─────────────────────────────────────────────
# MAIN RUN
# ─────────────────────────────────────────────
if run_btn or 'results' not in st.session_state:
    with st.spinner("🔄 Running optimization algorithms..."):
        load, solar, price = load_data()

        # Aggregate block loads if enabled
        if use_blocks:
            block_load = aggregate_block_loads(FACTORY_BLOCKS)
            # Scale to match user's max_load setting
            scale = max(load) / max(block_load) if max(block_load) > 0 else 1.0
            blks_scaled = []
            for b in FACTORY_BLOCKS:
                import copy
                nb = copy.deepcopy(b)
                nb.base_load_kw *= scale
                blks_scaled.append(nb)
            load_for_algo = aggregate_block_loads(blks_scaled)
        else:
            load_for_algo = load
            blks_scaled = FACTORY_BLOCKS

        results = run_all_algorithms(
            load_for_algo, solar, price,
            bat_cap=bat_cap, bat_cost=bat_cost,
            init_soc=init_soc, dp_levels=dp_levels, bt_ms=bt_ms
        )

        block_results = optimize_blocks(blks_scaled, solar, price, bat_cap, bat_cost, enable_dr) if use_blocks else None
        anomaly_res   = detect_anomalies(load_for_algo)
        peak_res      = sliding_window_peak(load_for_algo, threshold=peak_thr, penalty_rate=peak_pen)

        # Generate synthetic historical for forecast demo
        hist = [generate_24h_profile(max_load if "🎲" in input_type else 700,
                                     max_solar if "🎲" in input_type else 300,
                                     seed=i)[0] for i in range(7)]
        forecast_res = forecast_next_24h(hist, price)

        best_algo = min([v for k,v in results.items() if k!='baseline'],
                        key=lambda r: r.total_cost)
        baseline_cost = results['baseline'].total_cost

        roi_data = compute_roi(baseline_cost, best_algo.total_cost)

        st.session_state['results'] = results
        st.session_state['load'] = load_for_algo
        st.session_state['solar'] = solar
        st.session_state['price'] = price
        st.session_state['block_results'] = block_results
        st.session_state['anomaly'] = anomaly_res
        st.session_state['peak'] = peak_res
        st.session_state['forecast'] = forecast_res
        st.session_state['best_algo'] = best_algo
        st.session_state['baseline_cost'] = baseline_cost
        st.session_state['roi'] = roi_data

# Pull from session
if 'results' not in st.session_state:
    st.info("👈 Configure parameters in the sidebar and click **RUN OPTIMIZATION**")
    st.stop()

results       = st.session_state['results']
load          = st.session_state['load']
solar         = st.session_state['solar']
price         = st.session_state['price']
block_results = st.session_state['block_results']
anomaly_res   = st.session_state['anomaly']
peak_res      = st.session_state['peak']
forecast_res  = st.session_state['forecast']
best_algo     = st.session_state['best_algo']
baseline_cost = st.session_state['baseline_cost']
roi_data      = st.session_state['roi']

hours = [f"{h:02d}:00" for h in range(24)]
algos = {k:v for k,v in results.items() if k!='baseline'}

# ─────────────────────────────────────────────
# SUMMARY METRIC CARDS
# ─────────────────────────────────────────────
st.markdown("### 📊 Optimization Summary")
cols = st.columns(6)
algo_items = [('baseline',results['baseline'])] + list(algos.items())
card_colors = ['#ff6b35','#3b9eff','#9b59ff','#ff9b00','#ffd700','#00e5b0']
card_labels = ['Grid Baseline','Greedy','Dynamic Prog.','Div & Conq.','Backtracking','Branch & Bound']

for i,(key,res) in enumerate(algo_items):
    with cols[i]:
        sav = res.savings_pct(baseline_cost)
        is_best = (key!='baseline' and res.total_cost==best_algo.total_cost)
        best_html = '<span class="best-badge">⭐ BEST</span>' if is_best else ''
        st.markdown(f"""
        <div class="metric-card" style="border-top-color:{card_colors[i]}">
          <div class="metric-lbl">{card_labels[i]} {best_html}</div>
          <div class="metric-val" style="color:{card_colors[i]}">{fmt(res.total_cost,currency)}</div>
          {'<div class="metric-savings">−'+str(abs(sav))+'% savings</div>' if key!='baseline' else ''}
          <div class="metric-sub">{res.execution_time_ms:.2f} ms · {res.total_carbon_kg:.1f} kg CO₂</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tabs = st.tabs([
    "📈 Load & Solar",
    "💰 Cost Analysis",
    "🏭 Block-Level",
    "🔋 Battery & SOC",
    "⚙️ Algorithms",
    "🌿 Carbon & ROI",
    "🔺 Peak & Anomaly",
    "🔮 Forecast",
    "📋 Hourly Schedule",
])

# ── TAB 1: LOAD & SOLAR ──────────────────────
with tabs[0]:
    st.markdown("#### ⚡ 24-Hour Load vs Solar Profile")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours,y=load,name='Total Load',fill='tozeroy',
        fillcolor='rgba(255,107,53,0.12)',line=dict(color='#ff6b35',width=2.5)))
    fig.add_trace(go.Scatter(x=hours,y=solar,name='Solar Generation',fill='tozeroy',
        fillcolor='rgba(255,215,0,0.12)',line=dict(color='#ffd700',width=2.5)))
    # Highlight excess solar
    excess=[max(0,s-l) for s,l in zip(solar,load)]
    fig.add_trace(go.Bar(x=hours,y=excess,name='Excess Solar (→ Battery)',
        marker_color='rgba(0,229,176,0.4)',yaxis='y'))
    fig.update_layout(**PLOT_THEME,height=380,
        legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(size=11)))
    st.plotly_chart(fig, use_container_width=True)

    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### 💲 Dynamic TOU Price")
        fig2=go.Figure()
        fig2.add_trace(go.Scatter(x=hours,y=price,fill='tozeroy',
            fillcolor='rgba(0,229,176,0.1)',line=dict(color='#00e5b0',width=2.5)))
        # Color peak zones
        peak_hours = [h for h,p in enumerate(price) if p>=8]
        fig2.add_hrect(y0=8,y1=max(price)+1,fillcolor='rgba(255,68,68,0.06)',line_width=0,
                       annotation_text="Peak Zone",annotation_font_color='#ff4444')
        fig2.update_layout(**PLOT_THEME,height=280,yaxis_title='₹/kWh')
        st.plotly_chart(fig2,use_container_width=True)
    with c2:
        st.markdown("#### 📊 Energy Mix (Best Algorithm)")
        best_h = best_algo.hourly_allocation
        fig3=go.Figure()
        fig3.add_trace(go.Bar(x=hours,y=[h['solar'] for h in best_h],name='Solar',
            marker_color='rgba(255,215,0,0.85)'))
        fig3.add_trace(go.Bar(x=hours,y=[h['battery'] for h in best_h],name='Battery',
            marker_color='rgba(0,229,176,0.85)'))
        fig3.add_trace(go.Bar(x=hours,y=[h['grid'] for h in best_h],name='Grid',
            marker_color='rgba(255,107,53,0.85)'))
        fig3.update_layout(**PLOT_THEME,barmode='stack',height=280)
        st.plotly_chart(fig3,use_container_width=True)

# ── TAB 2: COST ANALYSIS ────────────────────
with tabs[1]:
    st.markdown("#### 💰 Algorithm Cost Comparison")
    algo_names = [v.algorithm for v in results.values()]
    algo_costs = [v.total_cost for v in results.values()]
    colors_list= [ALGO_COLORS.get(k,'#888') for k in results.keys()]

    fig=go.Figure()
    for i,(k,v) in enumerate(results.items()):
        fig.add_trace(go.Bar(
            x=[v.algorithm],y=[v.total_cost],
            name=v.algorithm,marker_color=ALGO_COLORS.get(k,'#888'),
            text=[fmt(v.total_cost,currency)],textposition='outside',
            marker_line_color='rgba(255,255,255,0.2)',marker_line_width=1
        ))
    fig.update_layout(**PLOT_THEME,showlegend=False,height=380,
                      yaxis_title=f"Total Cost ({CURR_SYMBOLS.get(currency,'₹')})",
                      bargap=0.3)
    st.plotly_chart(fig,use_container_width=True)

    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### 📉 Savings vs Baseline")
        sav_data = [(v.algorithm,round(v.savings_pct(baseline_cost),1))
                    for k,v in algos.items()]
        fig2=go.Figure(go.Bar(
            x=[s[0] for s in sav_data],y=[s[1] for s in sav_data],
            marker_color=[ALGO_COLORS.get(k,'#888') for k in algos.keys()],
            text=[f"{s[1]}%" for s in sav_data],textposition='outside'
        ))
        fig2.update_layout(**PLOT_THEME,height=300,yaxis_title='Savings (%)',showlegend=False)
        st.plotly_chart(fig2,use_container_width=True)
    with c2:
        st.markdown("#### ⏱️ Execution Time (ms)")
        fig3=go.Figure(go.Bar(
            x=[v.algorithm for k,v in algos.items()],
            y=[v.execution_time_ms for v in algos.values()],
            marker_color=[ALGO_COLORS.get(k,'#888') for k in algos.keys()],
            text=[f"{v.execution_time_ms:.1f}ms" for v in algos.values()],
            textposition='outside'
        ))
        fig3.update_layout(**PLOT_THEME,height=300,yaxis_title='Time (ms)',showlegend=False)
        st.plotly_chart(fig3,use_container_width=True)

    # Cost breakdown table
    st.markdown("#### 📊 Detailed Results Table")
    tbl_data=[]
    for k,v in results.items():
        tbl_data.append({
            'Algorithm': v.algorithm,
            f'Total Cost ({CURR_SYMBOLS.get(currency,"₹")})': fmt(v.total_cost,currency),
            'Savings %': f"{v.savings_pct(baseline_cost):.1f}%",
            'Solar (kWh)': f"{v.solar_used_kwh:.1f}",
            'Battery (kWh)': f"{v.battery_used_kwh:.1f}",
            'Grid (kWh)': f"{v.grid_used_kwh:.1f}",
            'CO₂ (kg)': f"{v.total_carbon_kg:.1f}",
            'Time (ms)': f"{v.execution_time_ms:.2f}",
        })
    st.dataframe(pd.DataFrame(tbl_data), use_container_width=True, hide_index=True)

# ── TAB 3: BLOCK-LEVEL ──────────────────────
with tabs[2]:
    if block_results is None:
        st.info("Enable **Block-Level Optimization** in the sidebar to see per-block analysis.")
    else:
        st.markdown("#### 🏭 Factory Block Energy Allocation")

        # Block cost bar
        bids = list(block_results['blocks'].keys())
        bnames = [block_results['blocks'][b]['block'].name for b in bids]
        bcosts = [block_results['blocks'][b]['total_cost'] for b in bids]
        bcarbs = [block_results['blocks'][b]['total_carbon_kg'] for b in bids]
        bprios = [block_results['blocks'][b]['block'].priority for b in bids]

        fig=go.Figure()
        fig.add_trace(go.Bar(x=bnames,y=bcosts,name='Energy Cost',
            marker_color=[PRIORITY_COLORS[p] for p in bprios],
            text=[fmt(c,currency) for c in bcosts],textposition='outside'))
        fig.update_layout(**PLOT_THEME,height=360,yaxis_title='Cost',showlegend=False,
                          xaxis_tickangle=-30)
        st.plotly_chart(fig,use_container_width=True)

        # Block detail cards
        st.markdown("#### 🔍 Per-Block Details")
        cols = st.columns(4)
        for i,(bid,bdata) in enumerate(block_results['blocks'].items()):
            blk = bdata['block']
            with cols[i%4]:
                over = "⚠️" if bdata['over_carbon_budget'] else "✅"
                st.markdown(f"""
                <div class="block-card priority-{blk.priority}">
                  <div style="font-weight:700;color:#e2eaf7;font-size:13px">{blk.block_id} · {blk.name}</div>
                  <div style="font-size:10px;color:{PRIORITY_COLORS[blk.priority]};font-family:'JetBrains Mono';margin:2px 0">
                    {PRIORITY_LABELS[blk.priority]} Priority
                  </div>
                  <div style="font-size:18px;font-weight:800;color:#3b9eff;margin:6px 0">{fmt(bdata['total_cost'],currency)}</div>
                  <div style="font-size:10px;color:#4a6b8a;font-family:'JetBrains Mono'">
                    CO₂: {bdata['total_carbon_kg']:.1f} / {bdata['carbon_budget_kg']:.0f} kg {over}<br>
                    DR Events: {bdata['dr_events_count']} · Saved: {fmt(bdata['dr_total_saving'],currency)}
                  </div>
                </div>
                """, unsafe_allow_html=True)

        # Demand Response events
        dr_events = block_results['dr_events']
        if dr_events:
            st.markdown(f"#### ⚡ Demand Response Events — Total Saving: **{fmt(block_results['total_dr_saving'],currency)}**")
            dr_df = pd.DataFrame(dr_events)
            dr_df.columns = ['Hour','Block ID','Block Name','Load Shed (kW)','Price (₹/kWh)','Saving (₹)']
            st.dataframe(dr_df, use_container_width=True, hide_index=True)

        # Block hourly stacked load chart
        st.markdown("#### 📊 Block Load Profile (Stacked)")
        fig2=go.Figure()
        for bid,bdata in block_results['blocks'].items():
            blk=bdata['block']
            fig2.add_trace(go.Bar(
                x=hours,y=[h['actual_load'] for h in bdata['hourly']],
                name=f"{bid}·{blk.name[:15]}",
                marker_color=PRIORITY_COLORS[blk.priority]
            ))
        fig2.update_layout(**PLOT_THEME,barmode='stack',height=380,
                           yaxis_title='Load (kW)',legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(size=9)))
        st.plotly_chart(fig2,use_container_width=True)

# ── TAB 4: BATTERY ──────────────────────────
with tabs[3]:
    st.markdown("#### 🔋 Battery State of Charge — All Algorithms")
    fig=go.Figure()
    for k,v in algos.items():
        soc=[h.get('soc',0) for h in v.hourly_allocation]
        fig.add_trace(go.Scatter(x=hours,y=soc,name=v.algorithm,
            line=dict(color=ALGO_COLORS[k],width=2),mode='lines+markers',
            marker=dict(size=5)))
    fig.add_hline(y=bat_cap,line_dash='dash',line_color='rgba(255,255,255,0.2)',
                  annotation_text='Max Capacity')
    fig.update_layout(**PLOT_THEME,height=380,yaxis_title='Battery SOC (kWh)',
        legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig,use_container_width=True)

    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### 🔌 Charge/Discharge Pattern (DP Solution)")
        dp_h = results['dp'].hourly_allocation
        fig2=go.Figure()
        fig2.add_trace(go.Bar(x=hours,y=[h['battery'] for h in dp_h],
            name='Discharge',marker_color='rgba(255,107,53,0.8)'))
        excess_charge=[max(0,solar[h]-load[h]) for h in range(24)]
        fig2.add_trace(go.Bar(x=hours,y=excess_charge,
            name='Solar Charge',marker_color='rgba(0,229,176,0.8)'))
        fig2.update_layout(**PLOT_THEME,height=300,barmode='overlay',
                           yaxis_title='kW',legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig2,use_container_width=True)
    with c2:
        st.markdown("#### 💡 Optimal Battery Strategy")
        st.info(f"""
        **Battery Capacity:** {bat_cap} kWh  
        **Battery Cost:** ₹{bat_cost}/kWh  
        **Initial SOC:** {init_soc*100:.0f}%  
        
        **Best Algorithm Final SOC:**  
        {fmt(best_algo.extra_stats.get('final_soc_kwh',0),currency)} kWh remaining  
        
        **Strategy:** Pre-charge during off-peak hours (00:00–06:00, price < ₹5/kWh).  
        Discharge during peak TOU hours (17:00–21:00, price > ₹8/kWh).  
        Use solar to serve load directly during daylight.
        """)

# ── TAB 5: ALGORITHMS ───────────────────────
with tabs[4]:
    st.markdown("#### ⚙️ Algorithm Deep-Dive")
    for k,v in algos.items():
        tag_color = ALGO_COLORS[k]
        with st.expander(f"{'⭐ ' if v==best_algo else ''}{v.algorithm} — {fmt(v.total_cost,currency)} ({v.savings_pct(baseline_cost):.1f}% savings)", expanded=(v==best_algo)):
            c1,c2,c3=st.columns(3)
            with c1:
                st.metric("Total Cost",fmt(v.total_cost,currency))
                st.metric("Execution Time",f"{v.execution_time_ms:.2f} ms")
            with c2:
                st.metric("Solar Used",f"{v.solar_used_kwh:.1f} kWh")
                st.metric("Battery Used",f"{v.battery_used_kwh:.1f} kWh")
            with c3:
                st.metric("Grid Used",f"{v.grid_used_kwh:.1f} kWh")
                st.metric("CO₂ Emitted",f"{v.total_carbon_kg:.1f} kg")
            st.markdown(f"""
            <div class="theory-box">
            <strong style="color:{tag_color}">Theory / Justification:</strong><br>
            {v.theory_note}
            </div>
            """, unsafe_allow_html=True)

            # Extra stats
            if v.extra_stats:
                st.json(v.extra_stats)

    # Performance comparison radar
    st.markdown("#### 🕸️ Algorithm Performance Radar")
    categories=['Cost Efficiency','Speed','Solution Quality','Memory Efficiency','Scalability']
    algo_radar={
        'greedy': [85,98,70,95,90],
        'dp':     [92,82,90,75,85],
        'dc':     [78,95,72,90,88],
        'bt':     [70,30,88,60,20],
        'bnb':    [88,55,92,65,50],
    }
    def hex_to_rgba(h, a=0.15):
        c=h.lstrip('#'); r,g,b=int(c[0:2],16),int(c[2:4],16),int(c[4:6],16)
        return f'rgba({r},{g},{b},{a})'
    fig=go.Figure()
    for k,vals in algo_radar.items():
        v=vals+[vals[0]]
        c_ext=categories+[categories[0]]
        fig.add_trace(go.Scatterpolar(r=v,theta=c_ext,fill='toself',name=algos[k].algorithm,
            line_color=ALGO_COLORS[k],fillcolor=hex_to_rgba(ALGO_COLORS[k])))
    fig.update_layout(polar=dict(bgcolor='rgba(0,0,0,0)',
        radialaxis=dict(visible=True,range=[0,100],gridcolor='rgba(99,179,255,0.1)',
                        tickfont=dict(color='#4a6b8a',size=9)),
        angularaxis=dict(gridcolor='rgba(99,179,255,0.1)',tickfont=dict(color='#7a9bc4',size=10))),
        paper_bgcolor='rgba(0,0,0,0)',height=420,
        legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(color='#7a9bc4')))
    st.plotly_chart(fig,use_container_width=True)

# ── TAB 6: CARBON & ROI ─────────────────────
with tabs[5]:
    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### 🌿 Carbon Footprint Comparison")
        names=[v.algorithm for v in results.values()]
        carbs=[v.total_carbon_kg for v in results.values()]
        fig=go.Figure(go.Bar(x=names,y=carbs,
            marker_color=[ALGO_COLORS.get(k,'#888') for k in results.keys()],
            text=[f"{c:.1f} kg" for c in carbs],textposition='outside'))
        fig.update_layout(**PLOT_THEME,height=350,yaxis_title='CO₂ (kg)',showlegend=False,
                          xaxis_tickangle=-30)
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        st.markdown("#### 🥧 Energy Source Pie (Best Algo)")
        labels=['Solar','Battery','Grid']
        vals=[best_algo.solar_used_kwh,best_algo.battery_used_kwh,best_algo.grid_used_kwh]
        fig2=go.Figure(go.Pie(labels=labels,values=vals,
            marker_colors=['#ffd700','#00e5b0','#ff6b35'],hole=0.45,
            textinfo='label+percent'))
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='JetBrains Mono',color='#7a9bc4'),height=350,
            legend=dict(bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig2,use_container_width=True)

    st.markdown("#### 💼 Return on Investment Analysis")
    r=roi_data
    ci=st.columns(4)
    ci[0].metric("Daily Saving",fmt(r['daily_saving'],currency))
    ci[1].metric("Annual Saving",fmt(r['annual_saving'],currency))
    ci[2].metric("Payback Period",f"{r['payback_years']} years")
    ci[3].metric("IRR",f"{r['irr_pct']}%")

    # NPV waterfall chart
    st.markdown("#### 📈 15-Year NPV Cumulative Cashflow")
    cum=[-r['total_capex']]
    annual=r['annual_saving']
    r08=0.08
    for t in range(1,16):
        cum.append(cum[-1]+annual/(1+r08)**t)
    fig3=go.Figure()
    fig3.add_trace(go.Scatter(x=list(range(16)),y=cum,fill='tozeroy',
        fillcolor='rgba(0,200,117,0.12)',line=dict(color='#00c875',width=2.5),
        mode='lines+markers',marker=dict(size=6,color='#00c875')))
    fig3.add_hline(y=0,line_dash='dash',line_color='rgba(255,255,255,0.3)',
                   annotation_text='Break-even')
    fig3.update_layout(**PLOT_THEME,height=320,xaxis_title='Year',
                       yaxis_title=f'Cumulative NPV ({CURR_SYMBOLS.get(currency,"₹")})')
    st.plotly_chart(fig3,use_container_width=True)

    col1,col2=st.columns(2)
    with col1:
        st.info(f"""
        **System Investment:**  
        Solar ({('max_solar' in dir() and max_solar) or 300} kWp): {fmt(3500000,currency)}  
        Battery ({bat_cap} kWh): {fmt(2500000,currency)}  
        **Total CAPEX:** {fmt(r['total_capex'],currency)}
        """)
    with col2:
        st.success(f"""
        **Lifetime Returns (15 yr):**  
        Total Saving: {fmt(r['lifetime_saving'],currency)}  
        NPV: {fmt(r['npv_inr'],currency)}  
        CO₂ Saved: {results['baseline'].total_carbon_kg - best_algo.total_carbon_kg:.0f} kg/day
        """)

# ── TAB 7: PEAK & ANOMALY ───────────────────
with tabs[6]:
    st.markdown("#### 🔺 Sliding Window Peak Demand Analysis")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=hours,y=load,name='Load',
        line=dict(color='#ff6b35',width=2.5),fill='tozeroy',fillcolor='rgba(255,107,53,0.08)'))
    fig.add_trace(go.Scatter(x=hours,y=peak_res['window_avgs'],name=f'{3}h Rolling Avg',
        line=dict(color='#ffd700',width=2,dash='dot')))
    fig.add_hline(y=peak_thr,line_dash='dash',line_color='#ff4444',
                  annotation_text=f'Threshold: {peak_thr} kW',annotation_font_color='#ff4444')
    fig.update_layout(**PLOT_THEME,height=360,yaxis_title='kW',
        legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig,use_container_width=True)

    c1,c2,c3,c4=st.columns(4)
    c1.metric("Peak Load",f"{peak_res['max_load']:.1f} kW")
    c2.metric("Peak Hour",f"{peak_res['peak_hour']:02d}:00")
    c3.metric("Avg Load",f"{peak_res['avg_load']:.1f} kW")
    c4.metric("Peak Windows",str(peak_res['peak_count']))
    if peak_res['total_penalty']>0:
        st.warning(f"⚠️ Peak demand penalty: **{fmt(peak_res['total_penalty'],currency)}**")

    # Anomaly detection
    st.markdown("#### 🚨 Load Anomaly Detection (Z-Score Method)")
    fig2=go.Figure()
    zs=anomaly_res['z_scores']
    colors_z=['#ff4444' if abs(z)>3.5 else '#ff9b00' if abs(z)>2 else '#3b9eff' for z in zs]
    fig2.add_trace(go.Bar(x=hours,y=zs,name='Z-Score',marker_color=colors_z))
    fig2.add_hline(y=2,line_dash='dash',line_color='#ff9b00',annotation_text='Med threshold')
    fig2.add_hline(y=-2,line_dash='dash',line_color='#ff9b00')
    fig2.add_hline(y=3.5,line_dash='dash',line_color='#ff4444',annotation_text='High threshold')
    fig2.add_hline(y=-3.5,line_dash='dash',line_color='#ff4444')
    fig2.update_layout(**PLOT_THEME,height=300,yaxis_title='Z-Score',showlegend=False)
    st.plotly_chart(fig2,use_container_width=True)

    anoms=anomaly_res['anomalies']
    if anoms:
        st.warning(f"⚠️ {len(anoms)} anomalies detected (mean={anomaly_res['mean_load']} kW, σ={anomaly_res['std_load']} kW)")
        adf=pd.DataFrame(anoms)
        adf.columns=['Hour','Load (kW)','Z-Score','Severity']
        st.dataframe(adf,use_container_width=True,hide_index=True)
    else:
        st.success("✅ No significant load anomalies detected.")

# ── TAB 8: FORECAST ─────────────────────────
with tabs[7]:
    st.markdown("#### 🔮 Next-Day Demand Forecast (EWMA + Trend)")
    fc=forecast_res
    fig=go.Figure()
    conf_upper=[f+10*fc['confidence'][i] for i,f in enumerate(fc['forecast'])]
    conf_lower=[f-10*fc['confidence'][i] for i,f in enumerate(fc['forecast'])]
    fig.add_trace(go.Scatter(x=hours+hours[::-1],y=conf_upper+conf_lower[::-1],
        fill='toself',fillcolor='rgba(59,158,255,0.08)',line=dict(color='rgba(0,0,0,0)'),
        name='Confidence Band'))
    fig.add_trace(go.Scatter(x=hours,y=fc['forecast'],name='Forecast',
        line=dict(color='#3b9eff',width=2.5)))
    fig.add_trace(go.Scatter(x=hours,y=load,name='Today (Actual)',
        line=dict(color='#ff6b35',width=1.5,dash='dot')))

    # Mark pre-charge windows
    for h in fc['precharge_hours']:
        fig.add_vrect(x0=hours[h],x1=hours[min(h+1,23)],
                      fillcolor='rgba(0,229,176,0.08)',line_width=0)

    fig.update_layout(**PLOT_THEME,height=380,yaxis_title='Load (kW)',
        legend=dict(bgcolor='rgba(0,0,0,0)'))
    st.plotly_chart(fig,use_container_width=True)

    c1,c2,c3=st.columns(3)
    c1.metric("Forecasted Peak",f"{max(fc['forecast']):.0f} kW",f"Hour {fc['peak_forecast_hour']:02d}:00")
    c2.metric("Total Forecast",f"{fc['total_forecast_kwh']:.0f} kWh")
    c3.metric("Pre-charge Windows",f"{len(fc['precharge_hours'])} hours",
              f"Hours: {','.join([str(h) for h in fc['precharge_hours'][:4]])}")

    st.info(f"""
    **🟢 Pre-charge Recommendation:** Charge battery during hours **{fc['precharge_hours']}** (off-peak, < ₹4.5/kWh)  
    before anticipated peak demand at **{fc['peak_forecast_hour']:02d}:00**.  
    This strategy can pre-emptively reduce grid dependency during expensive peak hours.
    """)

# ── TAB 9: HOURLY SCHEDULE ──────────────────
with tabs[8]:
    st.markdown("#### 📋 Hourly Dispatch Schedule")

    algo_sel = st.selectbox("Select Algorithm",
                             [v.algorithm for v in algos.values()],
                             index=list(algos.keys()).index('bnb') if 'bnb' in algos else 0)
    sel_res = next(v for v in algos.values() if v.algorithm==algo_sel)

    rows=[]
    for h in range(24):
        hr=sel_res.hourly_allocation[h]
        total=hr['solar']+hr['battery']+hr['grid']
        s_pct=f"{hr['solar']/total*100:.0f}%" if total>0 else '0%'
        b_pct=f"{hr['battery']/total*100:.0f}%" if total>0 else '0%'
        g_pct=f"{hr['grid']/total*100:.0f}%" if total>0 else '0%'
        rows.append({
            'Hour':f"{h:02d}:00",
            'Load (kW)':f"{load[h]:.1f}",
            'Solar (kW)':f"{hr['solar']:.1f}",
            'Battery (kW)':f"{hr['battery']:.1f}",
            'Grid (kW)':f"{hr['grid']:.1f}",
            'Price (₹/kWh)':f"{price[h]:.2f}",
            f'Cost ({CURR_SYMBOLS.get(currency,"₹")})':fmt(hr['cost'],currency),
            'SOC (kWh)':f"{hr.get('soc',0):.1f}",
            'Mix (S/B/G)':f"{s_pct}/{b_pct}/{g_pct}"
        })

    df=pd.DataFrame(rows)
    st.dataframe(df,use_container_width=True,hide_index=True,
                 column_config={f'Cost ({CURR_SYMBOLS.get(currency,"₹")})':
                                st.column_config.TextColumn(width='medium')})

    # Download button
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button("📥 Download Schedule CSV",
                       data=csv_buf.getvalue(),
                       file_name=f"microgrid_schedule_{algo_sel.replace(' ','_')}.csv",
                       mime='text/csv')

    # Summary footer
    st.markdown(f"""
    ---
    **Total Cost:** {fmt(sel_res.total_cost,currency)} &nbsp;|&nbsp;
    **Savings:** {sel_res.savings_pct(baseline_cost):.1f}% &nbsp;|&nbsp;
    **Solar:** {sel_res.solar_used_kwh:.0f} kWh &nbsp;|&nbsp;
    **Battery:** {sel_res.battery_used_kwh:.0f} kWh &nbsp;|&nbsp;
    **Grid:** {sel_res.grid_used_kwh:.0f} kWh &nbsp;|&nbsp;
    **CO₂:** {sel_res.total_carbon_kg:.1f} kg
    """)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#4a6b8a;font-family:'JetBrains Mono';font-size:11px;padding:12px">
  Industrial Microgrid Energy Optimization System &nbsp;·&nbsp;
  Greedy · DP · Divide & Conquer · Backtracking · Branch & Bound · Hashing &nbsp;·&nbsp;
  8 Factory Blocks · Demand Response · Carbon Tracking · ROI Analysis · Anomaly Detection
</div>
""", unsafe_allow_html=True)
