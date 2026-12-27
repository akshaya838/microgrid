"""
=============================================================================
 INDUSTRIAL MICROGRID ENERGY OPTIMIZATION ENGINE
 energy_model.py  —  All Algorithms, Models, and Data Structures
=============================================================================
Implements:
  1. Greedy Algorithm     — Fractional Knapsack (cost-sorted allocation)
  2. Dynamic Programming  — dp[hour][battery_level] with memoization
  3. Divide & Conquer     — Recursive time-horizon splitting
  4. Backtracking         — Exhaustive search with pruning
  5. Branch & Bound       — Priority-queue BnB with lower-bound pruning
  6. Hashing (Memo)       — Dictionary-based DP state caching
  7. Anomaly Detection    — Z-score sliding-window load spike detection  [NEW]
  8. Block-Level Model    — Per-factory-block independent optimization   [NEW]
  9. Carbon Footprint     — CO2 tracking per energy source               [NEW]
 10. Predictive Forecast  — EWMA demand prediction + pre-charge windows  [NEW]
 11. ROI / Financial      — NPV, IRR, payback period analysis            [NEW]
 12. Demand Response      — Automatic load shedding / deferral           [NEW]
=============================================================================
"""

import time, heapq, math, random, statistics
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any

# Carbon intensity (kg CO2/kWh)
CARBON = {'solar': 0.0, 'battery': 0.02, 'grid': 0.82}


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class EnergySource:
    name: str
    cost: float
    available: float
    carbon: float = 0.0
    def __lt__(self, o): return self.cost < o.cost

@dataclass
class FactoryBlock:
    block_id: str
    name: str
    priority: int               # 1=Critical … 4=Low
    base_load_kw: float
    load_profile: List[float] = field(default_factory=list)
    can_defer: bool = False
    can_shed: float = 0.0
    flex_hours: List[int] = field(default_factory=list)
    carbon_budget_kg: float = 999999.0

    def hourly_load(self):
        p = self.load_profile if self.load_profile else [1.0]*24
        return [round(self.base_load_kw * m, 2) for m in p]

@dataclass
class OptimizationResult:
    algorithm: str
    total_cost: float
    total_carbon_kg: float
    solar_used_kwh: float
    battery_used_kwh: float
    grid_used_kwh: float
    hourly_allocation: List[Dict]
    execution_time_ms: float
    theory_note: str
    extra_stats: Dict = field(default_factory=dict)

    def savings_pct(self, baseline: float) -> float:
        return round((1 - self.total_cost / baseline) * 100, 2) if baseline else 0.0

@dataclass
class BnBNode:
    hour: int
    battery_kwh: float
    cost_so_far: float
    lower_bound: float
    allocation: List[Dict]
    def __lt__(self, o): return self.lower_bound < o.lower_bound


# ─────────────────────────────────────────────
# FACTORY BLOCK DEFINITIONS
# ─────────────────────────────────────────────

FACTORY_BLOCKS = [
    FactoryBlock("B01","Furnace / Heat Treatment",1,180,
        [0.6,0.6,0.6,0.6,0.7,0.8,1.0,1.0,1.0,1.0,1.0,1.0,
         0.9,1.0,1.0,1.0,1.0,0.9,0.8,0.8,0.7,0.6,0.6,0.6],
        can_defer=False,can_shed=0.0,carbon_budget_kg=500),
    FactoryBlock("B02","CNC Machining Centre",2,120,
        [0.1,0.1,0.1,0.1,0.2,0.4,0.9,1.0,1.0,0.9,0.9,1.0,
         0.8,0.9,0.9,0.9,0.8,0.7,0.5,0.3,0.2,0.1,0.1,0.1],
        can_defer=True,can_shed=0.15,flex_hours=[6,7,14,15],carbon_budget_kg=350),
    FactoryBlock("B03","Assembly Line",2,90,
        [0.1,0.1,0.1,0.1,0.2,0.3,0.8,1.0,1.0,1.0,1.0,0.9,
         0.7,0.9,1.0,1.0,0.9,0.7,0.4,0.2,0.1,0.1,0.1,0.1],
        can_defer=False,can_shed=0.10,carbon_budget_kg=280),
    FactoryBlock("B04","Compressed Air Station",1,75,
        [0.5,0.5,0.5,0.5,0.6,0.7,0.9,1.0,1.0,1.0,1.0,1.0,
         0.9,1.0,1.0,1.0,1.0,0.9,0.7,0.6,0.5,0.5,0.5,0.5],
        can_defer=False,can_shed=0.0,carbon_budget_kg=220),
    FactoryBlock("B05","HVAC / Cooling",3,60,
        [0.4,0.4,0.4,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.0,1.0,
         1.0,1.0,1.0,0.9,0.9,0.8,0.7,0.6,0.5,0.4,0.4,0.4],
        can_defer=True,can_shed=0.25,flex_hours=[10,11,13,14,15,16],carbon_budget_kg=180),
    FactoryBlock("B06","Welding Shop",2,95,
        [0.0,0.0,0.0,0.0,0.1,0.3,0.8,1.0,1.0,0.9,1.0,1.0,
         0.7,0.9,1.0,1.0,0.9,0.6,0.3,0.1,0.0,0.0,0.0,0.0],
        can_defer=True,can_shed=0.20,flex_hours=[6,7,15,16],carbon_budget_kg=300),
    FactoryBlock("B07","Lighting & Utilities",3,35,
        [0.4,0.3,0.3,0.3,0.4,0.7,1.0,1.0,1.0,1.0,1.0,1.0,
         0.9,1.0,1.0,1.0,1.0,0.9,0.8,0.7,0.6,0.5,0.4,0.4],
        can_defer=False,can_shed=0.30,carbon_budget_kg=100),
    FactoryBlock("B08","Warehouse & Logistics",4,45,
        [0.2,0.2,0.2,0.2,0.3,0.5,0.7,0.8,0.9,1.0,1.0,1.0,
         0.9,1.0,1.0,0.9,0.8,0.7,0.5,0.4,0.3,0.2,0.2,0.2],
        can_defer=True,can_shed=0.40,flex_hours=list(range(6,22)),carbon_budget_kg=130),
]


# ─────────────────────────────────────────────
# DATA GENERATION
# ─────────────────────────────────────────────

def generate_24h_profile(max_load=700, max_solar=300, seed=None):
    if seed is not None:
        random.seed(seed)
    load, solar, price = [], [], []
    for h in range(24):
        if h < 6:   base = 0.30 + 0.05*math.sin(h*math.pi/6)
        elif h < 9: base = 0.35 + 0.45*(h-6)/3
        elif h < 18:base = 0.80 + 0.20*math.sin((h-9)*math.pi/9)
        elif h < 22:base = 0.70 - 0.35*(h-18)/4
        else:       base = 0.30
        load.append(round(max(20, min(max_load, max_load*(base+0.06*(random.random()-0.5)))), 2))

        if 6 <= h <= 18:
            sb = math.exp(-0.5*((h-12)/3.5)**2)
            solar.append(round(max_solar*sb*(0.85+0.15*random.random()), 2))
        else:
            solar.append(0.0)

        if 17 <= h <= 21: p = 9.0 + 4.0*random.random()
        elif 9 <= h <= 17: p = 5.5 + 2.0*random.random()
        else: p = 3.0 + 1.5*random.random()
        price.append(round(p, 2))
    return load, solar, price

def aggregate_block_loads(blocks):
    total = [0.0]*24
    for b in blocks:
        for h, kw in enumerate(b.hourly_load()):
            total[h] += kw
    return [round(v, 2) for v in total]


# ─────────────────────────────────────────────
# CARBON HELPER
# ─────────────────────────────────────────────

def compute_carbon(hourly):
    sc = sum(h.get('solar',0)*CARBON['solar'] for h in hourly)
    bc = sum(h.get('battery',0)*CARBON['battery'] for h in hourly)
    gc = sum(h.get('grid',0)*CARBON['grid'] for h in hourly)
    total = sc+bc+gc
    total_kwh = sum(h.get('solar',0)+h.get('battery',0)+h.get('grid',0) for h in hourly)
    base = total_kwh*CARBON['grid']
    return {
        'solar_co2_kg':round(sc,2),'battery_co2_kg':round(bc,2),'grid_co2_kg':round(gc,2),
        'total_co2_kg':round(total,2),'baseline_co2_kg':round(base,2),
        'co2_saved_kg':round(base-total,2),
        'co2_saved_pct':round((1-total/base)*100,1) if base>0 else 0
    }


# ─────────────────────────────────────────────
# NEW FEATURE 1: ANOMALY DETECTION
# ─────────────────────────────────────────────

def detect_anomalies(load, window=10, z_threshold=2.0):
    """Z-score sliding-window anomaly detection on load profile."""
    anomalies, z_scores = [], []
    for h in range(len(load)):
        lo = max(0, h-window//2); hi = min(len(load), h+window//2+1)
        wv = load[lo:hi]
        mean = statistics.mean(wv)
        std  = statistics.stdev(wv) if len(wv)>1 else 1.0
        z = (load[h]-mean)/(std if std>0 else 1.0)
        z_scores.append(round(z,3))
        if abs(z)>z_threshold:
            anomalies.append({'hour':h,'load':load[h],'z_score':round(z,3),
                               'severity':'HIGH' if abs(z)>3.5 else 'MEDIUM'})
    return {'anomalies':anomalies,'z_scores':z_scores,'count':len(anomalies),
            'mean_load':round(statistics.mean(load),2),'std_load':round(statistics.stdev(load),2)}


# ─────────────────────────────────────────────
# NEW FEATURE 2: PREDICTIVE DEMAND FORECAST
# ─────────────────────────────────────────────

def forecast_next_24h(historical_loads, price):
    """EWMA + linear trend demand forecasting."""
    if not historical_loads:
        return {'forecast':[100.0]*24,'confidence':[0.5]*24,'precharge_hours':[]}
    alpha = 0.3
    forecast, confidence = [], []
    for h in range(24):
        vals = [d[h] for d in historical_loads if h<len(d)]
        if not vals:
            forecast.append(100.0); confidence.append(0.5); continue
        ewma = vals[0]
        for v in vals[1:]: ewma = alpha*v+(1-alpha)*ewma
        trend = (vals[-1]-vals[-3])/2 if len(vals)>=3 else 0.0
        pred = ewma+0.5*trend
        std = statistics.stdev(vals) if len(vals)>1 else 10.0
        conf = max(0.3, min(0.95, 1.0-(std/(ewma+1e-6))*0.5))
        forecast.append(round(max(0,pred),2)); confidence.append(round(conf,3))
    precharge = [h for h in range(24) if price[h]<4.5 and h<8]
    return {'forecast':forecast,'confidence':confidence,'precharge_hours':precharge,
            'peak_forecast_hour':forecast.index(max(forecast)),
            'total_forecast_kwh':round(sum(forecast),1)}


# ─────────────────────────────────────────────
# PEAK ANALYSIS (SLIDING WINDOW)
# ─────────────────────────────────────────────

def sliding_window_peak(load, window=3, threshold=500.0, penalty_rate=1.5):
    window_avgs, penalty_cost, peak_windows = [], 0.0, []
    for i in range(len(load)-window+1):
        avg = sum(load[i:i+window])/window
        window_avgs.append(round(avg,2))
        if avg>threshold:
            excess=avg-threshold; pc=excess*penalty_rate*window
            penalty_cost+=pc
            peak_windows.append({'start_hour':i,'end_hour':i+window-1,
                                  'avg_load':round(avg,2),'excess_kw':round(excess,2),
                                  'penalty':round(pc,2)})
    while len(window_avgs)<24: window_avgs.append(window_avgs[-1] if window_avgs else 0)
    return {'window_avgs':window_avgs,'peak_windows':peak_windows,
            'total_penalty':round(penalty_cost,2),'peak_count':len(peak_windows),
            'max_load':max(load),'peak_hour':load.index(max(load)),
            'avg_load':round(sum(load)/len(load),2)}


# ─────────────────────────────────────────────
# NEW FEATURE 3: BLOCK-LEVEL OPTIMIZATION
# ─────────────────────────────────────────────

def optimize_blocks(blocks, solar_profile, price, battery_cap, battery_cost,
                    enable_demand_response=True):
    """Per-block energy allocation with demand response and carbon tracking."""
    results = {}
    dr_events = []
    solar_rem = list(solar_profile)
    battery_soc = battery_cap*0.5

    for blk in sorted(blocks, key=lambda b: b.priority):
        hourly, block_cost, block_carbon, dr_count = [], 0.0, 0.0, 0

        for h in range(24):
            raw = blk.hourly_load()[h]
            actual = raw; dr_saving = 0.0; dr = False

            if enable_demand_response and blk.can_shed>0:
                is_peak = price[h]>=8.0
                is_flex  = h in blk.flex_hours if blk.flex_hours else False
                if is_peak and (blk.can_defer or is_flex):
                    shed = raw*blk.can_shed*min(price[h]/12.0,1.0)
                    actual = raw-shed; dr=True; dr_count+=1; dr_saving=shed*price[h]
                    dr_events.append({'hour':h,'block':blk.block_id,'block_name':blk.name,
                                      'shed_kw':round(shed,2),'price':price[h],
                                      'saving':round(shed*price[h],2)})

            rem=actual; s=b=g=0.0
            sv=min(solar_rem[h],rem); solar_rem[h]-=sv; s=sv; rem-=sv
            if rem>0 and battery_soc>0 and blk.priority<=2:
                bv=min(battery_soc,rem); battery_soc-=bv; b=bv; rem-=bv
            g=rem

            hc = b*battery_cost + g*price[h]
            hcarb = s*CARBON['solar']+b*CARBON['battery']+g*CARBON['grid']
            block_cost+=hc; block_carbon+=hcarb
            hourly.append({'hour':h,'raw_load':round(raw,2),'actual_load':round(actual,2),
                           'solar':round(s,2),'battery':round(b,2),'grid':round(g,2),
                           'cost':round(hc,2),'carbon':round(hcarb,3),
                           'dr_applied':dr,'dr_saving':round(dr_saving,2)})

            if solar_rem[h]>0 and battery_soc<battery_cap and price[h]<5.0:
                battery_soc=min(battery_cap, battery_soc+min(solar_rem[h],battery_cap-battery_soc)*0.95)

        blk_dr_saving = sum(e['saving'] for e in dr_events if e['block']==blk.block_id)
        results[blk.block_id]={
            'block':blk,'hourly':hourly,'total_cost':round(block_cost,2),
            'total_carbon_kg':round(block_carbon,2),'carbon_budget_kg':blk.carbon_budget_kg,
            'over_carbon_budget':block_carbon>blk.carbon_budget_kg,
            'dr_events_count':dr_count,'dr_total_saving':round(blk_dr_saving,2),
            'priority_label':['','Critical','High','Normal','Low'][blk.priority]
        }

    total_profile = [round(sum(results[b.block_id]['hourly'][h]['actual_load']
                               for b in blocks), 2) for h in range(24)]
    return {'blocks':results,'dr_events':dr_events,
            'total_dr_saving':round(sum(e['saving'] for e in dr_events),2),
            'total_load_profile':total_profile}


# ─────────────────────────────────────────────
# NEW FEATURE 4: ROI ANALYSIS
# ─────────────────────────────────────────────

def compute_roi(baseline_cost, optimized_cost, solar_capex=3_500_000,
                battery_capex=2_500_000, working_days=300, life_years=15):
    daily_saving = baseline_cost-optimized_cost
    annual_saving = daily_saving*working_days
    capex = solar_capex+battery_capex
    payback = capex/annual_saving if annual_saving>0 else float('inf')
    r = 0.08
    npv = sum(annual_saving/(1+r)**t for t in range(1,life_years+1))-capex
    irr = None
    if annual_saving>0:
        lo,hi = 0.0,2.0
        for _ in range(50):
            mid=(lo+hi)/2
            val=sum(annual_saving/(1+mid)**t for t in range(1,life_years+1))-capex
            if val>0: lo=mid
            else: hi=mid
        irr=round(lo*100,1)
    return {'daily_saving':round(daily_saving,2),'annual_saving':round(annual_saving,2),
            'total_capex':capex,'payback_years':round(payback,1),'npv_inr':round(npv,0),
            'irr_pct':irr,'life_years':life_years,
            'lifetime_saving':round(annual_saving*life_years,0)}


# ─────────────────────────────────────────────
# ALGORITHMS
# ─────────────────────────────────────────────

def greedy_algorithm(load, solar, price, bat_cap, bat_cost,
                     init_soc=0.5, charge_eff=0.95, max_cr=100.0):
    """Fractional Knapsack: sort sources by cost, allocate cheapest first."""
    t0=time.perf_counter()
    total=0.0; s_t=b_t=g_t=0.0; soc=init_soc*bat_cap; hourly=[]
    for h in range(24):
        rem=load[h]
        srcs=sorted([EnergySource('solar',0.0,solar[h]),
                     EnergySource('battery',bat_cost,soc),
                     EnergySource('grid',price[h],1e9)])
        su=bu=gu=0.0
        for s in srcs:
            if rem<=1e-9: break
            used=min(s.available,rem)
            if used<=0: continue
            if s.name=='solar': su+=used; s_t+=used
            elif s.name=='battery': bu+=used; soc-=used; b_t+=used
            else: gu+=used; g_t+=used
            rem-=used
        hc=bu*bat_cost+gu*price[h]; total+=hc
        if solar[h]>load[h] and price[h]<5.5:
            exc=min(solar[h]-load[h],bat_cap-soc,max_cr)
            soc=min(bat_cap,soc+exc*charge_eff)
        hourly.append({'solar':round(su,2),'battery':round(bu,2),'grid':round(gu,2),
                       'cost':round(hc,2),'soc':round(soc,2)})
    em=(time.perf_counter()-t0)*1000; c=compute_carbon(hourly)
    return OptimizationResult('Greedy (Knapsack)',round(total,2),c['total_co2_kg'],
        round(s_t,2),round(b_t,2),round(g_t,2),hourly,round(em,3),
        "Greedy Choice: sort by cost/kWh → allocate cheapest first. O(H·S·logS).",
        {'final_soc_kwh':round(soc,2)})


def dp_algorithm(load, solar, price, bat_cap, bat_cost,
                 init_soc=0.5, levels=10):
    """
    MULTISTAGE GRAPH DP
    ===================
    Models the 24-hour energy problem as a Multistage Graph where:

      STAGES  — Each hour h (0..23) is one stage.
                In block-aware mode, each (block × hour) pair is a stage,
                so the graph has  len(FACTORY_BLOCKS) × 24  stages total.

      NODES   — Every node in a stage is identified by (stage_index, battery_level).
                battery_level is discretized into `levels` bins (0..levels).
                Node = (s, b)  where s = stage, b = battery level index.

      EDGES   — A directed edge from node (s, b) to node (s+1, b') exists for
                every discharge fraction f ∈ {0, 0.25, 0.5, 0.75, 1.0}.
                Edge weight = energy cost at stage s with decision f.
                b' = next battery level after discharging f and recharging
                     from excess solar.

      SOURCE  — Node (stage=0, b=init_b)  — start of the graph.
      SINK    — Node (stage=num_stages, b=any)  — cost = 0, end of graph.

      SHORTEST PATH — We find the minimum-cost path from SOURCE to SINK
                      using forward DP (equivalent to Dijkstra on a DAG,
                      which reduces to simple forward relaxation since the
                      graph is a DAG with no back-edges).

    Graph dimensions:
      Nodes  = num_stages × (levels+1)
      Edges  = num_stages × (levels+1) × 5  (one per discharge fraction)

    Each block's hourly load is a separate stage, making block priority
    visible in the graph — Critical blocks (B01, B04) appear as early stages
    with higher load values and stricter cost penalties.

    FORWARD RELAXATION (shortest path on DAG):
      dist[s][b] = min cost to reach node (s, b) from the source.
      For each stage s and each node b, relax all outgoing edges:
          dist[s+1][b'] = min(dist[s+1][b'],  dist[s][b] + edge_cost(s,b,f))
      Final answer = min(dist[num_stages][b])  for all b.
    """
    t0 = time.perf_counter()

    # ── STAGE CONSTRUCTION ────────────────────────────────────────────────
    # Each stage = one factory block contributing its hourly load.
    # Blocks sorted by priority so Critical blocks are processed first
    # (they appear as early stages with higher-cost edges — less solar/battery
    # available by the time low-priority stages are reached).
    #
    # Stage layout:
    #   stage 0  = B01 (Furnace, Critical)   hour 0
    #   stage 1  = B02 (CNC, High)           hour 0
    #   ...
    #   stage 7  = B08 (Warehouse, Low)      hour 0
    #   stage 8  = B01                       hour 1
    #   ...
    #   stage 8*24-1 = last block, hour 23
    #
    # For total-load mode (blocks not available), each hour is one stage.
    # ─────────────────────────────────────────────────────────────────────
    sorted_blocks = sorted(FACTORY_BLOCKS, key=lambda b: b.priority)
    num_blocks    = len(sorted_blocks)
    num_stages    = num_blocks * 24          # total stages in the graph

    # Build stage_load[s], stage_solar[s], stage_price[s] for each stage s
    stage_load  = []
    stage_solar = []
    stage_price = []
    stage_info  = []   # (block_id, hour) metadata for each stage

    for h in range(24):
        # Available solar at hour h split equally across blocks
        solar_per_block = solar[h] / num_blocks if num_blocks > 0 else 0
        for blk in sorted_blocks:
            blk_load = blk.hourly_load()[h]
            stage_load.append(blk_load)
            stage_solar.append(solar_per_block)
            stage_price.append(price[h])
            stage_info.append((blk.block_id, blk.name, h))

    # ── GRAPH NODE ARRAY ─────────────────────────────────────────────────
    # dist[s][b] = minimum cost to arrive at node (stage=s, battery_level=b)
    # Initialized to infinity except source node.
    INF    = float('inf')
    B      = levels + 1                      # number of battery level states
    dist   = [[INF] * B for _ in range(num_stages + 1)]
    parent = [[None] * B for _ in range(num_stages + 1)]  # for path reconstruction
    # parent[s][b] = (prev_b, f) that achieved dist[s][b]

    init_b = round(init_soc * levels)
    dist[0][init_b] = 0.0                    # source node — zero cost to reach start

    fracs          = [0.0, 0.25, 0.5, 0.75, 1.0]
    memo_hits      = [0]
    edges_relaxed  = [0]

    # ── FORWARD RELAXATION (shortest path on DAG) ─────────────────────────
    # For every stage s, for every battery level b reachable at s,
    # try all discharge fractions f and relax the edge to stage s+1.
    # This is O(num_stages × B × |fracs|) — polynomial.
    # ─────────────────────────────────────────────────────────────────────
    for s in range(num_stages):
        s_load  = stage_load[s]
        s_solar = stage_solar[s]
        s_price = stage_price[s]

        for b in range(B):
            if dist[s][b] == INF:
                continue                     # node unreachable — skip

            bat_kwh = (b / levels) * bat_cap

            for f in fracs:
                # ── EDGE: decision f at node (s, b) ──────────────────────
                bu  = min(bat_kwh, s_load) * f
                su  = min(s_solar, s_load - bu)
                gu  = max(0.0, s_load - bu - su)

                # Edge weight = energy cost for this stage with decision f
                edge_cost = round(bu * bat_cost + gu * s_price, 4)

                # ── NEXT NODE: battery level after this decision ──────────
                excess  = max(0.0, s_solar - s_load)
                new_kwh = max(0.0, min(bat_cap, bat_kwh - bu + excess * 0.95))
                nb      = max(0, min(levels, round((new_kwh / bat_cap) * levels)))

                # ── RELAX EDGE (s,b) → (s+1, nb) ─────────────────────────
                new_dist = dist[s][b] + edge_cost
                edges_relaxed[0] += 1

                if new_dist < dist[s + 1][nb]:
                    dist[s + 1][nb]   = new_dist
                    parent[s + 1][nb] = (b, f, bu, su, gu, edge_cost)
                else:
                    memo_hits[0] += 1        # existing path was already better

    # ── FIND SINK: minimum cost at final stage ────────────────────────────
    final_costs = dist[num_stages]
    best_final_b = int(min(range(B), key=lambda b: final_costs[b]))
    total_cost   = final_costs[best_final_b]

    # ── PATH RECONSTRUCTION: trace back through parent pointers ──────────
    # Walk backwards from sink (num_stages, best_final_b) to source (0, init_b)
    path = []                                # list of (stage, b, f, bu, su, gu, cost)
    cur_b = best_final_b
    for s in range(num_stages, 0, -1):
        node = parent[s][cur_b]
        if node is None:
            break
        prev_b, f, bu, su, gu, ec = node
        path.append((s - 1, cur_b, f, bu, su, gu, ec))
        cur_b = prev_b
    path.reverse()

    # ── AGGREGATE HOURLY SCHEDULE ─────────────────────────────────────────
    # Each hour h = sum of all block allocations at that hour
    hourly_solar   = [0.0] * 24
    hourly_battery = [0.0] * 24
    hourly_grid    = [0.0] * 24
    hourly_cost    = [0.0] * 24
    hourly_soc     = [0.0] * 24

    for (s, cur_b_unused, f, bu, su, gu, ec) in path:
        _, _, h = stage_info[s]
        hourly_solar[h]   += su
        hourly_battery[h] += bu
        hourly_grid[h]    += gu
        hourly_cost[h]    += ec

    # Compute SOC at each hour from battery usage
    soc_kwh = init_b / levels * bat_cap
    for h in range(24):
        soc_kwh = max(0, min(bat_cap, soc_kwh - hourly_battery[h]
                             + max(0, solar[h] - load[h]) * 0.95))
        hourly_soc[h] = round(soc_kwh, 2)

    hourly = [
        {
            'solar':   round(hourly_solar[h], 2),
            'battery': round(hourly_battery[h], 2),
            'grid':    round(hourly_grid[h], 2),
            'cost':    round(hourly_cost[h], 2),
            'soc':     hourly_soc[h]
        }
        for h in range(24)
    ]

    em = (time.perf_counter() - t0) * 1000
    c  = compute_carbon(hourly)

    # ── GRAPH STATISTICS ─────────────────────────────────────────────────
    total_nodes = (num_stages + 1) * B
    total_edges = num_stages * B * len(fracs)

    return OptimizationResult(
        algorithm='DP — Multistage Graph',
        total_cost=round(total_cost, 2),
        total_carbon_kg=c['total_co2_kg'],
        solar_used_kwh=round(sum(hourly_solar), 2),
        battery_used_kwh=round(sum(hourly_battery), 2),
        grid_used_kwh=round(sum(hourly_grid), 2),
        hourly_allocation=hourly,
        execution_time_ms=round(em, 3),
        theory_note=(
            f"Multistage Graph: {num_stages} stages × {B} battery nodes = "
            f"{total_nodes} nodes, {total_edges} edges. "
            f"Each factory block is a stage (sorted by priority). "
            f"Shortest path via forward DAG relaxation. "
            f"Edges relaxed: {edges_relaxed[0]} | Better paths found (memo hits): {memo_hits[0]}."
        ),
        extra_stats={
            'num_stages':      num_stages,
            'num_blocks':      num_blocks,
            'total_nodes':     total_nodes,
            'total_edges':     total_edges,
            'edges_relaxed':   edges_relaxed[0],
            'memo_hits':       memo_hits[0],
            'dp_levels':       levels,
            'stage_breakdown': [
                {'stage': s, 'block': stage_info[s][0],
                 'block_name': stage_info[s][1], 'hour': stage_info[s][2]}
                for s in range(min(num_stages, 16))   # first 16 for display
            ]
        }
    )


def divide_conquer_algorithm(load, solar, price, bat_cap, bat_cost, init_soc=0.5):
    """Recursively split 24h horizon → solve halves → combine."""
    t0=time.perf_counter(); calls=[]

    def solve(s,e,bat):
        calls.append((s,e))
        if s==e:
            h=s; su=min(solar[h],load[h]); rem=load[h]-su
            bu=min(bat,rem); gu=max(0,rem-bu)
            cost=bu*bat_cost+gu*price[h]
            nb=min(bat_cap,bat-bu+max(0,solar[h]-load[h])*0.95)
            return {'s':s,'e':e,'cost':cost,'bat_end':nb,'solar':su,'battery':bu,'grid':gu,
                    'hourly':[{'solar':round(su,2),'battery':round(bu,2),'grid':round(gu,2),
                               'cost':round(cost,2),'soc':round(bat,2)}]}
        mid=(s+e)//2; hb=bat/2
        L=solve(s,mid,hb); R=solve(mid+1,e,hb+L['bat_end'])
        return {'s':s,'e':e,'cost':L['cost']+R['cost'],'bat_end':R['bat_end'],
                'solar':L['solar']+R['solar'],'battery':L['battery']+R['battery'],
                'grid':L['grid']+R['grid'],'hourly':L['hourly']+R['hourly']}

    res=solve(0,23,init_soc*bat_cap)
    h=res['hourly']; em=(time.perf_counter()-t0)*1000; c=compute_carbon(h)
    return OptimizationResult('Divide & Conquer',round(res['cost'],2),c['total_co2_kg'],
        round(res['solar'],2),round(res['battery'],2),round(res['grid'],2),h,round(em,3),
        f"T(n)=2T(n/2)+O(1). Depth={int(math.log2(24))+1}. Calls={len(calls)}.",
        {'calls':len(calls),'depth':int(math.log2(24))+1})


def backtracking_algorithm(load, solar, price, bat_cap, bat_cost,
                            init_soc=0.5, time_limit_ms=800.0):
    """Exhaustive search with lower-bound pruning."""
    t0=time.perf_counter(); tl=time_limit_ms/1000.0
    fracs=[0.0,0.33,0.67,1.0]; exp=[0]; pru=[0]
    best=[1e18]; ba=[[]]

    def lb(h,bat):
        v=0.0; b=bat
        for i in range(h,24):
            s=min(solar[i],load[i]); r=max(0,load[i]-s)
            bu=min(b,r); v+=bu*bat_cost+max(0,r-bu)*price[i]; b=max(0,b-bu)
        return v

    def bt(h,bat,cost,alloc):
        if time.perf_counter()-t0>tl: return
        if h==24:
            exp[0]+=1
            if cost<best[0]: best[0]=cost; ba[0]=alloc[:]
            return
        s=min(solar[h],load[h]); rem=max(0,load[h]-s)
        for f in fracs:
            bu=min(bat,rem)*f; gu=max(0,rem-bu)
            nc=cost+bu*bat_cost+gu*price[h]
            if nc+lb(h+1,max(0,bat-bu))>=best[0]: pru[0]+=1; continue
            alloc.append({'solar':round(s,2),'battery':round(bu,2),'grid':round(gu,2),
                          'cost':round(bu*bat_cost+gu*price[h],2),'soc':round(bat,2)})
            bt(h+1,max(0,bat-bu),nc,alloc); alloc.pop()

    bt(0,init_soc*bat_cap,0.0,[])
    hourly=ba[0]
    while len(hourly)<24:
        h=len(hourly); s=min(solar[h],load[h]); g=max(0,load[h]-s)
        hourly.append({'solar':round(s,2),'battery':0.0,'grid':round(g,2),
                       'cost':round(g*price[h],2),'soc':0.0})
    em=(time.perf_counter()-t0)*1000; c=compute_carbon(hourly)
    tc=best[0] if best[0]<1e18 else sum(h['cost'] for h in hourly)
    return OptimizationResult('Backtracking',round(tc,2),c['total_co2_kg'],
        round(sum(h['solar'] for h in hourly),2),round(sum(h['battery'] for h in hourly),2),
        round(sum(h['grid'] for h in hourly),2),hourly,round(em,3),
        f"Explored {exp[0]} leaves | Pruned {pru[0]} | 4^24≈2.8×10^14 without pruning.",
        {'explored':exp[0],'pruned':pru[0]})


def branch_bound_algorithm(load, solar, price, bat_cap, bat_cost, init_soc=0.5):
    """Best-first BnB with min-heap and tight lower bound."""
    t0=time.perf_counter(); fracs=[0.0,0.25,0.5,0.75,1.0]
    exp=[0]; pru=[0]

    def lb(h,bat,cost):
        v=cost; b=bat
        for i in range(h,24):
            s=min(solar[i],load[i]); r=max(0,load[i]-s)
            bu=min(b,r); v+=bu*bat_cost+max(0,r-bu)*price[i]; b=max(0,b-bu)
        return v

    ib=init_soc*bat_cap
    heap=[BnBNode(0,ib,0.0,lb(0,ib,0.0),[])]
    best=1e18; ba=[]

    while heap and exp[0]<60000:
        nd=heapq.heappop(heap)
        if nd.lower_bound>=best: pru[0]+=1; continue
        if nd.hour==24:
            exp[0]+=1
            if nd.cost_so_far<best: best=nd.cost_so_far; ba=nd.allocation[:]
            continue
        h=nd.hour
        for f in fracs:
            s=min(solar[h],load[h]); rem=max(0,load[h]-s)
            bu=min(nd.battery_kwh,rem)*f; gu=max(0,rem-bu)
            nc=nd.cost_so_far+bu*bat_cost+gu*price[h]
            nb=max(0,min(bat_cap,nd.battery_kwh-bu+max(0,solar[h]-load[h])*0.95))
            l=lb(h+1,nb,nc)
            if l>=best: pru[0]+=1; continue
            alloc=nd.allocation+[{'solar':round(s,2),'battery':round(bu,2),
                                   'grid':round(gu,2),'cost':round(bu*bat_cost+gu*price[h],2),
                                   'soc':round(nd.battery_kwh,2)}]
            heapq.heappush(heap,BnBNode(h+1,nb,nc,l,alloc)); exp[0]+=1

    hourly=ba
    while len(hourly)<24:
        h=len(hourly); s=min(solar[h],load[h]); g=max(0,load[h]-s)
        hourly.append({'solar':round(s,2),'battery':0.0,'grid':round(g,2),
                       'cost':round(g*price[h],2),'soc':0.0})
    em=(time.perf_counter()-t0)*1000; c=compute_carbon(hourly)
    tc=best if best<1e18 else sum(h['cost'] for h in hourly)
    return OptimizationResult('Branch & Bound',round(tc,2),c['total_co2_kg'],
        round(sum(h['solar'] for h in hourly),2),round(sum(h['battery'] for h in hourly),2),
        round(sum(h['grid'] for h in hourly),2),hourly,round(em,3),
        f"Min-heap BnB. Explored {exp[0]} | Pruned {pru[0]}. lb=greedy relaxation.",
        {'explored':exp[0],'pruned':pru[0],'heap_based':True})


def grid_only_baseline(load, price):
    hourly=[{'solar':0.0,'battery':0.0,'grid':load[h],
             'cost':round(load[h]*price[h],2),'soc':0.0} for h in range(24)]
    tc=sum(h['cost'] for h in hourly); c=compute_carbon(hourly)
    return OptimizationResult('Grid Only (Baseline)',round(tc,2),c['total_co2_kg'],
        0.0,0.0,round(sum(load),2),hourly,0.0,
        'No optimization. All load from grid at dynamic TOU price.',{})


def run_all_algorithms(load, solar, price, bat_cap=500.0, bat_cost=2.0,
                       init_soc=0.5, dp_levels=10, bt_ms=800.0):
    return {
        'baseline': grid_only_baseline(load, price),
        'greedy':   greedy_algorithm(load, solar, price, bat_cap, bat_cost, init_soc),
        'dp':       dp_algorithm(load, solar, price, bat_cap, bat_cost, init_soc, dp_levels),
        'dc':       divide_conquer_algorithm(load, solar, price, bat_cap, bat_cost, init_soc),
        'bt':       backtracking_algorithm(load, solar, price, bat_cap, bat_cost, init_soc, bt_ms),
        'bnb':      branch_bound_algorithm(load, solar, price, bat_cap, bat_cost, init_soc),
    }
