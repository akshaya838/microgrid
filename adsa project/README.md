# ⚡ Industrial Microgrid Energy Optimization System

A production-ready Python + Streamlit dashboard for minimizing electricity costs
in an industrial facility with Solar, Battery, and Grid sources — featuring
6 formal optimization algorithms and advanced industrial features.

---

## 🚀 How to Run

### Step 1 — Install Python (3.9 or later)
Download from https://python.org/downloads

### Step 2 — Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Launch the app
```bash
streamlit run app.py
```

Your browser will open automatically at **http://localhost:8501**

---

## 📁 Project Structure

```
microgrid_optimizer/
├── energy_model.py     ← All algorithms, data models, and features
├── app.py              ← Streamlit dashboard UI
├── requirements.txt    ← Python dependencies
├── README.md           ← This file
└── sample_data.csv     ← (Optional) sample CSV for upload
```

---

## 🏭 Factory Blocks (8 Industrial Units)

| ID   | Block Name             | Priority  | Base Load | Can Shed | Can Defer |
|------|------------------------|-----------|-----------|----------|-----------|
| B01  | Furnace / Heat Treat   | Critical  | 180 kW    | No       | No        |
| B02  | CNC Machining          | High      | 120 kW    | 15%      | Yes       |
| B03  | Assembly Line          | High      | 90 kW     | 10%      | No        |
| B04  | Compressed Air         | Critical  | 75 kW     | No       | No        |
| B05  | HVAC / Cooling         | Normal    | 60 kW     | 25%      | Yes       |
| B06  | Welding Shop           | High      | 95 kW     | 20%      | Yes       |
| B07  | Lighting & Utilities   | Normal    | 35 kW     | 30%      | No        |
| B08  | Warehouse & Logistics  | Low       | 45 kW     | 40%      | Yes       |

---

## ⚙️ Algorithms Implemented

### 1. Greedy (Fractional Knapsack)
- Sort energy sources by cost/kWh: Solar(₹0) → Battery → Grid
- Greedy choice property: locally optimal allocation = globally optimal for fractional knapsack
- O(H × S log S) complexity

### 2. Dynamic Programming + Hashing
- State: `dp[hour][battery_level]`
- Transition: try 5 discharge fractions, recurse with updated SOC
- Memoization cache prevents re-computation: 240 states vs 5^24 without
- Demonstrates optimal substructure (Bellman's principle)

### 3. Divide & Conquer
- Split 24h horizon into halves recursively
- Recurrence: T(n) = 2T(n/2) + O(1)
- Recursion depth: log₂(24) ≈ 5 levels

### 4. Backtracking
- Try battery discharge fractions: 0%, 33%, 67%, 100%
- Prune branches where lower_bound ≥ best_found
- Time-limited to avoid 4^24 blowup

### 5. Branch & Bound
- Min-heap (priority queue) for best-first search
- Lower bound = greedy relaxation of remaining hours
- Dramatically fewer nodes explored vs backtracking

### 6. Hashing (Memoization)
- Python dict keyed by (hour, battery_level)
- Used inside DP algorithm — shows cache hit rates in UI

---

## 🆕 New Features

| Feature                | Description                                                        |
|------------------------|--------------------------------------------------------------------|
| Block-Level Opt.       | 8 factory blocks, each independently optimized by priority         |
| Demand Response        | Automatic load shedding/deferral during peak price hours           |
| Carbon Tracking        | CO₂ per source (Solar=0, Battery=0.02, Grid=0.82 kg/kWh)          |
| Anomaly Detection      | Z-score sliding-window spike/drop detection                        |
| Predictive Forecast    | EWMA + linear trend next-day demand prediction                     |
| Pre-charge Windows     | Off-peak battery pre-charge recommendations from forecast          |
| ROI / NPV Analysis     | Payback period, IRR, 15-year NPV for capex justification           |
| CSV Upload             | Load custom data from CSV/Excel (columns: hour, load, solar, price)|
| Multi-currency         | ₹ INR / $ USD / € EUR                                             |
| Download Schedule      | Export hourly dispatch plan as CSV                                 |

---

## 📊 CSV Upload Format

```csv
hour,load,solar,price
0,120,0,3.5
1,100,0,3.2
...
23,130,0,4.0
```

---

## 📐 Data Structures Used

| Structure         | Used In                                      |
|-------------------|----------------------------------------------|
| Arrays            | Load, solar, price 24h profiles              |
| 2D DP Table       | dp[hour][battery_level] states               |
| Hash Map (dict)   | DP memoization cache                         |
| Min-Heap (heapq)  | Branch & Bound node priority queue           |
| Recursion Tree    | Divide & Conquer implicit call stack         |
| Sliding Window    | Peak demand & anomaly detection              |
| Priority Queue    | Block-level greedy allocation                |
| Adjacency List    | Block dependency modeling                    |

---

## 🎓 Academic References

- Cormen et al., *Introduction to Algorithms*, 4th Ed. — DP, B&B, BT
- Bellman, *Dynamic Programming* (1957) — Optimal Substructure
- Dantzig, *Discrete-Variable Extremum Problems* (1957) — Knapsack
- CEA India Grid Emission Factor Report 2023 — Carbon factors
