# RangeGuard Twin

A lightweight **digital twin of a simulated UAE EV charging network**. It keeps a live state of every charger, predicts stranding risk on each highway corridor with a machine learning model, and lets operators test "what if" scenarios before acting.

**Live demo:** https://rangeguardtwin.streamlit.app/

> All data in this project is simulated. No employer or confidential data is used.

![Live twin](live-twin.png)

## The problem

EV drivers on long UAE highway stretches can be stranded when a charger is faulty or busy. Network operators usually find out after it happens. A digital twin lets them see where risk is highest right now, and test fixes virtually before spending money or sending a crew.

## What it does

- **Live network state:** every charger is available, busy or offline, and the state evolves hour by hour in the simulation.
- **Stranding-risk prediction:** a machine learning model scores each corridor from 0 to 100%, shown as LOW, MEDIUM or HIGH.
- **Automatic alert:** the dashboard explains the worst corridor in plain language, for example which charger is offline and how long the charger-free stretch is.
- **Interactive map:** corridors are coloured by risk, and chargers are coloured by status.
- **Risk over time:** a chart tracks how risk changes as the simulation advances.
- **What-if tests:** take chargers offline, change the temperature and traffic, and compare the scenario against the live network.
- **Site ranking:** candidate locations for a new charger are ranked by risk reduction per cost (costs are illustrative).

![Risk over time](risk-over-time.png)
![What-if](what-if.png)

## How it works

```
Simulated chargers -> twin state -> Random Forest risk model -> dashboard, what-if, site ranking
```

- **Network:** 3 corridors (Abu Dhabi to Dubai, Abu Dhabi to Al Ain, Abu Dhabi to the western region) with 9 en-route chargers. Coordinates are approximate and distances are estimated.
- **Model:** a Random Forest regressor trained on 6,000 simulated network states. Features are the longest charger-free stretch, the share of chargers online, the share busy, temperature and traffic load.
- **Leakage control:** the risk target is not used as a feature, and the model is evaluated on a held-out 20% split. The error is shown in the app sidebar.
- **Heat effect:** usable range falls as temperature rises, so the same outage becomes riskier on a hot day.

## Tech stack

Python, Streamlit, pandas, NumPy, scikit-learn, pydeck.

## Run locally

The app is light and runs on an ordinary laptop. The model trains in about a second.

```
git clone https://github.com/AbdulHaleemHajaShareef/rangeguardtwin.git
cd rangeguardtwin
python -m venv venv
venv\Scripts\activate        # on macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
app.py                  Streamlit app: network, model, twin state and dashboard
requirements.txt        Python dependencies
.streamlit/config.toml  Dark theme
```

## Limitations

- The charger data and trip behaviour are simulated, so the model shows the approach and cannot be used as real-world predictions.
- The risk formula behind the simulated training data is a simplified assumption, not measured data.
- Costs for new charger sites are illustrative.

## Next steps

- Replace the simulator with live charger feeds (MQTT or an API, for example from ESP32 sensor nodes).
- Add real weather and traffic data.
- Validate the model against real outage and stranding records.
- Add alerts when a corridor crosses a risk threshold.

## Author

**Abdul Haleem Haja Shareef**
[LinkedIn](https://linkedin.com/in/abdulhaleemhajashareef) | [GitHub](https://github.com/AbdulHaleemHajaShareef)
