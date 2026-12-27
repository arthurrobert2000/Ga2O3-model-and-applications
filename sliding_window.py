import numpy as np
from model import simulate_photocurrent_endpoints
from sklearn.metrics import r2_score
from scipy import stats
import sklearn
import json

TASKS = {
    "slope":       lambda w: stats.linregress(np.arange(len(w)), w).slope,
    "mean_square": lambda w: np.mean(w**2),
    "variance":    np.var,
    "difference":  lambda w: w[-1] - w[0],
}

def virtual_nodes(signal, vn):
    return np.array([signal[vn-1-i:len(signal)-i] for i in range(vn)])

def run_experiment(path, Task, Period, Lambda=0, Length=200000, Width=20, Alpha2=0.0001):
    U = np.random.uniform(0, 1, Length)

    task = TASKS[Task]
    Target = np.empty((1, Length - Width + 1))
    for idx in range(Length - Width + 1) :
        Target[0, idx] = task(U[idx : idx + Width])
      
    with open(path) as f:
      params = json.load(f)

    k1, e1, c1 = params["k_1"], params["e_1"], params["c_1"]
    k2, e2, c2 = params["k_2"], params["e_2"], params["c_2"]
    baseline = params["baseline"]

    out = simulate_photocurrent_endpoints(U, k1, e1, c1, k2, e2, c2, baseline, period=Period, Lambda=Lambda)
        
    Output = virtual_nodes(out["I_end"], Width)
    
    W_out = Target @ Output.T @ np.linalg.pinv(Output @ Output.T + Alpha2 * np.eye(Width))

    Prediction = W_out @ Output

    NMSE = sklearn.metrics.root_mean_squared_error(Target[0], Prediction[0])/np.std(Target[0])
  
    return NMSE


# choose the parameter folder, feedback and task settings here
NMSE = run_experiment(path="parameters_1Hz_15mA.json", Task="slope", Period=1.0, Lambda=0)
