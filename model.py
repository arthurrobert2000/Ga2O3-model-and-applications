import numpy as np

def simulate_photocurrent_endpoints(
    duty_cycles,
    k1, e1, c1, k2, e2, c2, baseline,
    period=None,
    T_on=None,
    T_off=None,
    n1_0=0.0,
    n2_0=0.0,
    Lambda = 0      # feedback gain
):
  
    duty_cycles = np.asarray(duty_cycles, dtype=float)
    n_cycles = len(duty_cycles)

    r1, r2 = k1 + e1, k2 + e2
    ss1, ss2 = k1 / r1, k2 / r2

    t_end = np.empty(n_cycles)
    I_end = np.empty(n_cycles)
    n1_end = np.empty(n_cycles)
    n2_end = np.empty(n_cycles)
    duty_cycles_real = np.empty(n_cycles)

    n1, n2 = n1_0, n2_0
    t_cursor = 0.0

    for idx in range(n_cycles):
        if Lambda == 0 :
          ton = (duty_cycles[idx] * np.exp(Lambda * (baseline + c1 * n1 + c2 * n2))/(1 - duty_cycles[idx] + duty_cycles[idx] * np.exp(Lambda * (baseline + c1 * n1 + c2 * n2)))) * period
        else : 
          ton = duty_cycles[idx] * period

        toff = period - ton

        n1_mid = ss1 + (n1 - ss1) * np.exp(-r1 * ton)
        n2_mid = ss2 + (n2 - ss2) * np.exp(-r2 * ton)

        n1 = n1_mid * np.exp(-e1 * toff)
        n2 = n2_mid * np.exp(-e2 * toff)

        t_cursor += ton + toff
        t_end[idx] = t_cursor
        duty_cycles_real[idx] = ton / period
        n1_end[idx] = n1
        n2_end[idx] = n2
        I_end[idx] = baseline + c1 * n1 + c2 * n2

    return dict(
        t_end=t_end, I_end=I_end,
        n1_end=n1_end, n2_end=n2_end,
        duty_cycles=duty_cycles_real, T_on=T_on, T_off=T_off,
    )
