
# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Params:
    zeta: float = 0.025
    wn: float = 25.0
    theta: float = 0.0045
    Cp: float = 4.2e-8
    R: float = 100e3
    alpha: float = 1.0
    beta: float = 1.0e4
    zeta_b: float = 0.025
    wb: float = 5000.0
    g: float = 0.03

P = Params()

def rk4_step(f, t, y, dt, args):
    k1 = f(t, y, *args)
    k2 = f(t + 0.5*dt, y + 0.5*dt*k1, *args)
    k3 = f(t + 0.5*dt, y + 0.5*dt*k2, *args)
    k4 = f(t + dt, y + dt*k3, *args)
    return y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def simulate(model: str, A: float, omega: float, P: Params, t_avg_cycles: int = 12, settle_cycles: int = 12):
    T = 2*np.pi/omega
    dt = T/300.0
    t_settle = settle_cycles*T
    t_avg = t_avg_cycles*T
    t_end = t_settle + t_avg
    nsteps = int(np.ceil(t_end/dt))
    y = np.array([0.0, 0.0, 0.0])
    t = 0.0
    xs = np.empty(nsteps+1); vs = np.empty(nsteps+1); ts = np.empty(nsteps+1)
    xs[0]=y[0]; vs[0]=y[2]; ts[0]=0.0

    def rhs_linear(t, y, A, omega, P):
        x, xd, v = y
        vd = -(v/P.R + P.theta*xd)/P.Cp
        xdd = -2*P.zeta*P.wn*xd - (P.wn**2)*x + P.theta*v + A*np.sin(omega*t)
        return np.array([xd, xdd, vd])

    def rhs_duffing(t, y, A, omega, P):
        x, xd, v = y
        vd = -(v/P.R + P.theta*xd)/P.Cp
        xdd = -2*P.zeta*P.wn*xd + P.alpha*x - P.beta*(x**3) + P.theta*v + A*np.sin(omega*t)
        return np.array([xd, xdd, vd])

    def rhs_impact(t, y, A, omega, P):
        x, xd, v = y
        vd = -(v/P.R + P.theta*xd)/P.Cp
        in_contact = x >= P.g
        if not in_contact:
            xdd = -2*P.zeta*P.wn*xd - (P.wn**2)*x + P.theta*v + A*np.sin(omega*t)
        else:
            xdd = -2*(P.zeta*P.wn + P.zeta_b*P.wb)*xd - (P.wn**2)*x - (P.wb**2)*(x - P.g) + P.theta*v + A*np.sin(omega*t)
        return np.array([xd, xdd, vd])

    rhs = {"linear": rhs_linear, "duffing": rhs_duffing, "impact": rhs_impact}[model]

    for k in range(1, nsteps+1):
        y = rk4_step(rhs, t, y, dt, (A, omega, P))
        t += dt
        xs[k]=y[0]; vs[k]=y[2]; ts[k]=t

    mask = ts >= (t_end - t_avg)
    v_rms = np.sqrt(np.mean(vs[mask]**2))
    Pm = (v_rms**2)/P.R
    return ts, xs, vs, Pm, v_rms

def pm_linear_analitico(A, omega, P: Params):
    j = 1j
    Ze = (1.0/P.R) + j*omega*P.Cp
    Zm = (P.wn**2 - omega**2) + j*(2*P.zeta*P.wn*omega)
    V = (j*omega*P.theta*A) / (Ze*Zm + j*omega*(P.theta**2))
    Pm = (np.abs(V)**2) / (2.0*P.R)
    return float(np.real(Pm))

def sweep_and_save(models=("linear","duffing","impact"),
                   A_list=(2.5, 5.0, 9.81),
                   omegas=np.arange(5.0, 45.0+1e-9, 1.0),
                   g_list=(0.05, 0.03, 0.01),
                   outdir="resultados_q3"):
    out = Path(outdir); out.mkdir(exist_ok=True, parents=True)
    for A in A_list:
        if "linear" in models:
            data = []
            for w in omegas:
                _, _, _, Pm_num, _ = simulate("linear", A, w, P)
                Pm_an = pm_linear_analitico(A, w, P)
                data.append((w, Pm_num, Pm_an))
            df = pd.DataFrame(data, columns=["omega", "Pm_num", "Pm_analitico"])
            csv = out/f"Pm_linear_A{str(A).replace('.','p')}.csv"; df.to_csv(csv, index=False)
            plt.figure(); plt.plot(df["omega"], df["Pm_num"], label="Numérico")
            plt.plot(df["omega"], df["Pm_analitico"], '--', label="Analítico")
            plt.xlabel(r'$\omega$ [rad/s]'); plt.ylabel(r'$P_m$ [W]'); plt.title(f'Linear — A={A} m/s²')
            plt.legend(); figpath = out/f"Pm_vs_omega_LINEAR_A{str(A).replace('.','p')}.png"
            plt.savefig(figpath, dpi=160, bbox_inches="tight"); plt.close()

        if "duffing" in models:
            data = []
            for w in omegas:
                _, _, _, Pm_num, _ = simulate("duffing", A, w, P)
                data.append((w, Pm_num))
            df = pd.DataFrame(data, columns=["omega", "Pm"])
            csv = out/f"Pm_duffing_A{str(A).replace('.','p')}.csv"; df.to_csv(csv, index=False)
            plt.figure(); plt.plot(df["omega"], df["Pm"], label="Biestável (Duffing)")
            plt.xlabel(r'$\omega$ [rad/s]'); plt.ylabel(r'$P_m$ [W]')
            plt.title(f'Biestável — A={A} m/s² (α={P.alpha}, β={P.beta})')
            plt.legend(); figpath = out/f"Pm_vs_omega_DUFFING_A{str(A).replace('.','p')}.png"
            plt.savefig(figpath, dpi=160, bbox_inches="tight"); plt.close()

        if "impact" in models:
            for g in g_list:
                P.g = g
                data = []
                for w in omegas:
                    _, _, _, Pm_num, _ = simulate("impact", A, w, P)
                    data.append((w, Pm_num))
                df = pd.DataFrame(data, columns=["omega", "Pm"])
                tag_g = f"g{str(g).replace('.','p')}"
                csv = out/f"Pm_impact_A{str(A).replace('.','p')}_{tag_g}.csv"; df.to_csv(csv, index=False)
                plt.figure(); plt.plot(df["omega"], df["Pm"], label=f'Batente (g={g} m)')
                plt.xlabel(r'$\omega$ [rad/s]'); plt.ylabel(r'$P_m$ [W]')
                plt.title(f'Batente — A={A} m/s², g={g} m (ζ_b={P.zeta_b}, ω_b={P.wb} rad/s)')
                plt.legend(); figpath = out/f"Pm_vs_omega_IMPACT_A{str(A).replace('.','p')}_{tag_g}.png"
                plt.savefig(figpath, dpi=160, bbox_inches="tight"); plt.close()

if __name__ == "__main__":
    sweep_and_save()
