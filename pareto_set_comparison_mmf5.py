import numpy as np
import matplotlib.pyplot as plt


from nsga2_mmf5 import nsga2_mmf5
from dn_nsga2_mmf5 import dn_nsga2_mmf5
from mo_pso_mmf5 import mo_pso_mmf5
from mo_ring_pso_scd_mmf5 import mo_ring_pso_scd_mmf5
from spea2_mmf5 import spea2_mmf5
from agd_mmf5 import agd_mmf5



def true_ps(n=1000):
    x1 = np.linspace(1, 3, n)

    s = np.sin(6*np.pi*np.abs(x1 - 2) + np.pi)

    # Two branches
    x2_upper = s
    x2_lower = s + 2

    X1 = np.column_stack([x1, x2_upper])
    X2 = np.column_stack([x1, x2_lower])

    return np.vstack([X1, X2])



def plot_ps(name, obtained_ps):

    true = true_ps()

    plt.figure(figsize=(6,5))


    plt.scatter(
        true[:,0],
        true[:,1],
        color='blue',
        marker='.',
        s=15,
        label='True PS'
    )

   
    plt.scatter(
        obtained_ps[:,0],
        obtained_ps[:,1],
        facecolors='none',
        edgecolors='red',
        marker='o',
        s=30,
        label='Obtained PS'
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title(f"Pareto Set - {name}")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{name}_PS.png", dpi=300)
    plt.show()



MAX_GEN = 100

print("Running AGD-MMOP...")
agd_res = agd_mmf5(max_gen=MAX_GEN)

print("Running NSGA-II...")
nsga2_res = nsga2_mmf5(max_gen=MAX_GEN)

print("Running DN-NSGA-II...")
dn_res = dn_nsga2_mmf5(max_gen=MAX_GEN)

print("Running MOPSO...")
mopso_res = mo_pso_mmf5(max_gen=MAX_GEN)

print("Running Ring-PSO...")
ring_res = mo_ring_pso_scd_mmf5(max_gen=MAX_GEN)

print("Running SPEA2...")
spea2_res = spea2_mmf5(max_gen=MAX_GEN)



plot_ps("AGD-MMOP", agd_res.ps)
plot_ps("NSGA-II", nsga2_res.ps)
plot_ps("DN-NSGA-II", dn_res.ps)
plot_ps("MOPSO", mopso_res.ps)
plot_ps("Ring-PSO", ring_res.ps)
plot_ps("SPEA2", spea2_res.ps)
