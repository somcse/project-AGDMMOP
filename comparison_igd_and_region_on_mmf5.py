import numpy as np
import matplotlib.pyplot as plt


from nsga2_mmf5 import nsga2_mmf5
from dn_nsga2_mmf5 import dn_nsga2_mmf5
from mo_pso_mmf5 import mo_pso_mmf5
from mo_ring_pso_scd_mmf5 import mo_ring_pso_scd_mmf5
from spea2_mmf5 import spea2_mmf5
from agd_11 import agd_11



def true_pf(n=500):
    f1 = np.linspace(0,1,n)
    return np.column_stack([f1, 1-np.sqrt(f1)])


def IGD(PF_true, PF):
    return np.mean(
        np.min(
            np.linalg.norm(PF[:,None] - PF_true, axis=2),
            axis=1
        )
    )


def sin_term(x1):
    return np.sin(6*np.pi*np.abs(x1 - 2) + np.pi)


def classify_region(X):
    x1 = X[:,0]
    x2 = X[:,1]
    s = sin_term(x1)
    return np.abs(x2 - s) < np.abs(x2 - (s + 2))



def track_algorithm(run_func, max_gen=100, name="Alg"):

    print(f"Running {name}...")

    result = run_func(max_gen=max_gen)

    if hasattr(result, "igd_history"):
        return result.igd_history, result.prop_history

    igd_hist = []
    prop_hist = []

    for g in range(1, max_gen+1):
        r = run_func(max_gen=g)
        X = r.ps
        F = r.pf

        igd_hist.append(IGD(true_pf(), F))
        prop_hist.append(np.mean(classify_region(X)))

    return igd_hist, prop_hist



def plot_individual(name, igd, prop, igd_ylim, prop_ylim):

    # IGD (smaller figure)
    plt.figure(figsize=(4.5,3))
    plt.plot(igd, linewidth=2)
    plt.xlabel("Generation")
    plt.ylabel("IGD")
    plt.title(f"{name} - IGD")
    plt.ylim(igd_ylim)
    plt.xlim(0, len(igd)-1)
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"agd_mmf5_region_balanced_{name}_igd.png", dpi=300)
    plt.close()

    # Region (NO SMOOTHING)
    plt.figure(figsize=(4.5,3))
    plt.plot(prop, linewidth=2)
    plt.axhline(0.5, linestyle='--', color='red')
    plt.xlabel("Generation")
    plt.ylabel("Region Proportion")
    plt.title(f"{name} - Region")
    plt.ylim(prop_ylim)
    plt.xlim(0, len(prop)-1)
    plt.grid()
    plt.tight_layout()
    plt.savefig(f"agd_mmf5_region_balanced_{name}_region.png", dpi=300)
    plt.close()



MAX_GEN = 100

agd_igd, agd_prop = track_algorithm(agd_11, MAX_GEN, "AGD-MMOP")
nsga2_igd, nsga2_prop = track_algorithm(nsga2_mmf5, MAX_GEN, "NSGA-II")
dn_igd, dn_prop = track_algorithm(dn_nsga2_mmf5, MAX_GEN, "DN-NSGA-II")
mopso_igd, mopso_prop = track_algorithm(mo_pso_mmf5, MAX_GEN, "MOPSO")
ring_igd, ring_prop = track_algorithm(mo_ring_pso_scd_mmf5, MAX_GEN, "Ring-PSO")
spea2_igd, spea2_prop = track_algorithm(spea2_mmf5, MAX_GEN, "SPEA2")



all_igd = np.concatenate([agd_igd, nsga2_igd, dn_igd, mopso_igd, ring_igd, spea2_igd])
igd_ylim = (min(all_igd), max(all_igd))

all_prop = np.concatenate([agd_prop, nsga2_prop, dn_prop, mopso_prop, ring_prop, spea2_prop])
prop_ylim = (min(all_prop), max(all_prop))



plot_individual("AGD-MMOP", agd_igd, agd_prop, igd_ylim, prop_ylim)
plot_individual("NSGA-II", nsga2_igd, nsga2_prop, igd_ylim, prop_ylim)
plot_individual("DN-NSGA-II", dn_igd, dn_prop, igd_ylim, prop_ylim)
plot_individual("MOPSO", mopso_igd, mopso_prop, igd_ylim, prop_ylim)
plot_individual("Ring-PSO", ring_igd, ring_prop, igd_ylim, prop_ylim)
plot_individual("SPEA2", spea2_igd, spea2_prop, igd_ylim, prop_ylim)



plt.figure(figsize=(8,5))

plt.plot(agd_igd, label="AGD-MMOP", linewidth=3)
plt.plot(nsga2_igd, '--', label="NSGA-II")
plt.plot(dn_igd, '--', label="DN-NSGA-II")
plt.plot(mopso_igd, '--', label="MOPSO")
plt.plot(ring_igd, '--', label="Ring-PSO")
plt.plot(spea2_igd, '--', label="SPEA2")

plt.xlabel("Generation")
plt.ylabel("IGD")
plt.title("IGD Comparison (MMF5)")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("comparison_igd.png", dpi=300)
plt.show()



plt.figure(figsize=(8,5))

plt.plot(agd_prop, label="AGD-MMOP", linewidth=3)
plt.plot(nsga2_prop, '--', label="NSGA-II")
plt.plot(dn_prop, '--', label="DN-NSGA-II")
plt.plot(mopso_prop, '--', label="MOPSO")
plt.plot(ring_prop, '--', label="Ring-PSO")
plt.plot(spea2_prop, '--', label="SPEA2")

plt.axhline(0.5, linestyle='--', color='red', label="Ideal")

plt.xlabel("Generation")
plt.ylabel("Region Proportion")
plt.title("Region Distribution Comparison (MMF5)")
plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("comparison_region.png", dpi=300)
plt.show()
