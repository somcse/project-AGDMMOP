import time
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


N_ops = 2
POP_SIZE = 200 * N_ops
MAX_GEN = 100
RUNS = 21

np.random.seed(42)


@dataclass(frozen=True)
class Benchmark:
    name: str
    lb: np.ndarray
    ub: np.ndarray
    n_ops: int
    evaluator: callable
    true_pf: callable
    true_ps: callable


def mmf_sin(x1):
    return np.sin(6 * np.pi * np.abs(x1 - 2) + np.pi)


def g_mmf10(x):
    return 2 - np.exp(-((x - 0.2) ** 2) / 0.004) - 0.8 * np.exp(-((x - 0.6) ** 2) / 0.4)


def g_wave(x, n_ps=2):
    return 2 - np.exp(-2 * np.log(2) * ((x - 0.1) / 0.8) ** 2) * np.sin(n_ps * np.pi * x) ** 6


def dtlz2_shape(X, g):
    x1 = X[:, 0]
    x2 = X[:, 1]
    factor = 1 + g
    f1 = factor * np.cos(0.5 * np.pi * x1) * np.cos(0.5 * np.pi * x2)
    f2 = factor * np.cos(0.5 * np.pi * x1) * np.sin(0.5 * np.pi * x2)
    f3 = factor * np.sin(0.5 * np.pi * x1)
    return np.column_stack([f1, f2, f3])


def unit_sphere_pf(n=50):
    a = np.linspace(0, 1, n)
    b = np.linspace(0, 1, n)
    A, B = np.meshgrid(a, b)
    X = np.column_stack([A.ravel(), B.ravel(), np.zeros(A.size)])
    return dtlz2_shape(X, np.zeros(len(X)))


def evaluate_mmf1(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    f1 = np.abs(x1 - 2)
    f2 = 1 - f1 + 2 * (x2 - np.sin(6 * np.pi * f1 + np.pi)) ** 2
    return np.column_stack([f1, f2])


def true_pf_mmf1(n=500):
    f1 = np.linspace(0, 1, n)
    return np.column_stack([f1, 1 - f1])


def true_ps_mmf1(n=500):
    x1 = np.linspace(1, 3, n)
    return np.column_stack([x1, mmf_sin(x1)])


def evaluate_mmf10_l(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.column_stack([x1, g_mmf10(x2) / x1])


def true_ps_mmf10_l(n=500):
    x1 = np.linspace(0.1, 1.1, n)
    return np.vstack([
        np.column_stack([x1, np.full(n, 0.2)]),
        np.column_stack([x1, np.full(n, 0.6)]),
    ])


def true_pf_mmf10_l(n=500):
    f1 = np.linspace(0.1, 1.1, n)
    return np.vstack([
        np.column_stack([f1, np.full(n, g_mmf10(0.2)) / f1]),
        np.column_stack([f1, np.full(n, g_mmf10(0.6)) / f1]),
    ])


def evaluate_mmf11_l(X):
    x1 = X[:, 0]
    x2 = X[:, 1]
    return np.column_stack([x1, g_wave(x2, 2) / x1])


def true_ps_mmf11_l(n=500):
    x1 = np.linspace(0.1, 1.1, n)
    return np.vstack([
        np.column_stack([x1, np.full(n, 0.25)]),
        np.column_stack([x1, np.full(n, 0.75)]),
    ])


def true_pf_mmf11_l(n=500):
    f1 = np.linspace(0.1, 1.1, n)
    return np.vstack([
        np.column_stack([f1, np.full(n, g_wave(0.25, 2)) / f1]),
        np.column_stack([f1, np.full(n, g_wave(0.75, 2)) / f1]),
    ])


def h_mmf12(f1, g, q=4):
    ratio = f1 / g
    return 1 - ratio**2 - ratio * np.sin(2 * np.pi * q * f1)


def evaluate_mmf12_l(X):
    f1 = X[:, 0]
    g = g_wave(X[:, 1], 2)
    return np.column_stack([f1, g * h_mmf12(f1, g)])


def true_ps_mmf12_l(n=500):
    x1 = np.linspace(0, 1, n)
    return np.vstack([
        np.column_stack([x1, np.full(n, 0.25)]),
        np.column_stack([x1, np.full(n, 0.75)]),
    ])


def true_pf_mmf12_l(n=500):
    return evaluate_mmf12_l(true_ps_mmf12_l(n))


def evaluate_mmf13_l(X):
    x1 = X[:, 0]
    t = X[:, 1] + X[:, 2]
    return np.column_stack([x1, g_wave(t, 2) / x1])


def true_ps_mmf13_l(n=500):
    x1 = np.linspace(0.1, 1.1, n)
    x2 = np.linspace(0.1, 1.1, n)
    ps = []
    for target in (0.25, 0.75):
        x3 = target - x2
        valid = (x3 >= 0.1) & (x3 <= 1.1)
        x1v = np.interp(np.linspace(0, 1, np.sum(valid)), [0, 1], [0.1, 1.1])
        ps.append(np.column_stack([x1v, x2[valid], x3[valid]]))
    return np.vstack(ps)


def true_pf_mmf13_l(n=500):
    f1 = np.linspace(0.1, 1.1, n)
    return np.vstack([
        np.column_stack([f1, np.full(n, g_wave(0.25, 2)) / f1]),
        np.column_stack([f1, np.full(n, g_wave(0.75, 2)) / f1]),
    ])


def evaluate_mmf15_l(X):
    return dtlz2_shape(X, g_wave(X[:, 2], 2))


def true_ps_mmf15_l(n=50):
    a = np.linspace(0, 1, n)
    b = np.linspace(0, 1, n)
    A, B = np.meshgrid(a, b)
    base = np.column_stack([A.ravel(), B.ravel()])
    return np.vstack([
        np.column_stack([base, np.full(len(base), 0.25)]),
        np.column_stack([base, np.full(len(base), 0.75)]),
    ])


def true_pf_mmf15_l(n=50):
    return np.vstack([
        dtlz2_shape(unit_sphere_ps_xy(n), np.full(n * n, g_wave(0.25, 2))),
        dtlz2_shape(unit_sphere_ps_xy(n), np.full(n * n, g_wave(0.75, 2))),
    ])


def unit_sphere_ps_xy(n=50):
    a = np.linspace(0, 1, n)
    b = np.linspace(0, 1, n)
    A, B = np.meshgrid(a, b)
    return np.column_stack([A.ravel(), B.ravel(), np.zeros(A.size)])


def evaluate_mmf15_a_l(X):
    t = X[:, 2] - 0.5 * np.sin(np.pi * X[:, 0])
    return dtlz2_shape(X, g_wave(t, 2))


def true_ps_mmf15_a_l(n=50):
    base = unit_sphere_ps_xy(n)[:, :2]
    global_x3 = 0.5 * np.sin(np.pi * base[:, 0]) + 0.25
    local_x3 = 0.5 * np.sin(np.pi * base[:, 0]) + 0.75
    global_ps = np.column_stack([base, np.clip(global_x3, 0, 1)])
    local_ps = np.column_stack([base, np.clip(local_x3, 0, 1)])
    return np.vstack([global_ps, local_ps])


def true_pf_mmf15_a_l(n=50):
    return evaluate_mmf15_a_l(true_ps_mmf15_a_l(n))


def g_mmf16(x, n_global, n_local):
    global_part = 2 - np.sin(2 * n_global * np.pi * x) ** 2
    shifted = 2 * (x - 0.5)
    local_part = 2 - np.exp(-2 * np.log(2) * shifted**2) * np.sin(n_local * np.pi * shifted) ** 6
    return np.where(x < 0.5, global_part, local_part)


def make_evaluate_mmf16(n_global, n_local):
    def evaluate(X):
        return dtlz2_shape(X, g_mmf16(X[:, 2], n_global, n_local))

    return evaluate


def true_ps_mmf16(n_global, n_local, n=50):
    base = unit_sphere_ps_xy(n)[:, :2]
    rows = []
    for i in range(1, n_global + 1):
        rows.append(np.column_stack([base, np.full(len(base), (2 * i - 1) / (4 * n_global))]))
    for i in range(1, n_local + 1):
        rows.append(np.column_stack([base, np.full(len(base), 0.5 + (2 * i - 1) / (4 * n_local))]))
    return np.vstack(rows)


def make_true_ps_mmf16(n_global, n_local):
    return lambda n=50: true_ps_mmf16(n_global, n_local, n)


def make_true_pf_mmf16(n_global, n_local):
    evaluator = make_evaluate_mmf16(n_global, n_local)
    return lambda n=50: evaluator(true_ps_mmf16(n_global, n_local, n))


BENCHMARKS = {
    "MMF1": Benchmark("MMF1", np.array([1.0, -1.0]), np.array([3.0, 1.0]), 2, evaluate_mmf1, true_pf_mmf1, true_ps_mmf1),
    "MMF10_l": Benchmark("MMF10_l", np.array([0.1, 0.1]), np.array([1.1, 1.1]), 2, evaluate_mmf10_l, true_pf_mmf10_l, true_ps_mmf10_l),
    "MMF11_l": Benchmark("MMF11_l", np.array([0.1, 0.1]), np.array([1.1, 1.1]), 2, evaluate_mmf11_l, true_pf_mmf11_l, true_ps_mmf11_l),
    "MMF12_l": Benchmark("MMF12_l", np.array([0.0, 0.0]), np.array([1.0, 1.0]), 2, evaluate_mmf12_l, true_pf_mmf12_l, true_ps_mmf12_l),
    "MMF13_l": Benchmark("MMF13_l", np.array([0.1, 0.1, 0.1]), np.array([1.1, 1.1, 1.1]), 2, evaluate_mmf13_l, true_pf_mmf13_l, true_ps_mmf13_l),
    "MMF15_l": Benchmark("MMF15_l", np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 2, evaluate_mmf15_l, true_pf_mmf15_l, true_ps_mmf15_l),
    "MMF15_a_l": Benchmark("MMF15_a_l", np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 2, evaluate_mmf15_a_l, true_pf_mmf15_a_l, true_ps_mmf15_a_l),
    "MMF16_l1": Benchmark("MMF16_l1", np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 3, make_evaluate_mmf16(2, 1), make_true_pf_mmf16(2, 1), make_true_ps_mmf16(2, 1)),
    "MMF16_l2": Benchmark("MMF16_l2", np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 3, make_evaluate_mmf16(1, 2), make_true_pf_mmf16(1, 2), make_true_ps_mmf16(1, 2)),
    "MMF16_l3": Benchmark("MMF16_l3", np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]), 4, make_evaluate_mmf16(2, 2), make_true_pf_mmf16(2, 2), make_true_ps_mmf16(2, 2)),
}


def non_dominated_sort(F):
    rank = np.zeros(len(F), dtype=int)
    for i in range(len(F)):
        dominated = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        dominated[i] = False
        rank[i] = np.sum(dominated)
    return rank


def get_grid(X, grid_size):
    return np.floor(X / grid_size).astype(int)


def density(grid):
    unique, counts = np.unique(grid, axis=0, return_counts=True)
    d = {tuple(u): c for u, c in zip(unique, counts)}
    return np.array([d[tuple(g)] for g in grid])


def update_memory(grid, memory):
    for g in np.unique(grid, axis=0):
        key = tuple(g)
        memory[key] = memory.get(key, 0) + 1
    return memory


def history_penalty(grid, memory):
    return np.array([memory.get(tuple(g), 0) for g in grid])


def de_sparse_grid(X, density_values, lb, ub, F_scale=0.6, CR=0.9):
    n, d = X.shape
    offspring = []
    probs = 1 / (density_values + 1e-8)
    probs = probs / probs.sum()
    base_indices = np.random.choice(n, size=n, replace=True, p=probs)

    for i in range(n):
        idx = np.random.choice(n, 2, replace=False)
        mutant = X[base_indices[i]] + F_scale * (X[idx[0]] - X[idx[1]])
        mutant = np.clip(mutant, lb, ub)
        trial = X[i].copy()
        mask = np.random.rand(d) < CR
        if not np.any(mask):
            mask[np.random.randint(d)] = True
        trial[mask] = mutant[mask]
        offspring.append(trial)

    return np.array(offspring)


def IGD(PF_true, PF):
    return np.mean(np.min(np.linalg.norm(PF[:, None] - PF_true, axis=2), axis=1))


def IGDX(PS_true, PS):
    return np.mean(np.min(np.linalg.norm(PS[:, None] - PS_true, axis=2), axis=1))


def CR(PS_true, PS, tol=0.05):
    dist = np.linalg.norm(PS[:, None] - PS_true, axis=2)
    return np.mean(np.min(dist, axis=0) < tol)


def RPSP(PS_true, PS):
    return IGDX(PS_true, PS) / (CR(PS_true, PS) + 1e-8)


def run_once(benchmark, run_id):
    pop_size = 200 * benchmark.n_ops
    X = np.random.uniform(benchmark.lb, benchmark.ub, (pop_size, len(benchmark.lb)))
    F = benchmark.evaluator(X)
    memory = {}

    for gen in range(MAX_GEN):
        progress = gen / MAX_GEN
        grid_size = 0.2 * (1 - progress) + 0.02
        current_density = density(get_grid(X, grid_size))
        Q = de_sparse_grid(X, current_density, benchmark.lb, benchmark.ub)
        FQ = benchmark.evaluator(Q)

        Xc = np.vstack([X, Q])
        Fc = np.vstack([F, FQ])
        rank = non_dominated_sort(Fc)
        grid = get_grid(Xc, grid_size)
        d = density(grid)
        memory = update_memory(grid, memory)
        h_penalty = history_penalty(grid, memory)

        idx = np.lexsort((np.random.rand(len(Xc)) * 0.01, h_penalty, d, rank))
        X = Xc[idx[:pop_size]]
        F = Fc[idx[:pop_size]]

    pf_true = benchmark.true_pf()
    ps_true = benchmark.true_ps()
    igd = IGD(pf_true, F)
    igdx = IGDX(ps_true, X)
    rpsp = RPSP(ps_true, X)

    print(
        f"Run {run_id + 1:2d} | "
        f"IGD: {igd:.4E} | "
        f"IGDX: {igdx:.4E} | "
        f"RPSP: {rpsp:.4E}"
    )

    return igd, igdx, rpsp, X, F


def scatter_plot(ax, data, style, label):
    if data.shape[1] == 2:
        ax.plot(data[:, 0], data[:, 1], style, label=label)
    else:
        ax.scatter(data[:, 0], data[:, 1], data[:, 2], marker=style[1], label=label)


def plot_results(benchmark, best_X, best_F):
    PF_true = benchmark.true_pf()
    PS_true = benchmark.true_ps()

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d" if best_F.shape[1] == 3 else None)
    scatter_plot(ax1, PF_true, "r+", "True PF")
    scatter_plot(ax1, best_F, "bo", "Obtained PF")
    ax1.set_title(f"{benchmark.name} Pareto Front")
    ax1.grid()
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2, projection="3d" if best_X.shape[1] == 3 else None)
    scatter_plot(ax2, PS_true, "r+", "True PS")
    scatter_plot(ax2, best_X, "bo", "Obtained PS")
    ax2.set_title(f"{benchmark.name} Pareto Set")
    ax2.grid()
    ax2.legend()

    plt.tight_layout()
    plt.show()


def run_benchmark(name):
    benchmark = BENCHMARKS[name]
    igd_all = []
    igdx_all = []
    rpsp_all = []
    best_igd = np.inf
    best_X = None
    best_F = None
    start = time.time()

    for i in range(RUNS):
        igd, igdx, rpsp, X, F = run_once(benchmark, i)
        igd_all.append(igd)
        igdx_all.append(igdx)
        rpsp_all.append(rpsp)

        if igd < best_igd:
            best_igd = igd
            best_X = X
            best_F = F

    print("\n========== FINAL SUMMARY ==========")
    print(f"Benchmark  : {benchmark.name}")
    print(f"Mean IGD   : {np.mean(igd_all):.4E}")
    print(f"Mean IGDX  : {np.mean(igdx_all):.4E}")
    print(f"Mean RPSP  : {np.mean(rpsp_all):.4E}")
    print(f"Total Time : {time.time() - start:.2f} sec")

    plot_results(benchmark, best_X, best_F)
