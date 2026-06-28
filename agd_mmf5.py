import numpy as np
import matplotlib.pyplot as plt
import time


N_ops = 2
POP_SIZE = 200 * N_ops
MAX_GEN = 100
RUNS = 21

np.random.seed(42)



def evaluate_mmf5(X):
    x1 = X[:, 0]
    x2 = X[:, 1]

    f1 = np.abs(x1 - 2)

    base = 1 - np.sqrt(np.abs(x1 - 2))
    s = np.sin(6*np.pi*np.abs(x1 - 2) + np.pi)

    cond = x2 <= 1

    f2 = np.where(
        cond,
        base + 2*(x2-s)**2,
        base + 2*(x2-2-s)**2
    )

    return np.column_stack([f1, f2])


def sin_term(x1):
    return np.sin(6*np.pi*np.abs(x1-2)+np.pi)



def true_pf(n=500):
    f1 = np.linspace(0,1,n)
    return np.column_stack([f1,1-np.sqrt(f1)])


def true_ps(n=400):
    x1 = np.linspace(1,3,n)
    s = sin_term(x1)

    return np.vstack([
        np.column_stack([x1,s]),
        np.column_stack([x1,s+2])
    ])



def non_dominated_sort(F):
    N = len(F)
    rank = np.zeros(N, dtype=int)

    for i in range(N):
        dominated = np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        dominated[i] = False
        rank[i] = np.sum(dominated)

    return rank



def get_grid(X, grid_size):
    return np.floor(X/grid_size).astype(int)


def density(grid):
    unique, counts = np.unique(
        grid,
        axis=0,
        return_counts=True
    )

    d = {
        tuple(u): c
        for u,c in zip(unique,counts)
    }

    return np.array([
        d[tuple(g)] for g in grid
    ])



def update_memory(grid, memory):
    unique = np.unique(grid, axis=0)

    for g in unique:
        key = tuple(g)

        if key not in memory:
            memory[key] = 0

        memory[key] += 1

    return memory


def history_penalty(grid, memory):
    return np.array([
        memory.get(tuple(g),0)
        for g in grid
    ])



def DE_sparse_grid(
        X,
        density_values,
        lb,
        ub,
        F_scale=0.6,
        CR=0.9):

    N,D = X.shape
    offspring = []

    probs = 1/(density_values + 1e-8)
    probs = probs/probs.sum()

    base_indices = np.random.choice(
        N,
        size=N,
        replace=True,
        p=probs
    )

    for i in range(N):

        base_idx = base_indices[i]

        idx = np.random.choice(
            N,
            2,
            replace=False
        )

        a = X[base_idx]
        b = X[idx[0]]
        c = X[idx[1]]

        mutant = a + F_scale*(b-c)
        mutant = np.clip(mutant, lb, ub)

        trial = X[i].copy()

        mask = np.random.rand(D) < CR

        if not np.any(mask):
            mask[np.random.randint(D)] = True

        trial[mask] = mutant[mask]

        offspring.append(trial)

    return np.array(offspring)



def IGD(PF_true, PF):
    return np.mean(
        np.min(
            np.linalg.norm(PF[:,None]-PF_true, axis=2),
            axis=1
        )
    )


def IGDX(PS_true, PS):
    return np.mean(
        np.min(
            np.linalg.norm(PS[:,None]-PS_true, axis=2),
            axis=1
        )
    )


def CR(PS_true, PS, tol=0.05):
    dist = np.linalg.norm(
        PS[:,None]-PS_true,
        axis=2
    )

    return np.mean(
        np.min(dist, axis=0) < tol
    )


def RPSP(PS_true, PS):
    return IGDX(PS_true,PS)/(CR(PS_true,PS)+1e-8)



def run_once(run_id):

    lb = np.array([1.0,-1.0])
    ub = np.array([3.0,3.0])

    X = np.random.uniform(
        lb,
        ub,
        (POP_SIZE,2)
    )

    F = evaluate_mmf5(X)

    memory = {}

    for gen in range(MAX_GEN):

        progress = gen/MAX_GEN

        grid_size = 0.2*(1-progress)+0.02

        current_grid = get_grid(X, grid_size)
        current_density = density(current_grid)

        Q = DE_sparse_grid(
            X,
            current_density,
            lb,
            ub
        )

        FQ = evaluate_mmf5(Q)

        Xc = np.vstack([X,Q])
        Fc = np.vstack([F,FQ])

        rank = non_dominated_sort(Fc)

        grid = get_grid(Xc, grid_size)

        d = density(grid)

        memory = update_memory(grid, memory)
        h_penalty = history_penalty(grid, memory)

        idx = np.lexsort((
            np.random.rand(len(Xc))*0.01,
            h_penalty,
            d,
            rank
        ))

        X = Xc[idx[:POP_SIZE]]
        F = Fc[idx[:POP_SIZE]]

    igd = IGD(true_pf(),F)
    igdx = IGDX(true_ps(),X)
    rpsp = RPSP(true_ps(),X)

    print(
        f"Run {run_id+1:2d} | "
        f"IGD: {igd:.4E} | "
        f"IGDX: {igdx:.4E} | "
        f"RPSP: {rpsp:.4E}"
    )

    return igd, igdx, rpsp, X, F



if __name__ == "__main__":

    igd_all = []
    igdx_all = []
    rpsp_all = []

    best_igd = np.inf
    best_X = None
    best_F = None

    start = time.time()

    for i in range(RUNS):

        igd, igdx, rpsp, X, F = run_once(i)

        igd_all.append(igd)
        igdx_all.append(igdx)
        rpsp_all.append(rpsp)

        if igd < best_igd:
            best_igd = igd
            best_X = X
            best_F = F

    print("\n========== FINAL SUMMARY ==========")
    print(f"Mean IGD   : {np.mean(igd_all):.4E}")
    print(f"Mean IGDX  : {np.mean(igdx_all):.4E}")
    print(f"Mean RPSP  : {np.mean(rpsp_all):.4E}")
    print(f"Total Time : {time.time()-start:.2f} sec")

    PF_true = true_pf()
    PS_true = true_ps()

    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(PF_true[:,0], PF_true[:,1], 'r+', label='True PF')
    plt.plot(best_F[:,0], best_F[:,1], 'bo',
             fillstyle='none', label='Obtained PF')
    plt.title("Pareto Front")
    plt.grid()
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(PS_true[:,0], PS_true[:,1], 'r+', label='True PS')
    plt.plot(best_X[:,0], best_X[:,1], 'bo',
             fillstyle='none', label='Obtained PS')
    plt.title("Pareto Set")
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()
