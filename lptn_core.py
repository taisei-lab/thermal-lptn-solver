"""熱回路網 (LPTN) の計算コア。GUI に依存しないため、単体でテスト・再利用できる。"""
import numpy as np

# --- 単位変換係数 ---
MM_TO_M   = 1e-3
MM2_TO_M2 = 1e-6
MM3_TO_M3 = 1e-9


class Material:
    def __init__(self, name, k, rho, cp, mode="Isotropic", kx=None, ky=None, kz=None):
        self.name = name
        self.mode = mode
        self.k   = float(k)
        self.kx  = float(kx) if kx is not None else float(k)
        self.ky  = float(ky) if ky is not None else float(k)
        self.kz  = float(kz) if kz is not None else float(k)
        self.rho = float(rho)
        self.cp  = float(cp)

    def get_k(self, axis="Default"):
        if self.mode == "Isotropic" or axis == "Default": return self.k
        if axis == "X": return self.kx
        if axis == "Y": return self.ky
        if axis == "Z": return self.kz
        return self.k


def calc_resistance_parts(area_mm2, l1_mm, l2_mm, mat1, mat2, axis="Default", contact_resistance=0.0):
    """熱抵抗の内訳 (材料1, 接触, 材料2) を [K/W] で返す。contact_resistance は [m²K/W]。"""
    if area_mm2 <= 0:
        raise ValueError("面積は正の値を入力してください")
    if l1_mm < 0 or l2_mm < 0 or contact_resistance < 0:
        raise ValueError("長さと接触熱抵抗は0以上の値を入力してください")
    for mat in (mat1, mat2):
        if mat.get_k(axis) <= 0:
            raise ValueError(f"材料 '{mat.name}' の熱伝導率 (軸: {axis}) が正の値ではありません。"
                             "異方性材料では使用する軸 X/Y/Z を選択してください")
    a = area_mm2 * MM2_TO_M2
    return (l1_mm * MM_TO_M / (mat1.get_k(axis) * a),
            contact_resistance / a,
            l2_mm * MM_TO_M / (mat2.get_k(axis) * a))


def calc_resistance_mm(*args, **kwargs):
    """合計熱抵抗 [K/W]。引数は calc_resistance_parts と同じ。"""
    return sum(calc_resistance_parts(*args, **kwargs))


def step_count(total_time, dt):
    """解析時間に最も近いステップ数 (0.3/0.1 が 2 に切り捨てられるのを防ぐ)。"""
    if not (np.isfinite(total_time) and np.isfinite(dt)) or total_time <= 0 or dt <= 0:
        raise ValueError("解析時間とdtは正の値を入力してください")
    steps = int(round(total_time / dt))
    if steps < 1:
        raise ValueError("dtは解析時間以下にしてください")
    return steps


def conductance_matrix(n, links):
    """熱コンダクタンス行列 [W/K]。links は (ノード番号a, ノード番号b, 熱抵抗 [K/W]) のリスト。"""
    G = np.zeros((n, n))
    for a, b, resistance in links:
        if not resistance > 0:
            raise ValueError("熱抵抗は正の値を入力してください")
        g = 1.0 / resistance
        G[a, a] += g; G[b, b] += g
        G[a, b] -= g; G[b, a] -= g
    return G


def floating_nodes(fixed, links):
    """固定温度ノードにつながっていない (定常温度が定まらない) ノード番号のリスト。"""
    neighbors = [[] for _ in fixed]
    for a, b, _ in links:
        neighbors[a].append(b); neighbors[b].append(a)
    reached = {i for i, t in enumerate(fixed) if t is not None}
    stack = list(reached)
    while stack:
        for j in neighbors[stack.pop()]:
            if j not in reached:
                reached.add(j); stack.append(j)
    return [i for i in range(len(fixed)) if i not in reached]


def solve_steady(power, fixed, links):
    """定常解析。引数は solve_transient と同じ。戻り値は各ノードの温度の配列。"""
    n = len(fixed)
    if floating_nodes(fixed, links):
        raise ValueError("固定温度ノードにつながっていないノードがあるため、定常温度が定まりません")
    free = [i for i in range(n) if fixed[i] is None]
    held = [i for i in range(n) if fixed[i] is not None]
    G = conductance_matrix(n, links)
    T = np.array([0.0 if t is None else t for t in fixed], dtype=float)
    if free:
        source = np.asarray(power, dtype=float)[free] - G[np.ix_(free, held)] @ T[held]
        T[free] = np.linalg.solve(G[np.ix_(free, free)], source)
    return T


def solve_transient(capacity, initial, power, fixed, links, dt, steps):
    """後退オイラー法 (陰解法) による非定常解析。

    capacity: 熱容量 [J/K], initial: 初期温度, power: 発熱 [W]
    fixed:    固定温度 (固定しないノードは None)
    links:    (ノード番号a, ノード番号b, 熱抵抗 [K/W]) のリスト
    戻り値:   温度の配列。形は (steps+1, ノード数)
    """
    n = len(capacity)
    free = [i for i in range(n) if fixed[i] is None]
    held = [i for i in range(n) if fixed[i] is not None]

    G = conductance_matrix(n, links)
    history = np.empty((steps + 1, n))
    history[0] = [initial[i] if fixed[i] is None else fixed[i] for i in range(n)]
    history[:, held] = history[0, held]
    if not free:
        return history

    cap_dt = np.asarray(capacity, dtype=float)[free] / dt
    if not np.all(cap_dt > 0):
        raise ValueError("体積・密度・比熱は正の値を入力してください")
    A = np.diag(cap_dt) + G[np.ix_(free, free)]
    source = np.asarray(power, dtype=float)[free] - G[np.ix_(free, held)] @ history[0, held]

    # 係数は時間変化しないので、T_next = M @ T + c の形にして一度だけ解く
    M = np.linalg.solve(A, np.diag(cap_dt))
    c = np.linalg.solve(A, source)
    T = history[0, free]
    for step in range(1, steps + 1):
        T = M @ T + c
        history[step, free] = T
    return history
