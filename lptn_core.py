"""熱回路網 (LPTN) の計算コア。GUI に依存しないため、単体でテスト・再利用できる。"""
import csv
import io

import numpy as np

# --- 単位変換係数 ---
MM_TO_M   = 1e-3
MM2_TO_M2 = 1e-6
MM3_TO_M3 = 1e-9

STEFAN_BOLTZMANN = 5.670374419e-8   # [W/m²K⁴]
KELVIN_OFFSET    = 273.15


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


def convection_resistance(area_mm2, h):
    """対流の熱抵抗 [K/W]。h は熱伝達率 [W/m²K]。"""
    if area_mm2 <= 0 or h <= 0:
        raise ValueError("面積と熱伝達率は正の値を入力してください")
    return 1.0 / (h * area_mm2 * MM2_TO_M2)


def radiation_coefficient(area_mm2, emissivity):
    """放射の係数 εσA [W/K⁴]。熱流量は εσA(Ta⁴ - Tb⁴) (温度は絶対温度)。"""
    if area_mm2 <= 0:
        raise ValueError("面積は正の値を入力してください")
    if not 0 < emissivity <= 1:
        raise ValueError("放射率は0より大きく1以下の値を入力してください")
    return emissivity * STEFAN_BOLTZMANN * area_mm2 * MM2_TO_M2


def radiation_heat_flow(coefficient, temp_a, temp_b):
    """ノードaからbへ放射で流れる熱流量 [W]。温度は [°C]。"""
    return coefficient * ((temp_a + KELVIN_OFFSET)**4 - (temp_b + KELVIN_OFFSET)**4)


class PowerProfile:
    """発熱量の時間変化。

    mode="Constant": 常に power [W]
    mode="OnOff":    t=0 から on_time 秒間 power [W]、残りは 0 W を period 秒ごとに繰り返す
    mode="Table":    table の (時刻 [s], 発熱 [W]) を直線補間。範囲外は端の値を保つ
    """
    def __init__(self, mode="Constant", power=0.0, period=0.0, on_time=0.0, table=()):
        if mode == "OnOff":
            if not (period > 0 and 0 <= on_time <= period):
                raise ValueError("周期は正の値、ON時間は0以上かつ周期以下の値を入力してください")
        elif mode == "Table":
            if not len(table):
                raise ValueError("発熱パターンのCSVが読み込まれていません")
            self.times, self.powers = np.array(table, dtype=float).T
            if not np.isfinite([self.times, self.powers]).all() or (np.diff(self.times) < 0).any():
                raise ValueError("発熱パターンの時刻は小さい順に並べてください")
        elif mode != "Constant":
            raise ValueError(f"不明な発熱パターンです: {mode}")
        self.mode, self.power, self.period, self.on_time = mode, power, period, on_time

    def _energy(self, t):
        """基準時刻から t までの発熱量の積算 [J]"""
        if self.mode == "OnOff":
            cycles, rest = np.divmod(t, self.period)
            return self.power * (cycles * self.on_time + np.minimum(rest, self.on_time))
        x, p = self.times, self.powers
        total = np.concatenate([[0.0], np.cumsum(np.diff(x) * (p[1:] + p[:-1]) / 2)])
        # 同じ時刻が2行ある (階段状に変わる) ときは、後の行がその時刻以降の値になる
        i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x) - 1)
        elapsed = t - x[i]
        return total[i] + elapsed * (p[i] + np.interp(t, x, p)) / 2

    def averages(self, edges):
        """edges で区切った各区間の平均発熱量 [W]。平均を使うので、dt が粗くても総発熱量は保たれる。"""
        edges = np.asarray(edges, dtype=float)
        if self.mode == "Constant":
            return np.full(len(edges) - 1, float(self.power))
        return np.diff(self._energy(edges)) / np.diff(edges)

    def mean(self):
        """定常解析に使う平均発熱量 [W] (OnOff は1周期、Table は表の時間範囲の平均)"""
        if self.mode == "OnOff":
            return self.power * self.on_time / self.period
        if self.mode == "Table":
            if self.times[-1] == self.times[0]:
                return float(self.powers[-1])
            return float(self.averages([self.times[0], self.times[-1]])[0])
        return float(self.power)


def parse_power_csv(text):
    """「時刻 [s], 発熱 [W]」の CSV を [[t, P], ...] に変換する。1行目は見出しでもよい。"""
    table = []
    for number, row in enumerate(csv.reader(io.StringIO(text)), start=1):
        if not any(cell.strip() for cell in row):
            continue
        try:
            table.append([float(row[0]), float(row[1])])
        except (ValueError, IndexError):
            if number > 1:
                raise ValueError(f"{number}行目を読み取れません。「時刻, 発熱」の2列の数値にしてください") from None
    PowerProfile("Table", table=table)   # 内容の検証
    return table


def step_count(total_time, dt):
    """解析時間に最も近いステップ数 (0.3/0.1 が 2 に切り捨てられるのを防ぐ)。"""
    if not (np.isfinite(total_time) and np.isfinite(dt)) or total_time <= 0 or dt <= 0:
        raise ValueError("解析時間とdtは正の値を入力してください")
    steps = int(round(total_time / dt))
    if steps < 1:
        raise ValueError("dtは解析時間以下にしてください")
    return steps


def _network_matrix(n, weighted_links):
    """(ノード番号a, ノード番号b, 係数) から、各ノードの流出量を与える行列を作る。"""
    matrix = np.zeros((n, n))
    for a, b, weight in weighted_links:
        matrix[a, a] += weight; matrix[b, b] += weight
        matrix[a, b] -= weight; matrix[b, a] -= weight
    return matrix


def conductance_matrix(n, links):
    """熱コンダクタンス行列 [W/K]。links は (ノード番号a, ノード番号b, 熱抵抗 [K/W]) のリスト。"""
    if any(not resistance > 0 for _, _, resistance in links):
        raise ValueError("熱抵抗は正の値を入力してください")
    return _network_matrix(n, [(a, b, 1.0 / resistance) for a, b, resistance in links])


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


def _solve_radiative(A, R, rhs, T):
    """A @ T + R @ (T + 273.15)^4 = rhs を、T を初期値とするニュートン法で解く。"""
    def residual(T):
        return A @ T + R @ (T + KELVIN_OFFSET)**4 - rhs

    F = residual(T)
    for _ in range(200):
        delta = np.linalg.solve(A + R * (4 * (T + KELVIN_OFFSET)**3), -F)
        change = np.abs(delta).max() / (T + KELVIN_OFFSET).max()   # 絶対温度に対する相対変化
        if change < 1e-9:
            return T + delta
        # 絶対零度を下回らず、残差が必ず減るように歩幅を縮める
        scale, size = 1.0, np.linalg.norm(F)
        while True:
            T_new = T + scale * delta
            if (T_new > -KELVIN_OFFSET).all():
                F_new = residual(T_new)
                if np.linalg.norm(F_new) < size * (1 - 1e-4 * scale):
                    break
            scale /= 2
            if scale < 1e-12:
                if change < 1e-6:   # 丸め誤差の限界まで収束している
                    return T
                raise ValueError("放射を含む計算が収束しませんでした。発熱量や熱抵抗の値を確認してください")
        T, F = T_new, F_new
    raise ValueError("放射を含む計算が収束しませんでした。発熱量や熱抵抗の値を確認してください")


def _check_absolute_zero(temps):
    if np.min(temps) < -KELVIN_OFFSET:
        raise ValueError("温度は絶対零度 (-273.15°C) 以上の値を入力してください")


def solve_steady(power, fixed, links, radiation=()):
    """定常解析。引数は solve_transient と同じ (power は一定値のみ)。戻り値は各ノードの温度の配列。"""
    n = len(fixed)
    if floating_nodes(fixed, [*links, *radiation]):
        raise ValueError("固定温度ノードにつながっていないノードがあるため、定常温度が定まりません")
    free = [i for i in range(n) if fixed[i] is None]
    held = [i for i in range(n) if fixed[i] is not None]
    G = conductance_matrix(n, links)
    T = np.array([0.0 if t is None else t for t in fixed], dtype=float)
    if not free:
        return T
    A   = G[np.ix_(free, free)]
    rhs = np.asarray(power, dtype=float)[free] - G[np.ix_(free, held)] @ T[held]
    if radiation:
        _check_absolute_zero(T[held])
        R = _network_matrix(n, radiation)
        rhs = rhs - R[np.ix_(free, held)] @ (T[held] + KELVIN_OFFSET)**4
        start = np.full(len(free), max(T[held].mean(), 0.0))
        T[free] = _solve_radiative(A, R[np.ix_(free, free)], rhs, start)
    else:
        T[free] = np.linalg.solve(A, rhs)
    return T


def solve_transient(capacity, initial, power, fixed, links, dt, steps, radiation=()):
    """後退オイラー法 (陰解法) による非定常解析。

    capacity:  熱容量 [J/K], initial: 初期温度 [°C]
    power:     発熱 [W]。ノードごとの一定値、または形が (steps, ノード数) の各ステップの値
    fixed:     固定温度 (固定しないノードは None)
    links:     (ノード番号a, ノード番号b, 熱抵抗 [K/W]) のリスト
    radiation: (ノード番号a, ノード番号b, 放射の係数 εσA [W/K⁴]) のリスト
    戻り値:    温度の配列。形は (steps+1, ノード数)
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
    T_held = history[0, held]
    # 各ステップの、発熱と固定温度ノードからの寄与 (形は (steps, 未知ノード数))
    source = (np.broadcast_to(np.asarray(power, dtype=float), (steps, n))[:, free]
              - G[np.ix_(free, held)] @ T_held)
    T = history[0, free]

    if radiation:
        _check_absolute_zero(history[0])
        R = _network_matrix(n, radiation)
        source = source - R[np.ix_(free, held)] @ (T_held + KELVIN_OFFSET)**4
        R = R[np.ix_(free, free)]
        for step in range(steps):
            T = _solve_radiative(A, R, source[step] + cap_dt * T, T)
            history[step + 1, free] = T
        return history

    # 放射がなければ係数は時間変化しないので、T_next = M @ T + c の形にして一度だけ解く
    M = np.linalg.solve(A, np.diag(cap_dt))
    c = np.linalg.solve(A, source.T).T
    for step in range(steps):
        T = M @ T + c[step]
        history[step + 1, free] = T
    return history
