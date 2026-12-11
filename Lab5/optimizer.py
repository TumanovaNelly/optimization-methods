"""
Гибридный метод оптимизации: ABC + NM, вариант №11.
Автор: Туманова Нелли Алексеевна, группа K3341.

Обязательный интерфейс (не менять):
    optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params) -> dict

Возвращаемый словарь:
    x         — np.ndarray shape (2,) — найденная точка (обязательно)
    f         — float — значение f(x) (обязательно)
    nfe       — int — число вычислений f (обязательно)
    history   — list[float] — лучшее значение после каждого вычисления f (для графика сходимости)
    switches  — list[(int, str)] — моменты переключения методов: (nfe, "название этапа")
    snapshots — list[(int, str, np.ndarray)] — положения популяции/роя: (nfe, подпись, точки (n, 2))

Правила:
  * все компоненты гибрида — собственная реализация; scipy.optimize и другие готовые оптимизаторы запрещены;
  * не импортируйте functions.py и не используйте известный минимум: метод знает только f и bounds;
  * никакой печати и рисования внутри optimize (это искажает время);
  * все случайные числа — только из rng = np.random.default_rng(seed);
  * не превышать max_nfe: на битве лишнее вычисление прерывает запуск (запуск — неуспешный);
  * параметры метода задаются значениями по умолчанию ниже и на защите не меняются.
"""
from __future__ import annotations

import numpy as np
from narwhals.exceptions import InvalidOperationError
from numpy.ma.core import cumsum

# ------------------------------------------------------------- параметры метода
DEFAULTS = dict(
    pop_size=25,
    local_share=0.25,  # доля бюджета на локальное уточнение
)


class Budget:
    """Учёт вычислений, лучшей точки и истории. Используйте self.eval вместо f."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []
        self.top_points = None

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        """Значение со штрафом за нарушение ограничений; inf, если бюджет исчерпан."""
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


# ------------------------------------------------------------- компоненты гибрида
def global_stage(B: Budget, rng, budget, pop_size, **_):
    """Глобальный метод (ABC: алгоритм искусственной пчелиной колонии)"""

    def reflect(point):
        span = B.hi - B.lo
        ref_x = (point - B.lo) % (2.0 * span)
        ref_x = np.where(ref_x > span, 2.0 * span - ref_x, ref_x)
        return B.lo + ref_x

    def process_candidate(points, quality, failures, idx):
        other_idx = rng.integers(0, len(points) - 1)
        if other_idx >= idx: other_idx += 1
        coordinate_idx = rng.integers(0, 2)
        dist_factor = rng.uniform(-1.0, 1.0)
        candidate = points[idx].copy()
        candidate[coordinate_idx] = points[idx, coordinate_idx] + dist_factor * (
                points[idx, coordinate_idx] - points[other_idx, coordinate_idx])
        candidate = reflect(candidate)
        cand_quality = B.eval(candidate)
        if cand_quality < quality[idx]:
            points[idx] = candidate
            quality[idx] = cand_quality
            failures[idx] = 0
        else:
            failures[idx] += 1

    B.stage("глобальный поиск")
    stop = B.nfe + budget
    points = rng.uniform(B.lo, B.hi, size=(pop_size, 2))
    B.snap("старт", points)
    quality = np.array([B.eval(x) for x in points])
    failures = np.zeros(len(points), dtype=int)
    failures_limit = len(points) * 2
    rank_sum = (1 + len(points)) * len(points) // 2
    while B.nfe < stop:
        for idx in range(len(points)):
            if B.nfe >= stop: break
            process_candidate(points, quality, failures, idx)

        order = np.argsort(quality)
        rank = np.empty(len(points))
        rank[order] = np.arange(len(points), 0, -1)
        probs = rank / rank_sum
        cdf = np.cumsum(probs)
        cdf[-1] = 1.0
        for _ in range(len(points)):
            if B.nfe >= stop: break
            idx = int(np.searchsorted(cdf, rng.random()))
            process_candidate(points, quality, failures, idx)

        for idx in range(len(points)):
            if B.nfe >= stop: break
            if failures[idx] > failures_limit:
                points[idx] = rng.uniform(B.lo, B.hi)
                quality[idx] = B.eval(points[idx])
                failures[idx] = 0

    order = np.argsort(quality)
    B.top_points = [(points[order[i]].copy(), float(quality[order[i]])) for i in range(min(3, len(points)))]
    B.snap("конец глобального этапа", points)


def local_stage(B: Budget, rng, budget, **_):
    """Метод уточнения (NM: Нелдер–Мид)"""
    B.stage("локальное уточнение")
    stop = B.nfe + budget
    points = B.top_points
    if points is None: raise InvalidOperationError("Глобальная стадия не пройдена.")
    alpha, gamma, beta, sigma = 1.0, 2.0, 0.5, 0.5
    step_frac = 0.1
    tol = 1e-10
    for num, (point, point_quality) in enumerate(points):
        point_stop = B.nfe + (stop - B.nfe) // (len(points) - num)
        if B.nfe + 2 > point_stop: break
        step = step_frac * (B.hi - B.lo)
        simplex = np.stack([
            point,
            B.clip(point + np.array([step[0], 0.0])),
            B.clip(point + np.array([0.0, step[1]]))
        ])
        quality = np.array([
            point_quality,
            B.eval(simplex[1]),
            B.eval(simplex[2]),
        ])

        while B.nfe < point_stop:
            order = np.argsort(quality)
            simplex = simplex[order]
            quality = quality[order]
            if quality[2] - quality[0] < tol: break

            point_center = (simplex[0] + simplex[1]) / 2.0
            point_reflection = B.clip(point_center + alpha * (point_center - simplex[2]))
            quality_reflection = B.eval(point_reflection)

            if quality_reflection < quality[0]:
                if B.nfe >= point_stop: break
                point_expansion = B.clip(point_center + gamma * (point_reflection - point_center))
                quality_expansion = B.eval(point_expansion)
                if quality_expansion < quality_reflection:
                    simplex[2] = point_expansion
                    quality[2] = quality_expansion
                else:
                    simplex[2] = point_reflection
                    quality[2] = quality_reflection
            elif quality_reflection < quality[1]:
                simplex[2] = point_reflection
                quality[2] = quality_reflection
            elif quality_reflection < quality[2]:
                if B.nfe >= point_stop: break
                point_compression = B.clip(point_center + beta * (point_reflection - point_center))
                quality_compression = B.eval(point_compression)
                if quality_compression <= quality_reflection:
                    simplex[2] = point_compression
                    quality[2] = quality_compression
                else:
                    for i in (1, 2):
                        if B.nfe >= point_stop: break
                        simplex[i] = B.clip(simplex[0] + sigma * (simplex[i] - simplex[0]))
                        quality[i] = B.eval(simplex[i])
            else:
                if B.nfe >= point_stop: break
                point_compression = B.clip(point_center + beta * (simplex[2] - point_center))
                quality_compression = B.eval(point_compression)
                if quality_compression < quality[2]:
                    simplex[2] = point_compression
                    quality[2] = quality_compression
                else:
                    for i in (1, 2):
                        if B.nfe >= point_stop: break
                        simplex[i] = B.clip(simplex[0] + sigma * (simplex[i] - simplex[0]))
                        quality[i] = B.eval(simplex[i])


# ------------------------------------------------------------- точка входа
def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    n_local = int(max_nfe * p["local_share"])
    global_stage(B, rng, max_nfe - n_local, **p)
    local_stage(B, rng, B.left, **p)
    return B.result()
