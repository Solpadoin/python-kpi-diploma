"""
fuzzy_controller.py — Нечіткий контролер Мамдані для системи SmartEnergy
Автор: Батьківна Анастасія Іванівна

Реалізація системи нечіткого виводу Мамдані з використанням лише numpy.
"""

import numpy as np
import os
from typing import Dict, List, Tuple


# ─────────────────────────────────────────────
#  Функції належності
# ─────────────────────────────────────────────

def triangular(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    Трикутна функція належності.
    a — ліва основа, b — вершина, c — права основа.
    """
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)
    if b == a:
        left = np.zeros_like(x)
    else:
        left = (x - a) / (b - a)
    if c == b:
        right = np.zeros_like(x)
    else:
        right = (c - x) / (c - b)
    result = np.maximum(0.0, np.minimum(left, right))
    return result


def trapezoidal(x: np.ndarray, a: float, b: float,
                c: float, d: float) -> np.ndarray:
    """
    Трапецієподібна функція належності.
    a — початок лівого схилу, b — кінець лівого схилу,
    c — початок правого схилу, d — кінець правого схилу.
    """
    x = np.asarray(x, dtype=float)
    left  = (x - a) / (b - a) if b != a else np.ones_like(x) * (x >= a)
    right = (d - x) / (d - c) if d != c else np.ones_like(x) * (x <= d)
    return np.maximum(0.0, np.minimum(np.minimum(left, 1.0), right))


def gaussian(x: np.ndarray, mean: float, sigma: float) -> np.ndarray:
    """Гаусівська функція належності."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mean) / sigma) ** 2)


# ─────────────────────────────────────────────
#  Нечіткий контролер
# ─────────────────────────────────────────────

class FuzzyController:
    """
    Нечіткий контролер Мамдані для оцінки стійкості системи SmartEnergy.

    Вхідні змінні:
        voltage_deviation  — відхилення напруги  (0–20 %)
        frequency_deviation— відхилення частоти  (0–5  %)
        solar_variability  — варіабельність СЕС  (0–100)
        load_level         — рівень навантаження (0–100 %)

    Вихідні змінні:
        stability_index    — індекс стійкості    (0–100)
        control_intensity  — інтенсивність керування (0–100)
    """

    def __init__(self):
        # Рівномірні розрахункові вісі для дефазифікації
        self._stab_axis  = np.linspace(0, 100, 500)
        self._ctrl_axis  = np.linspace(0, 100, 500)
        self._rules      = self._build_rules()

    # ── Функції належності для входів ──────────────────────────────────────

    def _mf_voltage(self, x: float) -> Dict[str, float]:
        """Лінгвістичні терми: low / medium / high (відхилення %)."""
        arr = np.array([x])
        return {
            "low":    float(trapezoidal(arr, 0, 0, 3, 6)[0]),
            "medium": float(triangular (arr, 3, 6, 12)[0]),
            "high":   float(trapezoidal(arr, 8, 13, 20, 20)[0]),
        }

    def _mf_frequency(self, x: float) -> Dict[str, float]:
        """Лінгвістичні терми: low / medium / high (відхилення %)."""
        arr = np.array([x])
        return {
            "low":    float(trapezoidal(arr, 0, 0, 0.5, 1.2)[0]),
            "medium": float(triangular (arr, 0.5, 1.5, 3.0)[0]),
            "high":   float(trapezoidal(arr, 2.0, 3.5, 5, 5)[0]),
        }

    def _mf_solar(self, x: float) -> Dict[str, float]:
        """Лінгвістичні терми: stable / variable / unstable."""
        arr = np.array([x])
        return {
            "stable":   float(trapezoidal(arr, 0, 0, 20, 35)[0]),
            "variable": float(triangular (arr, 20, 45, 70)[0]),
            "unstable": float(trapezoidal(arr, 60, 75, 100, 100)[0]),
        }

    def _mf_load(self, x: float) -> Dict[str, float]:
        """Лінгвістичні терми: low / medium / high."""
        arr = np.array([x])
        return {
            "low":    float(trapezoidal(arr, 0, 0, 25, 42)[0]),
            "medium": float(triangular (arr, 30, 50, 72)[0]),
            "high":   float(trapezoidal(arr, 60, 78, 100, 100)[0]),
        }

    # ── Функції належності для виходів ─────────────────────────────────────

    def _mf_stability_output(self, term: str) -> np.ndarray:
        """Повертає масив значень МФН для терму вихідного індексу стійкості."""
        x = self._stab_axis
        terms = {
            "critical":   trapezoidal(x,  0,  0, 15, 30),
            "low":        triangular (x, 20, 35, 52),
            "medium":     triangular (x, 40, 55, 72),
            "high":       triangular (x, 60, 72, 88),
            "excellent":  trapezoidal(x, 80, 90, 100, 100),
        }
        return terms[term]

    def _mf_control_output(self, term: str) -> np.ndarray:
        """Повертає масив значень МФН для терму вихідної інтенсивності керування."""
        x = self._ctrl_axis
        terms = {
            "none":    trapezoidal(x,  0,  0, 10, 20),
            "light":   triangular (x, 15, 28, 42),
            "moderate":triangular (x, 35, 50, 65),
            "strong":  triangular (x, 58, 72, 85),
            "maximum": trapezoidal(x, 78, 90, 100, 100),
        }
        return terms[term]

    # ── База правил ────────────────────────────────────────────────────────

    def _build_rules(self) -> List[dict]:
        """
        22 нечіткі правила (IF-THEN) у форматі:
        {'voltage': str, 'frequency': str, 'solar': str, 'load': str,
         'stability': str, 'control': str}

        Антецедент може мати значення None — тоді умова ігнорується.
        """
        rules = [
            # Ідеальні умови
            {"voltage": "low",  "frequency": "low",  "solar": "stable",   "load": "low",
             "stability": "excellent", "control": "none"},
            {"voltage": "low",  "frequency": "low",  "solar": "stable",   "load": "medium",
             "stability": "high",      "control": "light"},
            {"voltage": "low",  "frequency": "low",  "solar": "stable",   "load": "high",
             "stability": "medium",    "control": "moderate"},

            # Середнє навантаження
            {"voltage": "medium","frequency": "low",  "solar": "stable",   "load": "medium",
             "stability": "high",      "control": "light"},
            {"voltage": "medium","frequency": "medium","solar": "stable",   "load": "medium",
             "stability": "medium",    "control": "moderate"},
            {"voltage": "medium","frequency": "medium","solar": "variable", "load": "medium",
             "stability": "medium",    "control": "moderate"},

            # Висока варіабельність СЕС
            {"voltage": "low",  "frequency": "low",  "solar": "variable", "load": "low",
             "stability": "high",      "control": "light"},
            {"voltage": "low",  "frequency": "low",  "solar": "variable", "load": "medium",
             "stability": "medium",    "control": "moderate"},
            {"voltage": "low",  "frequency": "low",  "solar": "unstable", "load": "low",
             "stability": "medium",    "control": "moderate"},
            {"voltage": "low",  "frequency": "low",  "solar": "unstable", "load": "medium",
             "stability": "low",       "control": "strong"},
            {"voltage": "low",  "frequency": "low",  "solar": "unstable", "load": "high",
             "stability": "low",       "control": "strong"},

            # Відхилення напруги
            {"voltage": "high", "frequency": "low",  "solar": "stable",   "load": "low",
             "stability": "low",       "control": "strong"},
            {"voltage": "high", "frequency": "low",  "solar": "stable",   "load": "medium",
             "stability": "low",       "control": "strong"},
            {"voltage": "high", "frequency": "medium","solar": "variable", "load": "medium",
             "stability": "critical",  "control": "maximum"},
            {"voltage": "high", "frequency": "high", "solar": "unstable", "load": "high",
             "stability": "critical",  "control": "maximum"},

            # Відхилення частоти
            {"voltage": "low",  "frequency": "high", "solar": "stable",   "load": "medium",
             "stability": "low",       "control": "strong"},
            {"voltage": "medium","frequency": "high", "solar": "variable", "load": "medium",
             "stability": "critical",  "control": "maximum"},
            {"voltage": "medium","frequency": "high", "solar": "unstable", "load": "high",
             "stability": "critical",  "control": "maximum"},

            # Комбінації підвищеного ризику
            {"voltage": "high", "frequency": "medium","solar": "unstable", "load": "high",
             "stability": "critical",  "control": "maximum"},
            {"voltage": "medium","frequency": "medium","solar": "unstable", "load": "high",
             "stability": "low",       "control": "strong"},
            {"voltage": "medium","frequency": "low",  "solar": "variable", "load": "high",
             "stability": "medium",    "control": "moderate"},

            # Граничний випадок — висока варіабельність при нормальних інших
            {"voltage": "low",  "frequency": "medium","solar": "unstable", "load": "low",
             "stability": "medium",    "control": "moderate"},
        ]
        return rules

    # ── Нечіткий вивід (Мамдані) ───────────────────────────────────────────

    def compute(self,
                voltage_dev: float,
                freq_dev: float,
                solar_var: float,
                load_level: float) -> Dict[str, float]:
        """
        Виконати нечіткий вивід Мамдані.

        Параметри:
            voltage_dev  — відхилення напруги (0–20 %)
            freq_dev     — відхилення частоти (0–5 %)
            solar_var    — варіабельність сонячної генерації (0–100)
            load_level   — рівень навантаження (0–100 %)

        Повертає:
            dict з ключами 'stability_index', 'control_intensity',
            'linguistic_stability'
        """
        # 1. Фазифікація
        mu_v = self._mf_voltage  (np.clip(voltage_dev, 0, 20))
        mu_f = self._mf_frequency(np.clip(freq_dev,    0,  5))
        mu_s = self._mf_solar    (np.clip(solar_var,   0, 100))
        mu_l = self._mf_load     (np.clip(load_level,  0, 100))

        # 2. Агрегування (мінімум для І-з'єднання антецедентів)
        stab_agg  = np.zeros(len(self._stab_axis))
        ctrl_agg  = np.zeros(len(self._ctrl_axis))

        for rule in self._rules:
            # Обчислення ступеня спрацювання правила (AND = min)
            firing = 1.0
            firing = min(firing, mu_v[rule["voltage"]])
            firing = min(firing, mu_f[rule["frequency"]])
            firing = min(firing, mu_s[rule["solar"]])
            firing = min(firing, mu_l[rule["load"]])

            if firing < 1e-9:
                continue

            # Імплікація Мамдані: зрізання МФН виходу
            stab_agg = np.maximum(
                stab_agg,
                np.minimum(firing, self._mf_stability_output(rule["stability"]))
            )
            ctrl_agg = np.maximum(
                ctrl_agg,
                np.minimum(firing, self._mf_control_output(rule["control"]))
            )

        # 3. Дефазифікація (центроїд)
        denom_s = np.sum(stab_agg)
        denom_c = np.sum(ctrl_agg)

        stability_index   = (float(np.sum(self._stab_axis * stab_agg) / denom_s)
                             if denom_s > 1e-9 else 50.0)
        control_intensity = (float(np.sum(self._ctrl_axis * ctrl_agg) / denom_c)
                             if denom_c > 1e-9 else 50.0)

        return {
            "stability_index":    round(stability_index,   2),
            "control_intensity":  round(control_intensity, 2),
            "linguistic_stability": self.get_linguistic_output(stability_index),
        }

    def get_linguistic_output(self, stability_index: float) -> str:
        """Перетворення числового індексу стійкості на лінгвістичну оцінку."""
        if stability_index < 25:
            return "КРИТИЧНИЙ"
        elif stability_index < 45:
            return "НИЗЬКИЙ"
        elif stability_index < 65:
            return "СЕРЕДНІЙ"
        elif stability_index < 82:
            return "ВИСОКИЙ"
        else:
            return "ВІДМІННИЙ"

    # ── Візуалізація ───────────────────────────────────────────────────────

    def visualize_membership_functions(self,
                                       save_dir: str = ".",
                                       show: bool = False) -> str:
        """
        Будує та зберігає графіки всіх функцій належності (PNG).

        Повертає шлях до збереженого файлу.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 2, figsize=(14, 14))
        fig.suptitle("Функції належності нечіткого контролера SmartEnergy",
                     fontsize=14, fontweight="bold")

        # ── Вхід 1: voltage_deviation ──────────────────────────────────────
        ax = axes[0, 0]
        xv = np.linspace(0, 20, 400)
        ax.plot(xv, trapezoidal(xv, 0, 0, 3, 6),   "b-",  label="Низьке")
        ax.plot(xv, triangular (xv, 3, 6, 12),      "g-",  label="Середнє")
        ax.plot(xv, trapezoidal(xv, 8, 13, 20, 20), "r-",  label="Високе")
        ax.set_title("Відхилення напруги (%)");  ax.set_xlabel("%")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        # ── Вхід 2: frequency_deviation ────────────────────────────────────
        ax = axes[0, 1]
        xf = np.linspace(0, 5, 400)
        ax.plot(xf, trapezoidal(xf, 0, 0, 0.5, 1.2),  "b-", label="Низьке")
        ax.plot(xf, triangular (xf, 0.5, 1.5, 3.0),   "g-", label="Середнє")
        ax.plot(xf, trapezoidal(xf, 2.0, 3.5, 5, 5),  "r-", label="Високе")
        ax.set_title("Відхилення частоти (%)"); ax.set_xlabel("%")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        # ── Вхід 3: solar_variability ──────────────────────────────────────
        ax = axes[1, 0]
        xs = np.linspace(0, 100, 400)
        ax.plot(xs, trapezoidal(xs, 0, 0, 20, 35),     "b-", label="Стабільне")
        ax.plot(xs, triangular (xs, 20, 45, 70),        "g-", label="Змінне")
        ax.plot(xs, trapezoidal(xs, 60, 75, 100, 100),  "r-", label="Нестабільне")
        ax.set_title("Варіабельність СЕС"); ax.set_xlabel("Індекс")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        # ── Вхід 4: load_level ──────────────────────────────────────────────
        ax = axes[1, 1]
        xl = np.linspace(0, 100, 400)
        ax.plot(xl, trapezoidal(xl, 0, 0, 25, 42),     "b-", label="Низьке")
        ax.plot(xl, triangular (xl, 30, 50, 72),        "g-", label="Середнє")
        ax.plot(xl, trapezoidal(xl, 60, 78, 100, 100),  "r-", label="Високе")
        ax.set_title("Рівень навантаження (%)"); ax.set_xlabel("%")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        # ── Вихід 1: stability_index ────────────────────────────────────────
        ax = axes[2, 0]
        xo = self._stab_axis
        ax.plot(xo, self._mf_stability_output("critical"),  "r--", label="Критичний")
        ax.plot(xo, self._mf_stability_output("low"),        "orange", label="Низький")
        ax.plot(xo, self._mf_stability_output("medium"),     "y-",  label="Середній")
        ax.plot(xo, self._mf_stability_output("high"),       "g-",  label="Високий")
        ax.plot(xo, self._mf_stability_output("excellent"),  "b-",  label="Відмінний")
        ax.set_title("Індекс стійкості (вихід)"); ax.set_xlabel("Значення")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        # ── Вихід 2: control_intensity ──────────────────────────────────────
        ax = axes[2, 1]
        xc = self._ctrl_axis
        ax.plot(xc, self._mf_control_output("none"),     "b-",    label="Немає")
        ax.plot(xc, self._mf_control_output("light"),    "g-",    label="Легке")
        ax.plot(xc, self._mf_control_output("moderate"), "y-",    label="Помірне")
        ax.plot(xc, self._mf_control_output("strong"),   "orange",label="Сильне")
        ax.plot(xc, self._mf_control_output("maximum"),  "r-",    label="Максимальне")
        ax.set_title("Інтенсивність керування (вихід)"); ax.set_xlabel("Значення")
        ax.set_ylabel("µ"); ax.legend(); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(save_dir, "membership_functions.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close(fig)
        return out_path
