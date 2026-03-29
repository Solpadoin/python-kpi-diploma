"""
stability_analyzer.py — Аналізатор стійкості системи SmartEnergy
Автор: Батьківна Анастасія Іванівна
"""

import numpy as np
from datetime import datetime
from typing import List, Dict

from data_models import EnergyParameters, StabilityReport
from fuzzy_controller import FuzzyController


class StabilityAnalyzer:
    """
    Клас для оцінки та аналізу функціональної стійкості системи SmartEnergy.

    Використовує нечіткий контролер для обчислення індексу стійкості
    та генерує рекомендації щодо підвищення стабільності роботи системи.
    """

    STATUS_THRESHOLDS = {
        "CRITICAL": 35.0,
        "WARNING":  60.0,
        # > 60 → STABLE
    }

    def __init__(self, fuzzy_controller: FuzzyController):
        self._fc = fuzzy_controller

    # ── Оцінка стійкості ──────────────────────────────────────────────────

    def assess_stability(self, params: EnergyParameters) -> StabilityReport:
        """
        Оцінити стійкість системи на основі поточних параметрів.

        Параметри:
            params — об'єкт EnergyParameters з поточними вимірюваннями

        Повертає:
            StabilityReport з індексом стійкості, статусом та рекомендаціями
        """
        # Обчислення вхідних змінних для нечіткого контролера
        voltage_dev = params.voltage_deviation(nominal=220.0)
        freq_dev    = params.frequency_deviation(nominal=50.0)

        # Варіабельність сонячної генерації: 0 кВт → 100 %, 10 кВт → 0 %
        max_solar   = 10.0
        solar_ratio = params.solar_power / max_solar if max_solar > 0 else 0.0
        # Нестабільність: якщо значення близьке до 0 або до максимуму — менш стабільно
        solar_var   = float(np.clip(
            100.0 * (1.0 - abs(solar_ratio - 0.5) * 2),
            0, 100
        ))
        # Більш природна метрика: якщо поточна потужність мала й це вдень → нестабільно
        if params.solar_power < 0.5:
            solar_var = 80.0
        elif params.solar_power > max_solar * 0.9:
            solar_var = 20.0

        # Рівень навантаження (%)
        load_level  = float(np.clip(params.load_power / 12.0 * 100, 0, 100))

        result      = self._fc.compute(voltage_dev, freq_dev, solar_var, load_level)
        si          = result["stability_index"]

        # Визначення статусу
        if si < self.STATUS_THRESHOLDS["CRITICAL"]:
            status = "CRITICAL"
        elif si < self.STATUS_THRESHOLDS["WARNING"]:
            status = "WARNING"
        else:
            status = "STABLE"

        recommendations = self.generate_recommendations(
            StabilityReport(si, status, [], datetime.now()), params
        )

        return StabilityReport(
            stability_index = si,
            status          = status,
            recommendations = recommendations,
            timestamp       = datetime.now(),
        )

    # ── Аналіз тренду ─────────────────────────────────────────────────────

    def analyze_trend(self,
                      history: List[EnergyParameters]) -> Dict[str, object]:
        """
        Аналізувати тенденцію зміни параметрів за переліком вимірювань.

        Повертає словник:
            trend_voltage   — "зростає"/"спадає"/"стабільно"
            trend_solar     — аналогічно
            trend_load      — аналогічно
            volatility      — середнє абсолютне відхилення напруги
            data_points     — кількість точок аналізу
        """
        if len(history) < 2:
            return {"error": "Недостатньо даних для аналізу тренду"}

        voltages  = np.array([p.voltage    for p in history])
        solars    = np.array([p.solar_power for p in history])
        loads     = np.array([p.load_power  for p in history])

        def _trend(arr: np.ndarray) -> str:
            slope = np.polyfit(np.arange(len(arr)), arr, 1)[0]
            if   slope >  0.5: return "зростає"
            elif slope < -0.5: return "спадає"
            else:              return "стабільно"

        return {
            "trend_voltage":  _trend(voltages),
            "trend_solar":    _trend(solars),
            "trend_load":     _trend(loads),
            "volatility":     round(float(np.mean(np.abs(np.diff(voltages)))), 3),
            "data_points":    len(history),
            "avg_voltage":    round(float(np.mean(voltages)), 2),
            "avg_solar":      round(float(np.mean(solars)), 2),
            "avg_load":       round(float(np.mean(loads)), 2),
        }

    # ── Генерація рекомендацій ────────────────────────────────────────────

    def generate_recommendations(self,
                                  report: StabilityReport,
                                  params: EnergyParameters) -> List[str]:
        """
        Сформувати перелік рекомендацій на основі звіту та поточних параметрів.

        Повертає список рядків-рекомендацій (від 0 до 5 пунктів).
        """
        recs = []
        vdev = params.voltage_deviation(220.0)
        fdev = params.frequency_deviation(50.0)

        if vdev > 8:
            recs.append(
                f"Відхилення напруги {vdev:.1f}% перевищує норму — "
                "активувати регулятор напруги (AVR)."
            )
        if fdev > 1.5:
            recs.append(
                f"Відхилення частоти {fdev:.2f}% — "
                "перевірити баланс активної потужності."
            )
        if params.solar_power < 1.0:
            recs.append(
                "Мала генерація СЕС — підключити резервне джерело або "
                "збільшити відбір потужності з батарей."
            )
        if params.battery_level < 25:
            recs.append(
                f"Низький заряд батареї ({params.battery_level:.1f}%) — "
                "обмежити навантаження та зарядити АКБ."
            )
        if params.load_power > 10.0:
            recs.append(
                f"Надмірне навантаження {params.load_power:.2f} кВт — "
                "розглянути скидання некритичних споживачів."
            )
        if report.stability_index < 35:
            recs.append(
                "КРИТИЧНА СТІЙКІСТЬ — необхідне негайне втручання оператора."
            )
        if not recs:
            recs.append("Система працює в нормальному режимі. Втручання не потрібне.")

        return recs

    # ── Метрики стійкості ──────────────────────────────────────────────────

    def calculate_stability_metrics(self,
                                     history: List[StabilityReport]) -> Dict[str, float]:
        """
        Розрахувати статистичні метрики стійкості за переліком звітів.

        Повертає:
            min, max, avg, std — відповідні значення stability_index,
            stable_pct, warning_pct, critical_pct — частки кожного статусу (%)
        """
        if not history:
            return {"error": "Порожня історія"}

        indices = np.array([r.stability_index for r in history])
        total   = len(history)

        stable_n   = sum(1 for r in history if r.status == "STABLE")
        warning_n  = sum(1 for r in history if r.status == "WARNING")
        critical_n = sum(1 for r in history if r.status == "CRITICAL")

        return {
            "min":          round(float(np.min(indices)),  2),
            "max":          round(float(np.max(indices)),  2),
            "avg":          round(float(np.mean(indices)), 2),
            "std":          round(float(np.std(indices)),  2),
            "stable_pct":   round(stable_n   / total * 100, 1),
            "warning_pct":  round(warning_n  / total * 100, 1),
            "critical_pct": round(critical_n / total * 100, 1),
        }
