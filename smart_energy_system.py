"""
smart_energy_system.py — Головний клас системи SmartEnergy (публічний API)
Автор: Батьківна Анастасія Іванівна
"""

import json
import threading
import time
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional

from data_models import (
    EnergyParameters,
    StabilityReport,
    ControlAction,
    SystemStatus,
    SimulationResult,
    SensorConfig,
)
from energy_monitor   import EnergyMonitor
from fuzzy_controller import FuzzyController
from stability_analyzer import StabilityAnalyzer


class SmartEnergySystem:
    """
    Головний клас системи SmartEnergy.

    Забезпечує управління інтелектуальною енергетичною мережею з
    сонячними панелями та нечітким контролером стійкості.

    PUBLIC INTERFACE (API):
    ─────────────────────────────────────────────────────────────────────────
    add_sensor(sensor_id, sensor_type, location) -> bool
        Зареєструвати новий датчик у системі.

    read_parameters() -> EnergyParameters
        Зчитати поточні параметри енергосистеми.

    assess_stability() -> StabilityReport
        Оцінити поточну стійкість системи нечітким контролером.

    apply_control(action: ControlAction) -> bool
        Застосувати керуючий вплив до системи.

    get_recommendations() -> list[str]
        Отримати актуальні рекомендації щодо стабілізації.

    run_simulation(duration_hours, load_profile=None) -> SimulationResult
        Запустити симуляцію роботи системи на задану кількість годин.

    generate_report(filename=None) -> dict
        Сформувати зведений звіт (опціонально зберегти у JSON).

    set_threshold(param, min_val, max_val) -> None
        Встановити допустимий діапазон для параметра.

    get_system_status() -> SystemStatus
        Отримати поточний статус системи.

    start_monitoring(interval_seconds) -> None
        Запустити фоновий моніторинг.

    stop_monitoring() -> None
        Зупинити фоновий моніторинг.

    get_stability_history(last_n=100) -> list[StabilityReport]
        Отримати останні N записів з історії стійкості.
    ─────────────────────────────────────────────────────────────────────────
    """

    DEFAULT_CONFIG = {
        "seed":              42,
        "noise_level":       0.07,
        "nominal_voltage":   220.0,
        "nominal_frequency":  50.0,
    }

    def __init__(self, config: Optional[Dict] = None):
        """
        Ініціалізувати систему SmartEnergy.

        Параметри:
            config (dict, optional) — конфігурація системи.
                seed (int)              — seed для генератора псевдовипадкових чисел
                noise_level (float)     — рівень шуму симуляції (0–1)
                nominal_voltage (float) — номінальна напруга (В)
                nominal_frequency (float) — номінальна частота (Гц)
        """
        cfg = {**self.DEFAULT_CONFIG, **(config or {})}

        self._monitor   = EnergyMonitor(cfg)
        self._fuzzy     = FuzzyController()
        self._analyzer  = StabilityAnalyzer(self._fuzzy)

        self._stability_history : List[StabilityReport]    = []
        self._param_history     : List[EnergyParameters]   = []
        self._control_log       : List[ControlAction]       = []

        self._is_running   = False
        self._monitor_thread: Optional[threading.Thread]   = None
        self._stop_event    = threading.Event()
        self._last_report   : Optional[StabilityReport]    = None
        self._last_params   : Optional[EnergyParameters]   = None

    # ═══════════════════════════════════════════════════════════════════════
    #  PUBLIC API
    # ═══════════════════════════════════════════════════════════════════════

    def add_sensor(self, sensor_id: str, sensor_type: str,
                   location: str) -> bool:
        """
        Зареєструвати новий датчик у системі.

        Параметри:
            sensor_id   — унікальний ідентифікатор датчика
            sensor_type — тип датчика ("voltage", "current", "solar", ...)
            location    — місце встановлення датчика

        Повертає:
            True, якщо датчик успішно доданий; False, якщо вже існує.
        """
        defaults = {
            "voltage":   (180.0, 260.0),
            "current":   (0.0,   100.0),
            "solar":     (0.0,    15.0),
            "frequency": (47.0,   53.0),
            "battery":   (0.0,   100.0),
        }
        lo, hi = defaults.get(sensor_type.lower(), (0.0, 1000.0))
        sc = SensorConfig(
            sensor_id   = sensor_id,
            sensor_type = sensor_type,
            location    = location,
            min_val     = lo,
            max_val     = hi,
        )
        return self._monitor.add_sensor(sc)

    def read_parameters(self) -> EnergyParameters:
        """
        Зчитати поточні параметри енергосистеми з датчиків.

        Повертає:
            EnergyParameters — об'єкт з поточними вимірюваннями
        """
        params = self._monitor.read_parameters()
        self._last_params = params
        self._param_history.append(params)
        return params

    def assess_stability(self) -> StabilityReport:
        """
        Оцінити поточну стійкість системи за допомогою нечіткого контролера.

        Якщо параметри ще не зчитувалися — зчитує автоматично.

        Повертає:
            StabilityReport — звіт з індексом стійкості та рекомендаціями
        """
        if self._last_params is None:
            self.read_parameters()
        report = self._analyzer.assess_stability(self._last_params)
        self._last_report = report
        self._stability_history.append(report)
        return report

    def apply_control(self, action: ControlAction) -> bool:
        """
        Застосувати керуючий вплив до системи.

        Параметри:
            action — об'єкт ControlAction з описом дії

        Повертає:
            True — дія прийнята до виконання; False — невалідна дія
        """
        if not action.action_type or action.priority < 1:
            return False
        self._control_log.append(action)
        print(f"[CONTROL] {action.action_type}: target={action.target_value:.2f}, "
              f"priority={action.priority} — {action.description}")
        return True

    def get_recommendations(self) -> List[str]:
        """
        Отримати актуальні рекомендації щодо стабілізації системи.

        Повертає:
            list[str] — список рекомендацій (порожній, якщо стан ідеальний)
        """
        if self._last_report is None:
            self.assess_stability()
        return self._last_report.recommendations

    def run_simulation(self,
                       duration_hours: int,
                       load_profile: Optional[List[float]] = None
                       ) -> SimulationResult:
        """
        Запустити симуляцію роботи системи.

        Параметри:
            duration_hours — тривалість симуляції (годин, 1–168)
            load_profile   — список погодинних значень навантаження (кВт);
                             якщо None — використовується вбудований профіль

        Повертає:
            SimulationResult — результати з часовим рядом та статистикою
        """
        steps_per_hour = 10
        total_steps    = duration_hours * steps_per_hour

        time_series        : List[EnergyParameters]  = []
        stability_history  : List[StabilityReport]   = []

        print(f"[SIM] Симуляція {duration_hours} годин ({total_steps} кроків)...")

        for step in range(total_steps):
            params = self._monitor.read_parameters()
            report = self._analyzer.assess_stability(params)

            time_series.append(params)
            stability_history.append(report)

            if step % (steps_per_hour * 4) == 0:
                hour = step / steps_per_hour
                print(f"  год {hour:5.1f}: стійкість={report.stability_index:.1f} "
                      f"({report.status}), "
                      f"сонце={params.solar_power:.2f} кВт, "
                      f"напруга={params.voltage:.1f} В")

        indices    = [r.stability_index for r in stability_history]
        avg_stab   = float(np.mean(indices)) if indices else 0.0

        result = SimulationResult(
            duration          = duration_hours,
            time_series       = time_series,
            stability_history = stability_history,
            avg_stability     = round(avg_stab, 2),
        )
        # Зберегти в загальну історію
        self._param_history.extend(time_series)
        self._stability_history.extend(stability_history)

        print(f"[SIM] Завершено. Середня стійкість: {avg_stab:.2f}")
        return result

    def generate_report(self, filename: Optional[str] = None) -> dict:
        """
        Сформувати зведений звіт про роботу системи.

        Параметри:
            filename — шлях для збереження JSON-файлу (опціонально)

        Повертає:
            dict — словник зі зведеною статистикою та поточним станом
        """
        metrics = self._analyzer.calculate_stability_metrics(
            self._stability_history
        ) if self._stability_history else {}

        trend = self._analyzer.analyze_trend(
            self._param_history[-50:]
        ) if len(self._param_history) >= 2 else {}

        report = {
            "generated_at":     datetime.now().isoformat(),
            "system_version":   "SmartEnergy 1.0",
            "author":           "Батьківна Анастасія Іванівна",
            "total_readings":   len(self._param_history),
            "total_assessments":len(self._stability_history),
            "sensor_count":     self._monitor.get_sensor_count(),
            "stability_metrics":metrics,
            "parameter_trend":  trend,
            "current_alerts":   self._monitor.get_alerts(),
            "control_actions":  len(self._control_log),
        }

        if filename:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"[REPORT] Збережено: {filename}")

        return report

    def set_threshold(self, param: str,
                      min_val: float, max_val: float) -> None:
        """
        Встановити допустимий діапазон значень для параметра.

        Параметри:
            param   — назва параметра ("voltage", "frequency", "solar",
                        "load", "battery")
            min_val — мінімально допустиме значення
            max_val — максимально допустиме значення
        """
        self._monitor.set_thresholds(param, min_val, max_val)

    def get_system_status(self) -> SystemStatus:
        """
        Отримати поточний статус системи.

        Повертає:
            SystemStatus — об'єкт зі статусом роботи та тривогами
        """
        return SystemStatus(
            is_running   = self._is_running,
            sensor_count = self._monitor.get_sensor_count(),
            last_update  = (self._last_params.timestamp
                            if self._last_params else datetime.now()),
            alerts       = self._monitor.get_alerts(),
        )

    def start_monitoring(self, interval_seconds: float = 5.0) -> None:
        """
        Запустити фоновий моніторинг системи.

        Параметри:
            interval_seconds — інтервал між вимірюваннями (секунди)
        """
        if self._is_running:
            print("[MONITOR] Моніторинг вже запущено.")
            return

        self._stop_event.clear()
        self._is_running = True

        def _loop():
            print(f"[MONITOR] Фоновий моніторинг запущено "
                  f"(інтервал {interval_seconds}с)")
            while not self._stop_event.is_set():
                try:
                    params = self.read_parameters()
                    report = self._analyzer.assess_stability(params)
                    self._last_report = report
                    self._stability_history.append(report)
                    if report.status != "STABLE":
                        print(f"[MONITOR] [{report.status}] "
                              f"Стійкість={report.stability_index:.1f}")
                except Exception as e:
                    print(f"[MONITOR] Помилка: {e}")
                self._stop_event.wait(interval_seconds)
            print("[MONITOR] Зупинено.")

        self._monitor_thread = threading.Thread(target=_loop, daemon=True)
        self._monitor_thread.start()

    def stop_monitoring(self) -> None:
        """Зупинити фоновий моніторинг системи."""
        if not self._is_running:
            return
        self._stop_event.set()
        self._is_running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=10)

    def get_stability_history(self,
                               last_n: int = 100) -> List[StabilityReport]:
        """
        Отримати останні N записів з історії стійкості.

        Параметри:
            last_n — кількість останніх записів (за замовчуванням 100)

        Повертає:
            list[StabilityReport] — список звітів (від старіших до новіших)
        """
        return self._stability_history[-last_n:]
