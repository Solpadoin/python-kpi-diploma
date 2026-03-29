"""
energy_monitor.py — Модуль моніторингу параметрів енергосистеми SmartEnergy
Автор: Батьківна Анастасія Іванівна
"""

import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from data_models import EnergyParameters, SensorConfig


class EnergyMonitor:
    """
    Клас для моніторингу параметрів енергетичної системи.

    Виконує зчитування (або симуляцію) даних з датчиків,
    перевіряє відповідність параметрів порогам та формує тривоги.
    """

    # Номінальні значення
    NOMINAL_VOLTAGE   = 220.0   # В
    NOMINAL_FREQUENCY = 50.0    # Гц
    NOMINAL_SOLAR     = 10.0    # кВт (максимальна потужність панелей)
    NOMINAL_LOAD      = 8.0     # кВт
    NOMINAL_BATTERY   = 80.0    # %

    def __init__(self, config: dict):
        """
        Параметри config:
            seed (int) — seed для numpy random (для відтворюваності)
            noise_level (float) — рівень шуму симуляції (0-1)
            nominal_voltage (float) — номінальна напруга (В)
            nominal_frequency (float) — номінальна частота (Гц)
        """
        self._config       : dict               = config
        self._sensors      : Dict[str, SensorConfig] = {}
        self._thresholds   : Dict[str, Tuple[float, float]] = {
            "voltage":   (198.0, 242.0),   # ±10 % від 220 В
            "frequency": (49.5, 50.5),
            "solar":     (0.0,  15.0),
            "load":      (0.0,  12.0),
            "battery":   (20.0, 100.0),
        }
        self._alerts        : List[str]  = []
        self._rng           = np.random.default_rng(config.get("seed", 42))
        self._noise_level   = float(config.get("noise_level", 0.05))
        self._step          = 0          # крок симуляції

        # Можна перевизначити номінальні значення через config
        self.nom_voltage   = float(config.get("nominal_voltage",   self.NOMINAL_VOLTAGE))
        self.nom_frequency = float(config.get("nominal_frequency", self.NOMINAL_FREQUENCY))

    # ── Датчики ────────────────────────────────────────────────────────────

    def add_sensor(self, sensor_config: SensorConfig) -> bool:
        """
        Додати датчик до системи моніторингу.

        Повертає True, якщо датчик успішно доданий, False — якщо вже існує.
        """
        if sensor_config.sensor_id in self._sensors:
            return False
        self._sensors[sensor_config.sensor_id] = sensor_config
        return True

    def get_sensor_count(self) -> int:
        """Повертає кількість зареєстрованих датчиків."""
        return len(self._sensors)

    # ── Пороги та тривоги ──────────────────────────────────────────────────

    def set_thresholds(self, param: str,
                       min_val: float, max_val: float) -> None:
        """Встановити допустимий діапазон для параметра."""
        self._thresholds[param] = (min_val, max_val)

    def get_alerts(self) -> List[str]:
        """Повертає список активних тривог."""
        return list(self._alerts)

    def _clear_alerts(self) -> None:
        self._alerts.clear()

    def _check_thresholds(self, params: EnergyParameters) -> None:
        """Перевірити параметри та сформувати тривоги."""
        self._clear_alerts()
        checks = {
            "voltage":   params.voltage,
            "frequency": params.frequency,
            "solar":     params.solar_power,
            "load":      params.load_power,
            "battery":   params.battery_level,
        }
        names_ua = {
            "voltage":   "Напруга",
            "frequency": "Частота",
            "solar":     "Потужність СЕС",
            "load":      "Навантаження",
            "battery":   "Заряд батареї",
        }
        for key, value in checks.items():
            lo, hi = self._thresholds.get(key, (-np.inf, np.inf))
            if value < lo:
                self._alerts.append(
                    f"[НИЗЬКЕ] {names_ua[key]}: {value:.2f} < {lo:.2f}")
            elif value > hi:
                self._alerts.append(
                    f"[ВИСОКЕ] {names_ua[key]}: {value:.2f} > {hi:.2f}")

    # ── Зчитування параметрів ──────────────────────────────────────────────

    def read_parameters(self) -> EnergyParameters:
        """
        Симулювати зчитування параметрів з датчиків.

        Генерує реалістичні значення на основі синусоїдального добового профілю
        з додаванням випадкового шуму.
        """
        self._step += 1
        # Час доби (0–24 год), один крок = 6 хвилин
        t_hour = (self._step * 0.1) % 24.0

        # Сонячний профіль (пік о 13:00)
        solar_factor = max(0.0, np.sin(np.pi * (t_hour - 6) / 12))
        solar_base   = self.NOMINAL_SOLAR * solar_factor
        solar_noise  = self._rng.normal(0, self._noise_level * solar_base + 0.1)
        solar_power  = float(np.clip(solar_base + solar_noise, 0, self.NOMINAL_SOLAR * 1.1))

        # Навантаження: вранці та ввечері піки
        load_factor = (0.4
                       + 0.3 * np.sin(np.pi * (t_hour - 8) / 8)
                       + 0.3 * np.sin(np.pi * (t_hour - 18) / 4))
        load_factor = np.clip(load_factor, 0.2, 1.0)
        load_base   = self.NOMINAL_LOAD * load_factor
        load_noise  = self._rng.normal(0, self._noise_level * 0.5)
        load_power  = float(np.clip(load_base + load_noise, 0, self.NOMINAL_LOAD * 1.2))

        # Напруга: залежить від балансу генерація/навантаження
        balance      = solar_power - load_power
        volt_dev     = balance * 1.5     # грубий емпіричний коефіцієнт
        volt_noise   = self._rng.normal(0, self._noise_level * 3)
        voltage      = float(np.clip(self.nom_voltage + volt_dev + volt_noise,
                                     190.0, 250.0))

        # Частота: відхилення пропорційне дисбалансу
        freq_dev     = balance * 0.02
        freq_noise   = self._rng.normal(0, self._noise_level * 0.05)
        frequency    = float(np.clip(self.nom_frequency + freq_dev + freq_noise,
                                     48.0, 52.0))

        # Рівень батареї (повільна зміна)
        bat_noise    = self._rng.normal(0, 0.5)
        battery_base = 60.0 + 20.0 * np.sin(np.pi * t_hour / 12)
        battery      = float(np.clip(battery_base + bat_noise, 10.0, 100.0))

        params = EnergyParameters(
            voltage      = voltage,
            frequency    = frequency,
            solar_power  = solar_power,
            load_power   = load_power,
            battery_level= battery,
            timestamp    = datetime.now(),
        )
        self._check_thresholds(params)
        return params

    # ── Сонячний профіль ───────────────────────────────────────────────────

    def simulate_solar_profile(self, hours: int = 24) -> List[float]:
        """
        Сформувати реалістичний сонячний профіль генерації на задану кількість годин.

        Використовує синусоїдальну базу + випадковий шум хмарності.

        Повертає список погодинних значень потужності (кВт).
        """
        profile = []
        rng = np.random.default_rng(self._config.get("seed", 42) + 100)

        for h in range(hours):
            t = h % 24
            base = max(0.0, np.sin(np.pi * (t - 6) / 12))
            # Хмарність — марківський процес
            cloud = max(0.0, min(1.0, rng.normal(0.5, 0.15)))
            solar = self.NOMINAL_SOLAR * base * (1 - 0.4 * cloud)
            solar = float(np.clip(solar + rng.normal(0, 0.3), 0, self.NOMINAL_SOLAR))
            profile.append(round(solar, 3))

        return profile
