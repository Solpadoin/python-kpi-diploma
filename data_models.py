"""
data_models.py — Моделі даних для системи SmartEnergy
Автор: Батьківна Анастасія Іванівна
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Any


@dataclass
class EnergyParameters:
    """Параметри енергетичної системи, зчитані з датчиків."""
    voltage: float              # Напруга (В)
    frequency: float            # Частота (Гц)
    solar_power: float          # Потужність сонячних панелей (кВт)
    load_power: float           # Потужність навантаження (кВт)
    battery_level: float        # Рівень заряду батареї (%)
    timestamp: datetime = field(default_factory=datetime.now)

    def voltage_deviation(self, nominal: float = 220.0) -> float:
        """Відхилення напруги від номінального значення (%)."""
        return abs(self.voltage - nominal) / nominal * 100

    def frequency_deviation(self, nominal: float = 50.0) -> float:
        """Відхилення частоти від номінального значення (%)."""
        return abs(self.frequency - nominal) / nominal * 100

    def __repr__(self) -> str:
        return (
            f"EnergyParameters(voltage={self.voltage:.2f}V, "
            f"frequency={self.frequency:.3f}Hz, "
            f"solar={self.solar_power:.2f}kW, "
            f"load={self.load_power:.2f}kW, "
            f"battery={self.battery_level:.1f}%)"
        )


@dataclass
class StabilityReport:
    """Звіт про стійкість системи."""
    stability_index: float          # Індекс стійкості (0-100)
    status: str                     # "STABLE", "WARNING", "CRITICAL"
    recommendations: List[str]      # Список рекомендацій
    timestamp: datetime = field(default_factory=datetime.now)

    def is_stable(self) -> bool:
        return self.status == "STABLE"

    def __repr__(self) -> str:
        return (
            f"StabilityReport(index={self.stability_index:.2f}, "
            f"status={self.status}, "
            f"recommendations={len(self.recommendations)})"
        )


@dataclass
class ControlAction:
    """Керуюча дія для стабілізації системи."""
    action_type: str        # Тип дії (напр. "VOLTAGE_ADJUST", "LOAD_SHED")
    target_value: float     # Цільове значення параметра
    priority: int           # Пріоритет (1 — найвищий)
    description: str        # Опис дії

    def __repr__(self) -> str:
        return (
            f"ControlAction(type={self.action_type}, "
            f"target={self.target_value:.2f}, priority={self.priority})"
        )


@dataclass
class SystemStatus:
    """Загальний статус системи SmartEnergy."""
    is_running: bool
    sensor_count: int
    last_update: datetime
    alerts: List[str] = field(default_factory=list)

    def has_alerts(self) -> bool:
        return len(self.alerts) > 0

    def __repr__(self) -> str:
        return (
            f"SystemStatus(running={self.is_running}, "
            f"sensors={self.sensor_count}, "
            f"alerts={len(self.alerts)})"
        )


@dataclass
class SimulationResult:
    """Результат симуляції роботи системи."""
    duration: float                     # Тривалість симуляції (годин)
    time_series: List[EnergyParameters] # Часовий ряд параметрів
    stability_history: List[StabilityReport]  # Історія оцінок стійкості
    avg_stability: float                # Середній індекс стійкості

    def min_stability(self) -> float:
        if not self.stability_history:
            return 0.0
        return min(r.stability_index for r in self.stability_history)

    def max_stability(self) -> float:
        if not self.stability_history:
            return 0.0
        return max(r.stability_index for r in self.stability_history)

    def critical_events(self) -> List[StabilityReport]:
        return [r for r in self.stability_history if r.status == "CRITICAL"]

    def __repr__(self) -> str:
        return (
            f"SimulationResult(duration={self.duration}h, "
            f"points={len(self.time_series)}, "
            f"avg_stability={self.avg_stability:.2f})"
        )


@dataclass
class SensorConfig:
    """Конфігурація датчика."""
    sensor_id: str          # Унікальний ідентифікатор датчика
    sensor_type: str        # Тип датчика (напр. "voltage", "current", "solar")
    location: str           # Місце розташування датчика
    min_val: float          # Мінімальне значення вимірювання
    max_val: float          # Максимальне значення вимірювання

    def is_in_range(self, value: float) -> bool:
        return self.min_val <= value <= self.max_val

    def __repr__(self) -> str:
        return (
            f"SensorConfig(id={self.sensor_id}, "
            f"type={self.sensor_type}, location={self.location})"
        )
