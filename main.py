"""
main.py — Демонстрація повного публічного API системи SmartEnergy
Автор: Батьківна Анастасія Іванівна
"""

import os
import sys
import numpy as np

# Додаємо директорію ПЗ до шляху пошуку модулів
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smart_energy_system import SmartEnergySystem
from data_models import ControlAction


# ─────────────────────────────────────────────────────────────────────────────
def separator(title: str = "") -> None:
    line = "─" * 70
    if title:
        print(f"\n{line}\n  {title}\n{line}")
    else:
        print(line)


def main() -> None:
    output_dir = os.path.dirname(os.path.abspath(__file__))

    separator("ІНІЦІАЛІЗАЦІЯ СИСТЕМИ SmartEnergy")

    # ── 1. Створення системи ─────────────────────────────────────────────────
    system = SmartEnergySystem(config={
        "seed":              2024,
        "noise_level":       0.06,
        "nominal_voltage":   220.0,
        "nominal_frequency":  50.0,
    })
    print("Систему SmartEnergy ініціалізовано.")

    # ── 2. Додавання датчиків (add_sensor) ───────────────────────────────────
    separator("add_sensor() — Реєстрація датчиків")

    sensors = [
        ("VS-01", "voltage",   "Вузол 1 — Введення"),
        ("VS-02", "voltage",   "Вузол 2 — Навантаження"),
        ("CS-01", "current",   "Фідер А"),
        ("SS-01", "solar",     "Масив СЕС — Північ"),
        ("SS-02", "solar",     "Масив СЕС — Південь"),
        ("FS-01", "frequency", "Шина 220 В"),
        ("BS-01", "battery",   "АКБ — Основна"),
    ]

    for sid, stype, loc in sensors:
        ok = system.add_sensor(sid, stype, loc)
        print(f"  add_sensor({sid!r}, {stype!r}, {loc!r}) -> {ok}")

    # Спроба додати вже існуючий датчик
    dup = system.add_sensor("VS-01", "voltage", "Дублікат")
    print(f"  Спроба дублювати VS-01 -> {dup}  (очікується False)")

    # ── 3. Встановлення порогів (set_threshold) ──────────────────────────────
    separator("set_threshold() — Налаштування порогів")

    system.set_threshold("voltage",   200.0, 240.0)
    system.set_threshold("frequency",  49.5,  50.5)
    system.set_threshold("battery",    20.0, 100.0)
    print("  Пороги встановлено: voltage=[200,240], frequency=[49.5,50.5], battery=[20,100]")

    # ── 4. Зчитування параметрів (read_parameters) ───────────────────────────
    separator("read_parameters() — Поточні вимірювання")

    params = system.read_parameters()
    print(f"  {params}")
    print(f"  voltage_deviation = {params.voltage_deviation():.2f}%")
    print(f"  frequency_deviation = {params.frequency_deviation():.3f}%")

    # ── 5. Оцінка стійкості (assess_stability) ───────────────────────────────
    separator("assess_stability() — Нечіткий аналіз стійкості")

    report = system.assess_stability()
    print(f"  stability_index  = {report.stability_index:.2f}")
    print(f"  status           = {report.status}")
    print(f"  Рекомендації ({len(report.recommendations)}):")
    for i, r in enumerate(report.recommendations, 1):
        print(f"    {i}. {r}")

    # ── 6. Застосування керуючої дії (apply_control) ─────────────────────────
    separator("apply_control() — Керуючий вплив")

    action = ControlAction(
        action_type  = "VOLTAGE_ADJUST",
        target_value = 220.0,
        priority     = 1,
        description  = "Корекція напруги до номіналу 220 В"
    )
    ok = system.apply_control(action)
    print(f"  apply_control({action}) -> {ok}")

    # ── 7. Рекомендації (get_recommendations) ────────────────────────────────
    separator("get_recommendations() — Актуальні рекомендації")

    recs = system.get_recommendations()
    for i, r in enumerate(recs, 1):
        print(f"  {i}. {r}")

    # ── 8. Статус системи (get_system_status) ────────────────────────────────
    separator("get_system_status() — Статус системи")

    status = system.get_system_status()
    print(f"  is_running   = {status.is_running}")
    print(f"  sensor_count = {status.sensor_count}")
    print(f"  last_update  = {status.last_update.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  alerts       = {status.alerts}")

    # ── 9. Симуляція 24 год (run_simulation) ─────────────────────────────────
    separator("run_simulation(24) — Симуляція добового циклу")

    sim_result = system.run_simulation(duration_hours=24)
    print(f"\n  Підсумок симуляції:")
    print(f"  duration         = {sim_result.duration} год")
    print(f"  data_points      = {len(sim_result.time_series)}")
    print(f"  avg_stability    = {sim_result.avg_stability:.2f}")
    print(f"  min_stability    = {sim_result.min_stability():.2f}")
    print(f"  max_stability    = {sim_result.max_stability():.2f}")
    print(f"  critical_events  = {len(sim_result.critical_events())}")

    # ── 10. Генерація звіту (generate_report) ────────────────────────────────
    separator("generate_report() — Зведений звіт")

    report_path = os.path.join(output_dir, "system_report.json")
    report_dict = system.generate_report(filename=report_path)
    print(f"  Ключові поля звіту:")
    for k, v in report_dict.items():
        if isinstance(v, dict):
            print(f"    {k}: {{...}}")
        else:
            print(f"    {k}: {v}")

    # ── 11. Історія стійкості (get_stability_history) ────────────────────────
    separator("get_stability_history(20) — Остання 20 записів")

    hist = system.get_stability_history(last_n=20)
    print(f"  Отримано {len(hist)} записів.")
    for h in hist[::5]:        # кожен 5-й
        print(f"    [{h.timestamp.strftime('%H:%M:%S')}] "
              f"index={h.stability_index:.1f} status={h.status}")

    # ── 12. Фоновий моніторинг (start/stop_monitoring) ───────────────────────
    separator("start_monitoring() / stop_monitoring() — Фоновий моніторинг")

    import time
    system.start_monitoring(interval_seconds=0.5)
    print("  Моніторинг запущено, зачекаємо 2 секунди...")
    time.sleep(2)
    system.stop_monitoring()
    print("  Моніторинг зупинено.")

    # ── 13. Візуалізація результатів ─────────────────────────────────────────
    separator("Побудова графіків")

    # Дані симуляції
    ts_indices   = [r.stability_index for r in sim_result.stability_history]
    ts_solar     = [p.solar_power     for p in sim_result.time_series]
    ts_voltage   = [p.voltage         for p in sim_result.time_series]
    steps        = np.arange(len(ts_indices))
    hours        = steps / 10.0   # 10 кроків/год

    # ── Графік 1: стійкість та напруга ────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Симуляція добового циклу системи SmartEnergy",
                 fontsize=13, fontweight="bold")

    # Стійкість
    ax1.plot(hours, ts_indices, color="steelblue", linewidth=1.5, label="Індекс стійкості")
    ax1.axhline(60, color="orange", linestyle="--", linewidth=1,  label="Поріг WARNING (60)")
    ax1.axhline(35, color="red",    linestyle="--", linewidth=1,  label="Поріг CRITICAL (35)")
    ax1.fill_between(hours, 0,  35, alpha=0.08, color="red")
    ax1.fill_between(hours, 35, 60, alpha=0.06, color="orange")
    ax1.set_ylabel("Індекс стійкості"); ax1.set_ylim(0, 105)
    ax1.legend(loc="lower right"); ax1.grid(True, alpha=0.3)

    # Напруга
    ax2.plot(hours, ts_voltage, color="darkorange", linewidth=1.2, label="Напруга (В)")
    ax2.axhline(220, color="green",  linestyle="--", linewidth=1, label="Номінал 220 В")
    ax2.axhline(200, color="red",    linestyle=":",  linewidth=1, label="Мін. поріг 200 В")
    ax2.axhline(240, color="red",    linestyle=":",  linewidth=1, label="Макс. поріг 240 В")
    ax2.set_xlabel("Час (годин)"); ax2.set_ylabel("Напруга (В)")
    ax2.legend(loc="upper right"); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot1_path = os.path.join(output_dir, "stability_simulation.png")
    plt.savefig(plot1_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Збережено: {plot1_path}")

    # ── Графік 2: сонячний профіль ────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(hours, ts_solar, color="gold", linewidth=1.5, label="Поточна генерація (кВт)")
    ax.fill_between(hours, 0, ts_solar, alpha=0.25, color="yellow")

    # Зразковий профіль навантаження
    ts_load = [p.load_power for p in sim_result.time_series]
    ax.plot(hours, ts_load, color="tomato", linewidth=1.2,
            linestyle="--", label="Навантаження (кВт)")

    ax.set_title("Добовий профіль: генерація СЕС та навантаження",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Час (годин)"); ax.set_ylabel("Потужність (кВт)")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot2_path = os.path.join(output_dir, "solar_profile.png")
    plt.savefig(plot2_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Збережено: {plot2_path}")

    # ── Функції належності ────────────────────────────────────────────────
    mf_path = system._fuzzy.visualize_membership_functions(save_dir=output_dir)
    print(f"  Збережено: {mf_path}")

    # ── Підсумок ──────────────────────────────────────────────────────────
    separator("ПІДСУМОК ДЕМОНСТРАЦІЇ API")
    metrics = system._analyzer.calculate_stability_metrics(
        system.get_stability_history()
    )
    print(f"  Всього зчитувань: {report_dict['total_readings']}")
    print(f"  Всього оцінок:    {report_dict['total_assessments']}")
    print(f"  Датчиків:         {report_dict['sensor_count']}")
    print(f"  Метрики стійкості:")
    for k, v in metrics.items():
        print(f"    {k}: {v}")

    separator("ЗАВЕРШЕНО")
    print("  Усі методи публічного API продемонстровано успішно.")
    print(f"  Збережені файли:")
    print(f"    {report_path}")
    print(f"    {plot1_path}")
    print(f"    {plot2_path}")
    print(f"    {mf_path}")


if __name__ == "__main__":
    main()
