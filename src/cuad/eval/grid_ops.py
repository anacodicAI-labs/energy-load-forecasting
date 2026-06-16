from __future__ import annotations

import numpy as np


def reserve_margin_savings(
    point: list[float],
    hi: list[float],
    y_true: list[float],
    pct_rule: float = 0.15,
) -> dict[str, float]:
    """Compares spinning reserve margins procured using standard 15% rule vs CUAD.
    
    Traditional reserve: pct_rule * point (15% of expected load).
    CUAD reserve: hi - point (calibrated upper bound of forecast).
    """
    yt = np.array(y_true)
    pt = np.array(point)
    hit = np.array(hi)
    
    # Traditional fixed margin reserve
    trad_reserve = pct_rule * pt
    trad_procured = trad_reserve
    
    # CUAD calibrated reserve
    cuad_reserve = hit - pt
    cuad_procured = cuad_reserve
    
    # Calculate sum of procured reserve capacity across the test period
    sum_trad = float(np.sum(trad_procured))
    sum_cuad = float(np.sum(cuad_procured))
    
    # Savings: capacity reduction from using calibrated uncertainty
    savings_mw = sum_trad - sum_cuad
    savings_pct = (savings_mw / sum_trad * 100) if sum_trad > 0 else 0.0
    
    # Reliability: fraction of hours where reserve was sufficient (actual load <= forecast + reserve)
    trad_sufficient = (yt <= pt + trad_reserve)
    cuad_sufficient = (yt <= pt + cuad_reserve)
    
    reliability_trad = float(np.mean(trad_sufficient))
    reliability_cuad = float(np.mean(cuad_sufficient))
    
    return {
        "trad_total_reserve_mw": sum_trad,
        "cuad_total_reserve_mw": sum_cuad,
        "savings_mw": savings_mw,
        "savings_pct": savings_pct,
        "reliability_trad": reliability_trad,
        "reliability_cuad": reliability_cuad,
    }


def demand_response_trigger(
    point: list[float],
    hi: list[float],
    y_true: list[float],
    threshold_mw: float,
) -> dict[str, float | int]:
    """Compares Demand Response (DR) trigger accuracy.
    
    Grid operator triggers DR when the forecast exceeds threshold_mw.
    - Point trigger: point > threshold_mw
    - CUAD trigger: hi > threshold_mw (risk-averse trigger)
    """
    yt = np.array(y_true)
    pt = np.array(point)
    hit = np.array(hi)
    
    # Actual events
    actual_event = (yt > threshold_mw)
    n_actual = int(np.sum(actual_event))
    
    # Point forecast triggers
    pt_trigger = (pt > threshold_mw)
    pt_false_alarm = pt_trigger & (~actual_event)
    pt_missed = (~pt_trigger) & actual_event
    pt_correct = pt_trigger & actual_event
    
    # CUAD risk-averse triggers
    cuad_trigger = (hit > threshold_mw)
    cuad_false_alarm = cuad_trigger & (~actual_event)
    cuad_missed = (~cuad_trigger) & actual_event
    cuad_correct = cuad_trigger & actual_event
    
    return {
        "actual_peak_hours": n_actual,
        # Point metrics
        "point_triggers": int(np.sum(pt_trigger)),
        "point_false_alarms": int(np.sum(pt_false_alarm)),
        "point_missed_events": int(np.sum(pt_missed)),
        "point_correct_triggers": int(np.sum(pt_correct)),
        "point_false_alarm_rate": float(np.sum(pt_false_alarm) / np.sum(pt_trigger)) if np.sum(pt_trigger) > 0 else 0.0,
        "point_missed_rate": float(np.sum(pt_missed) / n_actual) if n_actual > 0 else 0.0,
        
        # CUAD metrics
        "cuad_triggers": int(np.sum(cuad_trigger)),
        "cuad_false_alarms": int(np.sum(cuad_false_alarm)),
        "cuad_missed_events": int(np.sum(cuad_missed)),
        "cuad_correct_triggers": int(np.sum(cuad_correct)),
        "cuad_false_alarm_rate": float(np.sum(cuad_false_alarm) / np.sum(cuad_trigger)) if np.sum(cuad_trigger) > 0 else 0.0,
        "cuad_missed_rate": float(np.sum(cuad_missed) / n_actual) if n_actual > 0 else 0.0,
    }
