"""
recommendation_engine.py
-------------------------
Rule-based recommendation layer, applied on top of ML predictions/anomaly
flags to generate concrete, actionable suggestions. Complements the RAG
layer (which retrieves *general* guidance from documents) with reasoning
over the *current* sensor readings.
"""


def evaluate_rules(temperature_c, occupancy_count, hvac_runtime_pct, hour, is_weekend):
    recommendations = []

    if temperature_c > 30 and occupancy_count == 0:
        recommendations.append("Outdoor temperature is high but occupancy is zero — "
                                "HVAC/AC can be safely turned off to save energy.")

    if occupancy_count == 0 and hvac_runtime_pct > 10:
        recommendations.append("Zero occupancy detected while HVAC is still running — "
                                "check for a scheduling fault or stuck damper.")

    if occupancy_count == 0 and (hour < 8 or hour > 19):
        recommendations.append("Building is unoccupied outside operating hours — "
                                "ensure lighting and non-essential equipment are switched off.")

    if is_weekend and hvac_runtime_pct > 20:
        recommendations.append("Elevated HVAC usage detected on a weekend — "
                                "verify whether this is planned maintenance or a fault.")

    if hour in (18, 19, 20) and hvac_runtime_pct > 40:
        recommendations.append("HVAC runtime is high heading into the evening — "
                                "consider applying the post-6-PM setback schedule "
                                "(raise cooling setpoint) to save roughly 8-10% energy.")

    if not recommendations:
        recommendations.append("Current readings are within expected operating parameters. "
                                "No immediate action required.")

    return recommendations


if __name__ == "__main__":
    print(evaluate_rules(temperature_c=33, occupancy_count=0, hvac_runtime_pct=15, hour=14, is_weekend=False))
    print(evaluate_rules(temperature_c=27, occupancy_count=40, hvac_runtime_pct=35, hour=15, is_weekend=False))
