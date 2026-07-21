"""
build_documents.py
-------------------
Generates the knowledge-base PDF documents that the RAG pipeline retrieves
from. In a real deployment these would be the building's actual operating
manuals, vendor documents, and past audit reports; for this academic
submission representative documents are authored programmatically so the
RAG pipeline has genuine, retrievable, non-trivial text to work with.

Documents produced (documents/):
    hvac_manual.pdf
    energy_saving_tips.pdf
    building_operating_policy.pdf
    government_energy_standards.pdf
    monthly_energy_report.pdf
    equipment_manuals.pdf
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, ListFlowable, ListItem
from reportlab.lib import colors

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_DIR = os.path.join(BASE_DIR, "documents")
os.makedirs(DOC_DIR, exist_ok=True)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="DocTitle", fontSize=18, leading=22, spaceAfter=14,
                           textColor=colors.HexColor("#0b3d91"), fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="Heading", fontSize=13, leading=16, spaceBefore=12,
                           spaceAfter=6, textColor=colors.HexColor("#1a1a1a"), fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="Body", fontSize=10.5, leading=15, spaceAfter=6))


def make_pdf(filename, title, sections):
    path = os.path.join(DOC_DIR, filename)
    doc = SimpleDocTemplate(path, pagesize=A4,
                             leftMargin=2*cm, rightMargin=2*cm,
                             topMargin=2*cm, bottomMargin=2*cm)
    story = [Paragraph(title, styles["DocTitle"]), Spacer(1, 6)]
    for heading, paragraphs in sections:
        story.append(Paragraph(heading, styles["Heading"]))
        for p in paragraphs:
            if isinstance(p, list):
                story.append(ListFlowable(
                    [ListItem(Paragraph(item, styles["Body"])) for item in p],
                    bulletType="bullet"
                ))
            else:
                story.append(Paragraph(p, styles["Body"]))
    doc.build(story)
    print(f"Created {path}")


def build_hvac_manual():
    sections = [
        ("1. Purpose", [
            "This manual describes the correct operating procedures, maintenance schedule, "
            "and troubleshooting guidance for the building's HVAC (Heating, Ventilation and "
            "Air Conditioning) system, which typically accounts for 35 to 45 percent of total "
            "building electricity consumption."]),
        ("2. Recommended Operating Setpoints", [
            ["Cooling setpoint during occupied hours (9 AM to 6 PM): 24 to 25 degrees Celsius",
             "Cooling setpoint during unoccupied hours: raise to 28 degrees Celsius or switch off",
             "Heating setpoint (where applicable): 20 to 21 degrees Celsius",
             "Humidity should be maintained between 40 and 60 percent for occupant comfort and "
             "equipment longevity"]]),
        ("3. Scheduling Guidance", [
            "HVAC runtime should be tied to the occupancy schedule wherever possible. Pre-cooling "
            "15 minutes before occupancy begins is more energy-efficient than running continuously. "
            "After 6 PM, reducing the cooling setpoint schedule or switching to economy mode can "
            "save approximately 8 to 10 percent of daily HVAC energy, since occupancy drops sharply "
            "outside working hours."]),
        ("4. Preventive Maintenance Schedule", [
            ["Air filters: inspect monthly, replace every 3 months",
             "Condenser coils: clean every 6 months to maintain heat-transfer efficiency",
             "Refrigerant levels: check annually by certified technician",
             "Ductwork: inspect for leaks annually; leaking ducts can raise energy use by 15-20 percent",
             "Thermostat calibration: verify every 6 months"]]),
        ("5. Fault Indicators", [
            "A sustained rise in HVAC runtime percentage without a corresponding rise in outdoor "
            "temperature or occupancy is a strong indicator of a stuck damper, refrigerant leak, "
            "or a sensor fault, and should be investigated by facilities staff within 24 hours."]),
    ]
    make_pdf("hvac_manual.pdf", "HVAC Operations & Maintenance Manual", sections)


def build_energy_tips():
    sections = [
        ("1. Overview", [
            "This guide summarizes practical, low-cost measures to reduce building electricity "
            "consumption without impacting occupant comfort or productivity."]),
        ("2. HVAC Measures", [
            ["Raise cooling setpoint by 1 degree Celsius to save roughly 3-5 percent of HVAC energy",
             "Use occupancy-based scheduling instead of fixed timers",
             "Seal window and door gaps to reduce thermal load"]]),
        ("3. Lighting Measures", [
            ["Replace fluorescent fixtures with LED fittings (up to 50 percent lighting energy reduction)",
             "Install occupancy sensors in low-traffic areas such as corridors and restrooms",
             "Maximize use of daylight and dim artificial lighting accordingly"]]),
        ("4. Equipment & Plug Loads", [
            ["Enable sleep/standby mode on workstations after 10 minutes of inactivity",
             "Shift non-critical heavy equipment (e.g. laundry, water heating) to off-peak tariff hours",
             "Use smart power strips to eliminate phantom load from idle electronics"]]),
        ("5. Behavioural Measures", [
            "Simple staff awareness campaigns (turning off lights and equipment when a room is "
            "unoccupied) typically reduce whole-building consumption by 5 to 8 percent with "
            "negligible cost."]),
    ]
    make_pdf("energy_saving_tips.pdf", "Energy Saving Tips & Best Practices", sections)


def build_operating_policy():
    sections = [
        ("1. Scope", [
            "This policy governs energy usage expectations across all building zones and applies "
            "to facilities staff, tenants, and building management."]),
        ("2. Operating Hours", [
            "Standard occupied hours are 9:00 AM to 6:00 PM, Monday to Friday. Outside these hours "
            "the building is considered unoccupied unless prior notice is given, and HVAC, lighting "
            "and non-essential equipment should default to an energy-saving state."]),
        ("3. Escalation Procedure for Abnormal Consumption", [
            ["Facilities staff are notified automatically when energy consumption deviates more "
             "than 30 percent from the model's expected value for that hour",
             "A first-level check (visual inspection of the affected zone) must occur within 4 hours",
             "If unresolved, a maintenance work order is raised within 24 hours",
             "Recurring anomalies in the same zone trigger a full equipment audit"]]),
        ("4. Reporting", [
            "A monthly energy report is generated summarizing total consumption, cost, carbon "
            "emissions, and any anomalies detected, for review by building management."]),
    ]
    make_pdf("building_operating_policy.pdf", "Building Operating Policy", sections)


def build_government_standards():
    sections = [
        ("1. Purpose", [
            "This document summarizes commonly referenced commercial building energy-efficiency "
            "guidelines used for academic benchmarking purposes in this project."]),
        ("2. Recommended Benchmarks", [
            ["Energy Performance Index (EPI) target for office buildings: 90-120 kWh/sq.m/year "
             "for non-air-conditioned and 150-200 kWh/sq.m/year for air-conditioned buildings "
             "(typical ECBC/BEE reference ranges)",
             "Minimum LED adoption for new lighting installations: 100 percent",
             "Recommended AC setpoint per energy conservation guidelines: not below 24 degrees Celsius"]]),
        ("3. Reporting Obligations", [
            "Commercial buildings above defined connected-load thresholds are typically required "
            "to undergo periodic energy audits and submit consumption data to the relevant "
            "electricity regulatory authority."]),
        ("4. Disclaimer", [
            "These figures are indicative reference values compiled for academic project "
            "benchmarking and should not be used as a substitute for official regulatory "
            "documents in a real deployment."]),
    ]
    make_pdf("government_energy_standards.pdf", "Government Energy Standards (Reference Summary)", sections)


def build_monthly_report():
    sections = [
        ("1. Summary", [
            "This is a representative prior monthly report used to give the RAG knowledge base "
            "historical context that the assistant can reference when answering trend-related "
            "questions."]),
        ("2. Key Figures (Sample Prior Month)", [
            ["Total consumption: 9,840 kWh",
             "Average daily consumption: 328 kWh",
             "Peak demand day: a weekday with outdoor temperature above 36 degrees Celsius, "
             "driven primarily by HVAC load",
             "Anomalies detected: 4 (3 resolved within 24 hours, 1 required a maintenance work order)",
             "Estimated carbon emissions: approximately 8.1 metric tons CO2e (grid-average factor)"]]),
        ("3. Observations", [
            "Consumption consistently peaked between 2 PM and 6 PM on weekdays, correlating with "
            "both maximum occupancy and maximum outdoor temperature. Weekend consumption was "
            "roughly 70 percent lower than weekday consumption, consistent with the building's "
            "occupancy schedule."]),
        ("4. Recommendations Carried Forward", [
            ["Continue enforcing the post-6-PM HVAC setback schedule",
             "Investigate the recurring anomaly zone flagged in week 3",
             "Evaluate LED retrofit for remaining fluorescent fixtures"]]),
    ]
    make_pdf("monthly_energy_report.pdf", "Monthly Energy Report (Sample Historical Reference)", sections)


def build_equipment_manuals():
    sections = [
        ("1. Lighting Fixtures", [
            "LED panel fixtures rated at 18W typically replace 36W fluorescent tubes at "
            "equivalent lumen output, yielding roughly 50 percent lighting energy reduction. "
            "Rated lifetime is approximately 25,000-50,000 hours."]),
        ("2. Smart Thermostats", [
            "Programmable thermostats support occupancy-based scheduling and can be configured "
            "with setback temperatures for unoccupied periods. Recommended setback: +3 to +4 "
            "degrees Celsius relative to the occupied setpoint."]),
        ("3. Variable Frequency Drives (VFDs) on HVAC Motors", [
            "Installing VFDs on air-handling unit motors allows the system to modulate airflow "
            "to actual demand rather than running at fixed speed, typically saving 15-25 percent "
            "of fan energy in partial-load conditions."]),
        ("4. Smart Power Strips", [
            "Smart power strips cut power to peripheral devices when a master device (e.g. a "
            "monitor or PC) enters standby, eliminating phantom/vampire load which can otherwise "
            "account for 5-10 percent of plug-load energy."]),
    ]
    make_pdf("equipment_manuals.pdf", "Equipment Manuals & Specification Summary", sections)


def main():
    build_hvac_manual()
    build_energy_tips()
    build_operating_policy()
    build_government_standards()
    build_monthly_report()
    build_equipment_manuals()


if __name__ == "__main__":
    main()
