import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import pubchempy as pcp
import requests
import re
from sklearn.preprocessing import MinMaxScaler
from fpdf import FPDF

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="CHEM-CYCLE AI | Waste-to-Value Platform",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 CHEM-CYCLE AI – Intelligent Chemical Waste-to-Value Platform")
st.markdown("Waste Category -> Live PubChem Property Extraction -> AI-Driven Separation & Reuse Recommendation.")

# ---------------------------------------------------------
# 2. INTEGRATED WASTE-TO-CHEMICAL KNOWLEDGE BASE
# ---------------------------------------------------------
@st.cache_data
def load_recovery_database():
    data = [
        # Used Solvents - Ethanol
        {"Waste_Type": "Used solvent", "Chemical": "Ethanol", "Contamination": "Water", "Min_Purity": 50,
         "Method": "Fractional Distillation", "Energy_kWh_per_L": 1.2, "Cost_USD_per_L": 0.45,
         "Efficiency_%": 92, "CO2_Saved_kg_per_L": 1.8, "Value_Product": "Industrial Grade Ethanol (95%)",
         "Reason": "PubChem Boiling Point (78.3°C) vs Water (100°C) creates a clean thermal separation window."},
        
        {"Waste_Type": "Used solvent", "Chemical": "Ethanol", "Contamination": "Water", "Min_Purity": 85,
         "Method": "Pervaporation Membrane", "Energy_kWh_per_L": 0.6, "Cost_USD_per_L": 0.70,
         "Efficiency_%": 98, "CO2_Saved_kg_per_L": 2.1, "Value_Product": "Anhydrous Bioethanol (99.5%)",
         "Reason": "Breaks the ethanol-water azeotrope at high purity with minimal thermal energy."},

        {"Waste_Type": "Used solvent", "Chemical": "Ethanol", "Contamination": "Organic impurities", "Min_Purity": 40,
         "Method": "Activated Carbon Adsorption + Distillation", "Energy_kWh_per_L": 1.5, "Cost_USD_per_L": 0.65,
         "Efficiency_%": 88, "CO2_Saved_kg_per_L": 1.5, "Value_Product": "Laboratory Cleaning Solvent",
         "Reason": "Adsorption traps heavy organic contaminants before distilling pure ethanol."},

        # Used Solvents - Acetone
        {"Waste_Type": "Used solvent", "Chemical": "Acetone", "Contamination": "Water", "Min_Purity": 50,
         "Method": "Simple / Fractional Distillation", "Energy_kWh_per_L": 0.9, "Cost_USD_per_L": 0.40,
         "Efficiency_%": 95, "CO2_Saved_kg_per_L": 1.9, "Value_Product": "Technical Grade Acetone (99%)",
         "Reason": "Low PubChem Boiling Point (56°C) enables rapid, low-energy vapor recovery."},

        {"Waste_Type": "Used solvent", "Chemical": "Acetone", "Contamination": "Organic impurities", "Min_Purity": 40,
         "Method": "Vacuum Distillation + Carbon Polishing", "Energy_kWh_per_L": 1.1, "Cost_USD_per_L": 0.55,
         "Efficiency_%": 91, "CO2_Saved_kg_per_L": 1.6, "Value_Product": "Lab-Grade Cleaning Solvent",
         "Reason": "Lower pressure distillation avoids degrading dissolved organic resins."},

        # Used Solvents - Methanol
        {"Waste_Type": "Used solvent", "Chemical": "Methanol", "Contamination": "Water", "Min_Purity": 50,
         "Method": "Rectification Column Distillation", "Energy_kWh_per_L": 1.0, "Cost_USD_per_L": 0.42,
         "Efficiency_%": 94, "CO2_Saved_kg_per_L": 1.85, "Value_Product": "Fuel-Cell / Biodiesel Grade Methanol",
         "Reason": "Low boiling point (64.7°C) and zero azeotrope with water allow straightforward distillation."},

        # Dye Wastewater
        {"Waste_Type": "Dye wastewater", "Chemical": "Methylene Blue", "Contamination": "Water & Salts", "Min_Purity": 5,
         "Method": "Advanced Oxidation Process (AOP)", "Energy_kWh_per_L": 2.5, "Cost_USD_per_L": 0.90,
         "Efficiency_%": 95, "CO2_Saved_kg_per_L": 0.8, "Value_Product": "Reclaimable Industrial Process Water",
         "Reason": "Hydroxyl radicals mineralize aromatic dye rings without creating toxic sludge."},

        {"Waste_Type": "Dye wastewater", "Chemical": "Methylene Blue", "Contamination": "Water & Salts", "Min_Purity": 5,
         "Method": "Nanofiltration Membrane", "Energy_kWh_per_L": 1.1, "Cost_USD_per_L": 0.60,
         "Efficiency_%": 89, "CO2_Saved_kg_per_L": 1.2, "Value_Product": "Concentrated Dye Paste + Reusable Brine",
         "Reason": "High molecular weight (~319 g/mol) lets nanofiltration membranes reject dye molecules cleanly."},

        # Agricultural Chemical Residues
        {"Waste_Type": "Agricultural chemical residues", "Chemical": "Malathion", "Contamination": "Soil & Water", "Min_Purity": 10,
         "Method": "Bioremediation & Composting", "Energy_kWh_per_L": 0.3, "Cost_USD_per_L": 0.25,
         "Efficiency_%": 82, "CO2_Saved_kg_per_L": 1.4, "Value_Product": "Nutrient-Rich Bio-Fertilizer",
         "Reason": "Microbial enzymatic hydrolysis safely breaks down organophosphate esters."},

        {"Waste_Type": "Agricultural chemical residues", "Chemical": "Malathion", "Contamination": "Soil & Water", "Min_Purity": 15,
         "Method": "Granular Activated Carbon Filtration", "Energy_kWh_per_L": 0.7, "Cost_USD_per_L": 0.48,
         "Efficiency_%": 88, "CO2_Saved_kg_per_L": 1.1, "Value_Product": "Filtered Agricultural Irrigation Water",
         "Reason": "Hydrophobic pesticide molecules adsorb strongly onto microporous carbon."},

        # Food-Processing Chemical Waste
        {"Waste_Type": "Food-processing chemical waste", "Chemical": "Citric Acid", "Contamination": "Sugars & Pulp", "Min_Purity": 15,
         "Method": "Electrodialysis", "Energy_kWh_per_L": 1.4, "Cost_USD_per_L": 0.55,
         "Efficiency_%": 91, "CO2_Saved_kg_per_L": 1.6, "Value_Product": "Food-Grade Acidulant / Preservative",
         "Reason": "Selectively migrates charged citrate ions across membranes while leaving neutral sugars behind."},

        {"Waste_Type": "Food-processing chemical waste", "Chemical": "Citric Acid", "Contamination": "Sugars & Pulp", "Min_Purity": 20,
         "Method": "Ion-Exchange Chromatography", "Energy_kWh_per_L": 1.1, "Cost_USD_per_L": 0.62,
         "Efficiency_%": 94, "CO2_Saved_kg_per_L": 1.7, "Value_Product": "Pharmaceutical-Grade Citric Acid",
         "Reason": "Anion-exchange resins selectively capture organic acids from fermentation broth."},

        # Industrial Organic Waste
        {"Waste_Type": "Industrial organic waste", "Chemical": "Terephthalic acid", "Contamination": "Mixed Plastics", "Min_Purity": 60,
         "Method": "Glycolysis (Chemical Depolymerization)", "Energy_kWh_per_L": 2.1, "Cost_USD_per_L": 0.85,
         "Efficiency_%": 94, "CO2_Saved_kg_per_L": 2.5, "Value_Product": "BHET Monomer for Circular Polymers",
         "Reason": "Depolymerizes polyester waste back into virgin-grade monomers for circular textile reuse."},

        {"Waste_Type": "Industrial organic waste", "Chemical": "Terephthalic acid", "Contamination": "Mixed Plastics", "Min_Purity": 50,
         "Method": "Enzymatic Hydrolysis (PETase)", "Energy_kWh_per_L": 0.9, "Cost_USD_per_L": 0.95,
         "Efficiency_%": 87, "CO2_Saved_kg_per_L": 2.8, "Value_Product": "Purified TPA Monomer & Ethylene Glycol",
         "Reason": "Low-temperature biological cleavage avoids harsh chemical catalysts."}
    ]
    return pd.DataFrame(data)

df_db = load_recovery_database()

# ---------------------------------------------------------
# 3. PUBCHEM LIVE DATA + PROPERTY-DRIVEN RECOVERY ENGINE
# ---------------------------------------------------------
def extract_pubchem_section_value(data_json, heading_name):
    try:
        sections = data_json.get("Record", {}).get("Section", [])
        for sec in sections:
            for sub in sec.get("Section", []):
                for sub_sub in sub.get("Section", []):
                    if sub_sub.get("TOCHeading") == heading_name:
                        info = sub_sub.get("Information", [{}])[0]
                        val = info.get("Value", {})
                        if "StringWithMarkup" in val:
                            return val["StringWithMarkup"][0].get("String", "N/A")
                        elif "Number" in val:
                            unit = val.get("Unit", "")
                            return f"{val['Number'][0]} {unit}".strip()
                if sub.get("TOCHeading") == heading_name:
                    info_list = sub.get("Information", [])
                    hazards = []
                    for item in info_list:
                        if item.get("Name") == "GHS Hazard Statements":
                            for markup in item.get("Value", {}).get("StringWithMarkup", []):
                                text = markup.get("String", "")
                                if text:
                                    hazards.append(text.split(":")[0])
                    if hazards:
                        return ", ".join(list(dict.fromkeys(hazards))[:4])
    except Exception:
        pass
    return "Not Listed"

@st.cache_data(show_spinner=False)
def get_pubchem_full_profile(chemical_name):
    try:
        clean_name = chemical_name.split("/")[0].strip()
        compounds = pcp.get_compounds(clean_name, 'name')
        if not compounds:
            return None

        c = compounds[0]
        cid = c.cid
        pug_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/{cid}/JSON"
        resp = requests.get(pug_url, timeout=6)
        
        boiling_point = "Not Listed"
        density = "Not Listed"
        hazards = "Not Listed"

        if resp.status_code == 200:
            pug_data = resp.json()
            boiling_point = extract_pubchem_section_value(pug_data, "Boiling Point")
            density = extract_pubchem_section_value(pug_data, "Density")
            hazards = extract_pubchem_section_value(pug_data, "Hazards Identification")

        return {
            "CID": cid,
            "IUPAC Name": c.iupac_name or "N/A",
            "Molecular Formula": c.molecular_formula or "N/A",
            "Molecular Weight": float(c.molecular_weight) if c.molecular_weight else 0.0,
            "Boiling Point": boiling_point,
            "Density": density,
            "Hazard Codes (GHS)": hazards
        }
    except Exception:
        return None

def predict_methods_from_pubchem(waste_type, chem_name, chem_props, purity):
    """Uses live PubChem physical properties (Boiling Point, MW) to determine how to filter & reuse."""
    bp_str = chem_props.get("Boiling Point", "")
    mw = chem_props.get("Molecular Weight", 100.0)
    
    bp_val = None
    match = re.search(r"(-?\d+\.?\d*)\s*°?C", bp_str)
    if match:
        bp_val = float(match.group(1))

    rows = []
    # 1. Thermal Separation Check based on PubChem Boiling Point
    if bp_val is not None and bp_val < 160:
        eff = min(96, max(78, int(85 + (purity * 0.1) - (bp_val * 0.05))))
        rows.append({
            "Waste_Type": waste_type, "Chemical": chem_name, "Contamination": "Mixed", "Min_Purity": 40,
            "Method": "Fractional Distillation", "Energy_kWh_per_L": round(0.5 + (bp_val / 120.0), 2),
            "Cost_USD_per_L": round(0.35 + (bp_val / 300.0), 2), "Efficiency_%": eff,
            "CO2_Saved_kg_per_L": 1.85, "Value_Product": f"Purified {chem_name} (>98% Reuse Grade)",
            "Reason": f"PubChem Boiling Point ({bp_val}°C) enables efficient vapor-liquid thermal separation."
        })
    elif bp_val is not None and bp_val >= 160:
        eff = min(93, max(75, int(80 + (purity * 0.1))))
        rows.append({
            "Waste_Type": waste_type, "Chemical": chem_name, "Contamination": "Mixed", "Min_Purity": 40,
            "Method": "Vacuum Distillation", "Energy_kWh_per_L": 1.65,
            "Cost_USD_per_L": 0.68, "Efficiency_%": eff,
            "CO2_Saved_kg_per_L": 1.50, "Value_Product": f"Recovered High-Purity {chem_name}",
            "Reason": f"High PubChem Boiling Point ({bp_val}°C) requires vacuum pressure to prevent thermal breakdown."
        })

    # 2. Membrane / Extraction Check based on PubChem Molecular Weight
    if mw > 150:
        rows.append({
            "Waste_Type": waste_type, "Chemical": chem_name, "Contamination": "Mixed", "Min_Purity": 15,
            "Method": "Nanofiltration / Reverse Osmosis Membrane", "Energy_kWh_per_L": 0.95,
            "Cost_USD_per_L": 0.58, "Efficiency_%": min(94, int(84 + purity * 0.08)),
            "CO2_Saved_kg_per_L": 1.70, "Value_Product": f"Concentrated {chem_name} + Reclaimed Water",
            "Reason": f"High PubChem Molecular Weight ({mw} g/mol) allows non-thermal membrane filtration."
        })
    else:
        rows.append({
            "Waste_Type": waste_type, "Chemical": chem_name, "Contamination": "Mixed", "Min_Purity": 20,
            "Method": "Liquid-Liquid Solvent Extraction", "Energy_kWh_per_L": 0.85,
            "Cost_USD_per_L": 0.52, "Efficiency_%": min(90, int(79 + purity * 0.09)),
            "CO2_Saved_kg_per_L": 1.40, "Value_Product": f"Extracted {chem_name} Concentrate",
            "Reason": f"Low PubChem Molecular Weight ({mw} g/mol) favors selective partitioning into a green solvent."
        })

    return pd.DataFrame(rows)

# ---------------------------------------------------------
# 4. ML / MULTI-CRITERIA RANKING ENGINE (Scikit-Learn)
# ---------------------------------------------------------
def rank_recovery_methods(filtered_df, objective):
    df = filtered_df.copy()
    if len(df) == 0:
        return df

    scaler = MinMaxScaler()
    
    if len(df) > 1:
        df['Norm_Efficiency'] = scaler.fit_transform(df[['Efficiency_%']])
        df['Norm_CO2'] = scaler.fit_transform(df[['CO2_Saved_kg_per_L']])
        df['Norm_Cost'] = 1 - scaler.fit_transform(df[['Cost_USD_per_L']])
        df['Norm_Energy'] = 1 - scaler.fit_transform(df[['Energy_kWh_per_L']])
    else:
        df['Norm_Efficiency'] = df['Efficiency_%'] / 100.0
        df['Norm_CO2'] = np.clip(df['CO2_Saved_kg_per_L'] / 3.0, 0, 1)
        df['Norm_Cost'] = np.clip(1 - (df['Cost_USD_per_L'] / 1.5), 0, 1)
        df['Norm_Energy'] = np.clip(1 - (df['Energy_kWh_per_L'] / 3.0), 0, 1)

    if objective == "Reuse":
        weights = {'eff': 0.45, 'cost': 0.20, 'energy': 0.20, 'co2': 0.15}
    elif objective == "Cost Reduction":
        weights = {'eff': 0.20, 'cost': 0.45, 'energy': 0.25, 'co2': 0.10}
    else:  # Environmental Sustainability
        weights = {'eff': 0.20, 'cost': 0.15, 'energy': 0.30, 'co2': 0.35}

    df['Suitability_Score'] = (
        df['Norm_Efficiency'] * weights['eff'] +
        df['Norm_Cost'] * weights['cost'] +
        df['Norm_Energy'] * weights['energy'] +
        df['Norm_CO2'] * weights['co2']
    ) * 100

    df['Suitability_Score'] = df['Suitability_Score'].round(1)
    return df.sort_values(by='Suitability_Score', ascending=False)

# ---------------------------------------------------------
# 5. PDF REPORT GENERATOR
# ---------------------------------------------------------
def safe_text(text):
    return str(text).encode('latin-1', 'replace').decode('latin-1')

def create_pdf_report(inputs, top_method, chem_props):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(200, 10, txt="CHEM-CYCLE AI - Waste-to-Value Assessment Report", ln=True, align='C')
    pdf.ln(6)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="1. Waste & Chemical Input Profile", ln=True)
    pdf.set_font("Arial", '', 11)
    for k, v in inputs.items():
        pdf.cell(200, 7, txt=safe_text(f"   - {k}: {v}"), ln=True)
    pdf.ln(4)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="2. PubChem Molecular, Physical & Hazard Profile", ln=True)
    pdf.set_font("Arial", '', 11)
        if chem_props:
            for k, v in chem_props.items():
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.w - pdf.l_margin - pdf.r_margin,
                7,
                txt=safe_text(f"- {k}: {v}")
            )
        else:
            pdf.cell(200, 7, txt=" - Live PubChem data unavailable (Offline mode)", ln=True)

    pdf.ln(4)
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="3. Recommended Separation & Reuse Method", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(200, 7, txt=safe_text(f"   - Method: {top_method['Method']}"), ln=True)
    pdf.cell(200, 7, txt=safe_text(f"   - Recovery Efficiency: {top_method['Efficiency_%']}%"), ln=True)
    pdf.cell(200, 7, txt=safe_text(f"   - Suitability Score: {top_method['Suitability_Score']} / 100"), ln=True)
    pdf.cell(200, 7, txt=safe_text(f"   - Value-Added Output: {top_method['Value_Product']}"), ln=True)
    pdf.multi_cell(0, 7, txt=safe_text(f"   - Technical Justification: {top_method['Reason']}"))
    pdf.ln(4)

    pdf.set_font("Arial", 'B', 12)
    pdf.cell(200, 8, txt="4. Estimated Impact for Batch Volume", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(200, 7, txt=f"   - Estimated Processing Cost: ${top_method['Batch_Cost_USD']}", ln=True)
    pdf.cell(200, 7, txt=f"   - Estimated Energy Required: {top_method['Batch_Energy_kWh']} kWh", ln=True)
    pdf.cell(200, 7, txt=f"   - Carbon Footprint Reduction: {top_method['Batch_CO2_Saved_kg']} kg CO2e saved", ln=True)

    return pdf.output(dest="S").encode("latin-1")

# ---------------------------------------------------------
# 6. SIDEBAR - UNIFIED WASTE-TO-PUBCHEM INPUT PANEL
# ---------------------------------------------------------
st.sidebar.header("📥 Step 1: Identify Waste & Chemical")

# 1. Select Waste Type
waste_type = st.sidebar.selectbox("Waste Type", df_db["Waste_Type"].unique())

# 2. Suggest known chemicals inside that waste, PLUS allow typing any chemical directly
suggested_chems = list(df_db[df_db["Waste_Type"] == waste_type]["Chemical"].unique())
selected_suggestion = st.sidebar.selectbox(
    "Common Chemicals in this Waste (or select 'Other')",
    suggested_chems + ["Other (Type Custom Chemical)"]
)

if selected_suggestion == "Other (Type Custom Chemical)":
    target_chem = st.sidebar.text_input("Enter Chemical Name inside Waste (PubChem Lookup)", value="Benzene")
else:
    target_chem = selected_suggestion

# 3. Contamination & Batch Details
available_contam = list(df_db[df_db["Waste_Type"] == waste_type]["Contamination"].unique())
contamination = st.sidebar.selectbox("Primary Contamination", available_contam + ["Mixed Impurities"])

purity = st.sidebar.slider("Chemical Purity in Waste (%)", min_value=1, max_value=99, value=70)
quantity_ml = st.sidebar.number_input("Waste Quantity (ml)", min_value=10, max_value=100000, value=500, step=50)

objective = st.sidebar.radio(
    "Recovery Objective",
    ["Reuse", "Cost Reduction", "Environmental Sustainability"]
)

analyze_btn = st.sidebar.button("🔍 Fetch PubChem & Recommend Recovery", type="primary")

# ---------------------------------------------------------
# 7. MAIN DASHBOARD EXECUTION (SINGLE UNIFIED PIPELINE)
# ---------------------------------------------------------
if analyze_btn:
    user_inputs = {
        "Waste Type": waste_type,
        "Target Chemical": target_chem,
        "Purity (%)": f"{purity}%",
        "Quantity (ml)": quantity_ml,
        "Contamination": contamination,
        "Recovery Objective": objective
    }

    # STEP 1: Automatically fetch the selected waste's chemical properties from PubChem
    st.subheader(f"1️⃣ Live PubChem Profile for '{target_chem}' (from {waste_type})")
    with st.spinner(f"Connecting to PubChem to analyze '{target_chem}' properties..."):
        chem_props = get_pubchem_full_profile(target_chem)

    if chem_props:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("PubChem CID", chem_props["CID"])
        col2.metric("Molecular Formula", chem_props["Molecular Formula"])
        col3.metric("Molecular Weight", f"{chem_props['Molecular Weight']} g/mol")
        col4.metric("Boiling Point", chem_props["Boiling Point"])

        c_phys1, c_phys2, c_phys3 = st.columns([1, 1, 2])
        c_phys1.info(f"**Density:** {chem_props['Density']}")
        c_phys2.warning(f"**GHS Hazards:** {chem_props['Hazard Codes (GHS)']}")
        c_phys3.success(f"**IUPAC Name:** {chem_props['IUPAC Name']}")
    else:
        st.warning(f"Could not find '{target_chem}' on PubChem. Check spelling or internet connection.")

    st.divider()

    # STEP 2: Combine Waste Context + PubChem Properties to recommend Filtration/Reuse
    st.subheader("2️⃣ Recommended Separation & Reuse Method")
    
    # Check if exact chemical + waste type exists in our curated industrial database
    db_matches = df_db[
        (df_db["Waste_Type"] == waste_type) &
        (df_db["Chemical"].str.lower() == target_chem.strip().lower())
    ]

    if not db_matches.empty:
        exact_contam = db_matches[db_matches["Contamination"] == contamination]
        matches = exact_contam if not exact_contam.empty else db_matches
    elif chem_props:
        # Dynamically derive separation methods using PubChem's Boiling Point & Molecular Weight
        matches = predict_methods_from_pubchem(waste_type, target_chem, chem_props, purity)
    else:
        matches = pd.DataFrame()

    ranked_df = rank_recovery_methods(matches, objective)

    if ranked_df.empty:
        st.error("Unable to generate recovery methods. Please enter a valid chemical name.")
    else:
        qty_L = quantity_ml / 1000.0
        ranked_df["Batch_Cost_USD"] = (ranked_df["Cost_USD_per_L"] * qty_L).round(2)
        ranked_df["Batch_Energy_kWh"] = (ranked_df["Energy_kWh_per_L"] * qty_L).round(2)
        ranked_df["Batch_CO2_Saved_kg"] = (ranked_df["CO2_Saved_kg_per_L"] * qty_L).round(2)

        top_choice = ranked_df.iloc[0]

        st.success(f"🏆 **Best Method to Separate & Reuse {target_chem}:** {top_choice['Method']} (Suitability Score: **{top_choice['Suitability_Score']}/100**)")
        
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(f"**♻️ Waste-to-Value Output:** `{top_choice['Value_Product']}`")
            st.markdown(f"**🔬 Scientific Basis (PubChem + Process Data):** {top_choice['Reason']}")
            if purity < top_choice['Min_Purity']:
                st.warning(f"⚠️ Note: Current purity ({purity}%) is below optimal threshold ({top_choice['Min_Purity']}%). Pre-concentration advised.")
        with c2:
            st.metric("Recovery Efficiency", f"{top_choice['Efficiency_%']}%")

        st.markdown("### 📊 Separation & Recovery Method Comparison")
        display_cols = ["Method", "Suitability_Score", "Efficiency_%", "Energy_kWh_per_L", "Cost_USD_per_L", "CO2_Saved_kg_per_L", "Value_Product"]
        st.dataframe(ranked_df[display_cols], use_container_width=True)

        st.divider()

        # STEP 3: Interactive Plotly Graphs
        st.subheader("3️⃣ Cost, Energy & Environmental Impact Analysis")
        g1, g2 = st.columns(2)
        with g1:
            fig_cost_energy = px.bar(
                ranked_df,
                x="Method",
                y=["Batch_Cost_USD", "Batch_Energy_kWh"],
                barmode="group",
                title=f"Estimated Cost ($) & Energy (kWh) for {quantity_ml} ml",
                labels={"value": "Amount", "variable": "Metric"}
            )
            st.plotly_chart(fig_cost_energy, use_container_width=True)

        with g2:
            fig_env = px.bar(
                ranked_df,
                x="Method",
                y="Batch_CO2_Saved_kg",
                color="Suitability_Score",
                title=f"CO2 Emissions Saved (kg CO2e) for {quantity_ml} ml",
                color_continuous_scale="Greens"
            )
            st.plotly_chart(fig_env, use_container_width=True)

        st.divider()

        # STEP 4: Batch Environmental Impact & Report Export
        st.subheader("4️⃣ Batch Environmental Impact & Report Export")
        m1, m2, m3 = st.columns(3)
        m1.metric("Estimated Batch Cost", f"${top_choice['Batch_Cost_USD']}")
        m2.metric("Energy Consumption", f"{top_choice['Batch_Energy_kWh']} kWh")
        m3.metric("Net CO2 Saved", f"{top_choice['Batch_CO2_Saved_kg']} kg CO2e")

        pdf_bytes = create_pdf_report(user_inputs, top_choice, chem_props)
        st.download_button(
            label="📄 Download Automatic PDF Report",
            data=pdf_bytes,
            file_name=f"CHEM_CYCLE_Report_{target_chem}.pdf",
            mime="application/pdf"
        )
else:
    st.info("👈 Select a **Waste Type** and its **Target Chemical** in the left sidebar, then click **'Fetch PubChem & Recommend Recovery'**.")
