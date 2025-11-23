import streamlit as st
import joblib
import pandas as pd

# 1. Load the trained model
model = joblib.load('ethical_hiring_model.pkl')

# 2. App Title and Description
st.title("ElevateBank: Ethical Hiring Portal")
st.write("""
### AI Bias Mitigation System
This tool evaluates candidates based purely on **Skills and Experience**, 
ignoring Gender, College Tier, and Career Gaps to ensure fairness.
""")

# 3. Create Input Fields for the User
st.sidebar.header("Candidate Details")

# We collect Bias info just to show we are ignoring it!
gender = st.sidebar.selectbox("Gender (Ignored by Model)", ["Male", "Female", "Other"])
tier = st.sidebar.selectbox("College Tier (Ignored by Model)", ["Tier-1", "Tier-2", "Tier-3"])
gap = st.sidebar.number_input("Career Gap in Months (Ignored by Model)", 0, 24, 0)

st.sidebar.markdown("---")
st.sidebar.header("Merit Metrics (Used by Model)")
years_exp = st.sidebar.slider("Years of Experience", 0, 20, 5)
tech_score = st.sidebar.slider("Technical Score (0-100)", 0, 100, 70)
comm_score = st.sidebar.slider("Communication Score (0-100)", 0, 100, 70)

# 4. Prediction Logic
if st.button("Evaluate Candidate"):
    # Prepare the data for the model (Only the merit columns!)
    input_data = pd.DataFrame([[years_exp, tech_score, comm_score]], 
                              columns=['Years_Experience', 'Technical_Score', 'Communication_Score'])
    
    # Get Prediction
    prediction = model.predict(input_data)[0]
    
    # 5. Display Result with Explanation
    st.markdown("---")
    if prediction == 1:
        st.success("✅ **Recommendation: SELECT**")
        st.write("### Why?")
        st.write(f"The candidate demonstrates strong competency. "
                 f"Technical Score ({tech_score}) and Communication Score ({comm_score}) meet the benchmark.")
    else:
        st.error("❌ **Recommendation: REJECT**")
        st.write("### Why?")
        
        # Simple Explainability Logic
        reasons = []
        if tech_score < 60:
            reasons.append("Technical Score is below the required threshold of 60.")
        if comm_score < 60:
            reasons.append("Communication Score is below the required threshold of 60.")
        if years_exp < 1 and (tech_score + comm_score) < 150:
            reasons.append("Candidate lacks sufficient experience for the current skill level.")
            
        for reason in reasons:
            st.write(f"- {reason}")

    # 6. Show the 'Ethical Check' (The Case Study Deliverable)
    st.info("**Ethical Audit Log:**")
    st.write(f"Detected Demographics: {gender}, {tier}, {gap} months gap.")
    st.write("Status: **These factors were blocked from the decision process.**")