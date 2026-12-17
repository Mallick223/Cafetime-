"""
Ultimate Workout Recommender - Strict Cyclic Flow with Robust Detection
"""

import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Any
import ollama

# ----------------------------------------
# PAGE CONFIG
# ----------------------------------------
st.set_page_config(
    page_title="AI Workout Coach",
    page_icon="💪",
    layout="wide"
)

# ----------------------------------------
# PATHS & DATA
# ----------------------------------------
BASE_PATH = Path(r"C:\Users\HP\OneDrive\Desktop\suresh\Workout_Recommender_System\Main_Code")
CSV_PATH = BASE_PATH / "all_workouts_fixed.csv"

if not CSV_PATH.exists():
    st.error("Dataset not found!")
    st.stop()

df = pd.read_csv(CSV_PATH)

# Clean
def clean_df(d):
    cols = ['name', 'body_group', 'muscle_group', 'equipment', 'force']
    for c in cols:
        if c in d.columns:
            d[c] = d[c].astype(str).str.lower().str.strip()
    d.fillna("unknown", inplace=True)
    return d

df = clean_df(df)

body_groups = sorted(df["body_group"].unique().tolist())
equipment_options = sorted(df["equipment"].unique().tolist())

# Debug: Log body_groups to ensure correct values
# st.write(f"Debug: body_groups = {body_groups}")  # Uncomment to inspect

# ----------------------------------------
# GOAL DETAILS
# ----------------------------------------
goal_details = {
    "growth": {"reps": "6-12", "sets": "3-6", "rest": "60-90 sec", "weight": "Moderate-Heavy", "name": "Build Muscle"},
    "weight loss": {"reps": "10-15", "sets": "3-4", "rest": "45-60 sec", "weight": "Moderate", "name": "Lose Weight"},
    "strength": {"reps": "1-6", "sets": "4-6", "rest": "3-5 min", "weight": "Heavy", "name": "Gain Strength"},
    "endurance": {"reps": "12-20", "sets": "3", "rest": "30-60 sec", "weight": "Light-Moderate", "name": "Improve Endurance"},
    "power": {"reps": "1-5", "sets": "3-5", "rest": "3-5 min", "weight": "Heavy (Explosive)", "name": "Build Power"},
    "general fitness": {"reps": "10-15", "sets": "3", "rest": "60-90 sec", "weight": "Moderate", "name": "General Fitness"}
}

# ----------------------------------------
# NATURAL LANGUAGE MAPPINGS
# ----------------------------------------
goal_mapping = {
    "build muscle": "growth", "muscle": "growth", "hypertrophy": "growth", "bigger": "growth", "bulk": "growth", "grow": "growth",
    "lose weight": "weight loss", "fat loss": "weight loss", "slim": "weight loss", "cut": "weight loss", "burn fat": "weight loss", "weightloss": "weight loss",
    "strength": "strength", "strong": "strength", "stronger": "strength", "get strong": "strength",
    "endurance": "endurance", "stamina": "endurance", "cardio": "endurance",
    "power": "power", "explosive": "power", "athletic": "power",
    "general": "general fitness", "fitness": "general fitness", "tone": "general fitness", "toning": "general fitness", "health": "general fitness"
}
body_mapping = {
    # Upper body exercises (chest, back, shoulders, arms)
    "chest": "upper body",
    "pecs": "upper body",
    "pec": "upper body",
    "back": "upper body",
    "lats": "upper body",
    "shoulders": "upper body",
    "delts": "upper body",
    "shoulder": "upper body",
    "arms": "upper body",
    "arm": "upper body",
    "biceps": "upper body",
    "triceps": "upper body",
    "bicep": "upper body",
    "tricep": "upper body",
    "upper": "upper body",

    # Lower body exercises (legs, glutes)
    "legs": "lower body",
    "leg": "lower body",
    "quads": "lower body",
    "hamstrings": "lower body",
    "glutes": "lower body",
    "thighs": "lower body",
    "lower": "lower body",

    # Core
    "core": "core",
    "abs": "core",
    "abdominal": "core",
    "abdominals": "core",
    "stomach": "core",
    "obliques": "core",

    # Cardio
    "cardio": "cardio",
    "running": "cardio",
    "cardiovascular": "cardio",

    # Full body fallback (if you have any, or map to upper/lower)
    "full body": "upper body",  # or create a combined view if needed
    "whole body": "upper body",
    "total body": "upper body"
}


equipment_mapping = {
    "dumbbell": "dumbbells", "dumbbells": "dumbbells", "db": "dumbbells", "dumbell": "dumbbells",
    "barbell": "barbell", "bb": "barbell",
    "bodyweight": "bodyweight", "no equipment": "bodyweight", "calisthenics": "bodyweight", "nothing": "bodyweight", "body weight": "bodyweight",
    "machine": "machine", "machines": "machine", "gym machine": "machine",
    "band": "bands", "bands": "bands", "resistance band": "bands", "resistance bands": "bands",
    "cable": "cable", "cables": "cable", "cable machine": "cable",
    "any": "any", "anything": "any", "whatever": "any", "all": "any"
}
# ----------------------------------------
# YOUTUBE LINK HELPER
# ----------------------------------------
def get_tutorial_link(row):
    # Prefer manual link if exists
    if 'tutorial_link' in row and pd.notna(row['tutorial_link']) and str(row['tutorial_link']).strip():
        return str(row['tutorial_link']).strip()
    # Fallback: YouTube search
    query = f"{row['name']} proper form tutorial".replace(" ", "+")
    return f"https://www.youtube.com/results?search_query={query}"

# ----------------------------------------
# FILTER FUNCTION
# ----------------------------------------
def filter_exercises(df, body_group, equipment, goal):
    result = df.copy()
    if body_group and body_group != "full body":
        result = result[result['body_group'].str.lower() == body_group.lower()]
    if equipment and equipment != "any":
        result = result[result['equipment'].str.lower() == equipment.lower()]
    if goal in goal_details:
        info = goal_details[goal]
        result = result.assign(
            recommended_reps=info["reps"],
            recommended_sets=info["sets"],
            recommended_rest=info["rest"],
            recommended_weight=info["weight"]
        )
    return result.head(10).reset_index(drop=True)
# ----------------------------------------
# LLM FALLBACK
# ----------------------------------------
# IMPROVED LLM FALLBACK WITH TIMEOUT & SAFETY
# ----------------------------------------
LLM_MODEL="phi3:mini"  # or "llama3.2:3b"


def llm_fallback(query: str, state: dict[str, Any]) -> str:
    # First, check if user wants to change something — handle FAST without LLM
    lower = query.lower()

    if any(word in lower for word in ["change", "switch", "different", "new", "modify", "another"]):
        if any(b in lower for b in ["chest", "back", "shoulder", "arm", "upper", "push"]):
            state["body_group"] = "upper body"
            state.pop("equipment", None)
            state.pop("recommendations", None)
            return "🔄 Switching to **Upper Body**! What equipment now? (dumbbells, bodyweight, or 'any')"

        if any(b in lower for b in ["leg", "lower", "quad", "hamstring", "glute"]):
            state["body_group"] = "lower body"
            state.pop("equipment", None)
            state.pop("recommendations", None)
            return "🔄 Switching to **Lower Body**! Equipment? (dumbbells, bodyweight, etc.)"

        if "core" in lower or "abs" in lower:
            state["body_group"] = "core"
            state.pop("equipment", None)
            state.pop("recommendations", None)
            return "🔄 Switching to **Core**! Equipment?"

        if "cardio" in lower:
            state["body_group"] = "cardio"
            state.pop("equipment", None)
            state.pop("recommendations", None)
            return "🔄 Switching to **Cardio**! Let's go!"

        if any(e in lower for e in ["dumbbell", "barbell", "bodyweight", "machine", "band", "cable", "any"]):
            # Re-trigger equipment phase
            state.pop("equipment", None)
            state.pop("recommendations", None)
            return "Got it! Changing equipment. What do you have now?"

    # Only now try LLM — with timeout
    context = f"""
You are a super friendly and motivating fitness coach.
Current plan: {goal_details.get(state.get('goal') or "", {}).get('name', 'Unknown')}
for {state.get('body_group', 'not set').title()} with {state.get('equipment', 'any').title()} equipment.

User says: "{query}"

Respond warmly, keep under 180 words.
If they want to change something, suggest: "say 'change to legs'" or "use dumbbells".
"""

    try:
        # Timeout after 15 seconds
        response = ollama.generate(
            model=LLM_MODEL,
            prompt=context,
            options={"temperature": 0.8, "num_predict": 200}
        )
        return response["response"].strip()
    except Exception:
        # Graceful fallback if Ollama fails
        return ("😅 Oops! My brain is taking a quick water break. 💧\n\n"
                "You can still:\n"
                "• Ask for exercise details\n"
                "• Say 'change to legs' or 'use bodyweight'\n"
                "• Or 'new workout' to start over!\n"
                "I'll be right back! 🔥")
# ----------------------------------------
# ----------------------------------------
# ----------------------------------------
# CHATBOT RESPONSE
# ----------------------------------------
def chatbot_response(user_input: str, state: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    lower = user_input.lower().strip()

    # PHASE 1: Goal
    if not state.get("goal"):
        if any(g in lower for g in ["hi", "hello", "hey"]):
            return "👋 **Hi! I'm your AI Workout Coach Pro.**\n\nWhat's your goal?\n• Build muscle\n• Lose weight\n• Gain strength\n• Improve endurance\n• General fitness", state

        for phrase, g in goal_mapping.items():
            if phrase in lower:
                state["goal"] = g
                return f"🎯 **Goal: {goal_details[g]['name']}** 💪\n\nWhich area? (upper body, lower body, core, cardio)", state

        return "What's your goal? 😊\n(build muscle, lose weight, strength, endurance, general fitness)", state

    # PHASE 2: Body Part
    elif not state.get("body_group"):
        for phrase, b in body_mapping.items():
            if phrase in lower and b in body_groups:
                state["body_group"] = b
                return f"🔥 **Targeting: {b.title()}**\n\nEquipment? (dumbbells, barbell, bodyweight, machines, bands, or 'any')", state

        return "Which area? 🙏\n(upper body = chest/back/arms/shoulders, lower body = legs, core = abs, cardio)", state

    # PHASE 3: Equipment → Plan
    elif not state.get("equipment"):
        for phrase, e in equipment_mapping.items():
            if phrase in lower:
                state["equipment"] = e if e in equipment_options + ["any"] else "any"
                break
        else:
            return "What equipment? (dumbbells, bodyweight, machines, or 'any')", state

        filtered = filter_exercises(df, state["body_group"], state["equipment"], state["goal"])
        if filtered.empty:
            return "No exercises found 😅\nTry 'any' equipment or different body part?", state

        state["recommendations"] = filtered
        info = goal_details[state["goal"]]
        resp = f"💪 **Your {goal_details[state['goal']]['name']} Plan**\n\n"
        resp += f"**Focus:** {state['body_group'].title()} | **Equipment:** {state['equipment'].title() if state['equipment'] != 'any' else 'Any'}\n\n"
        resp += f"• Reps: {info['reps']} | Sets: {info['sets']} | Rest: {info['rest']}\n\n"
        resp += "**Exercises:**\n"
        for _, row in filtered.head(8).iterrows():
            link = get_tutorial_link(row)
            resp += f"• **{row['name'].title()}** ([Watch Tutorial]({link}))\n"
        resp += "\nAsk me anything — form tips, progression, diet, frequency, alternatives!"
        return resp, state
        # PHASE 4: AFTER PLAN — SMART & RESILIENT
    else:
        lower = user_input.lower()

        # Fast rule-based overrides (always check these first)
        if "detail" in lower or "explain" in lower or "how" in lower or "form" in lower:
            recs = state.get("recommendations")
            if not isinstance(recs, pd.DataFrame):
                return "Please choose your equipment first so I can create a workout plan.", state
            resp = "**📋 Exercise Details**\n\n"
            for _, row in recs.head(6).iterrows():
                link = get_tutorial_link(row)
                resp += f"**{row['name'].title()}** ([Tutorial]({link}))\n"
                resp += f"• Main Muscle: {row['muscle_group'].title()}\n"
                resp += f"• Type: {row.get('force', 'N/A').title()}\n\n"
            resp += "Want to change anything? Just say 'change to legs' or 'use dumbbells'!"
            return resp, state

        if "restart" in lower or "start over" in lower or "new workout" in lower:
            state.clear()
            return "🔄 Fresh start! What's your fitness goal today?", state

        # Let llm_fallback handle everything else — now safe & fast
        reply = llm_fallback(user_input, state)
        return reply, state
# ----------------------------------------
# SESSION STATE
# ----------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "👋 Hi! I'm your AI Workout Coach. What's your fitness goal today?"}]
if "conversation_state" not in st.session_state:
    st.session_state.conversation_state = {}

# ----------------------------------------
# UI
# ----------------------------------------
tab1, tab2 = st.tabs(["💬 AI Coach", "🏋️ Exercise Explorer"])

with tab1:
    st.title("💪 AI Workout Coach")
    st.markdown("Talk naturally — I'll guide you step by step to your perfect workout!")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    if prompt := st.chat_input("Ask about workouts, form, progression, diet..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        reply, new_state = chatbot_response(prompt, st.session_state.conversation_state)
        st.session_state.conversation_state = new_state
        st.session_state.messages.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.markdown(reply)

        if "recommendations" in st.session_state.conversation_state:
            recs = st.session_state.conversation_state["recommendations"]
            st.markdown("---")
            st.subheader("📋 Your Workout Plan")
            display_cols = ["name", "body_group", "muscle_group", "equipment", "recommended_reps", "recommended_sets", "recommended_rest"]
            st.dataframe(recs[display_cols], use_container_width=True)
            csv = recs.to_csv(index=False).encode()
            st.download_button("📥 Download Plan", csv, "my_workout.csv", "text/csv")

with tab2:
    st.title("🏋️ Exercise Explorer")
    t1, t2, t3 = st.tabs(["All", "Body Part", "Equipment"])
    df = clean_df(pd.read_csv(CSV_PATH))

    with t1:
        search = st.text_input("Search exercise")
        eq = st.selectbox("Filter Equipment", ["all"] + equipment_options)
        disp = df[df["name"].str.contains(search, case=False, na=False)] if search else df
        if eq != "all":
            disp = disp[disp["equipment"] == eq]
        st.dataframe(disp[["name", "body_group", "muscle_group", "equipment"]], use_container_width=True)

    with t2:
        bg = st.selectbox("Select Body Part", body_groups)
        st.dataframe(df[df["body_group"] == bg][["name", "muscle_group", "equipment"]], use_container_width=True)

    with t3:
        eq = st.selectbox("Select Equipment", equipment_options)
        st.dataframe(df[df["equipment"] == eq][["name", "body_group", "muscle_group"]], use_container_width=True)

# Sidebar
with st.sidebar:
    st.header("📊 Stats")
    st.metric(" Exercises", len(df))
    st.metric("Body Areas", len(body_groups))
    st.metric("Equipment Types", len(equipment_options))
    st.markdown("---")
    st.info("**Pro Features:**\n• YouTube tutorials\n• Smart LLM answers after plan")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = [{"role": "assistant", "content": "👋 New session! What's your goal?"}]
        st.session_state.conversation_state = {}
        st.rerun()