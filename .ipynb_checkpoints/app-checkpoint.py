# importing the libraries
import streamlit as st
import pickle as pkl
import pandas as pd

# wide layout
st.set_page_config(layout="wide")
st.title("IPL Win Predictor")

# Load pickles
teams    = pkl.load(open('team.pkl',  'rb'))
cities   = pkl.load(open('city.pkl',  'rb'))
model2   = pkl.load(open('model.pkl', 'rb'))          # 2nd innings model
model1   = pkl.load(open('model_inning1.pkl', 'rb'))  # 1st innings model

# Head-to-head win rate
match_df = pd.read_csv('Data/matches.csv')
h2h = match_df.groupby(['team1', 'team2']).apply(
    lambda x: (x['winner'] == x['team1']).sum() / len(x)
).reset_index(name='h2h_win_rate')

# ── Innings selector ──────────────────────────────────────────
innings = st.radio("Select Innings", ["1st Innings", "2nd Innings"], horizontal=True)
st.divider()

# ── Team & City selectors ─────────────────────────────────────
col1, col2, col3 = st.columns(3)
with col1:
    batting_team = st.selectbox('Select the batting team', sorted(teams))
with col2:
    bowling_options = [t for t in sorted(teams) if t != batting_team]
    bowling_team = st.selectbox('Select the bowling team', bowling_options)
with col3:
    selected_city = st.selectbox('Select the host city', sorted(cities))

# ── Inputs based on innings ───────────────────────────────────
if innings == "2nd Innings":
    target = st.number_input('Target Score', min_value=1, max_value=720, step=1)

col4, col5, col6 = st.columns(3)
with col4:
    score = st.number_input('Current Score', min_value=0, max_value=720, step=1)
with col5:
    overs = st.number_input('Overs Done', min_value=1, max_value=20, step=1)
with col6:
    wickets = st.number_input('Wickets Fell', min_value=0, max_value=10, step=1)

# ── Predict ───────────────────────────────────────────────────
if st.button('Predict Probabilities'):

    balls_done      = overs * 6
    remaining_balls = 120 - balls_done
    wickets_remaining = 10 - wickets
    crr = (score * 6) / balls_done if balls_done > 0 else 0.0

    # h2h lookup
    h2h_row = h2h[(h2h['team1'] == batting_team) & (h2h['team2'] == bowling_team)]
    h2h_win_rate = float(h2h_row['h2h_win_rate'].values[0]) if not h2h_row.empty else 0.5

    if innings == "1st Innings":
        projected_score = crr * 20
        wickets_pressure = wickets_remaining / (remaining_balls + 1)
        scoring_pressure = score / (120 - remaining_balls + 1)

        input_df = pd.DataFrame({
            'batting_team'     : [batting_team],
            'bowling_team'     : [bowling_team],
            'city'             : [selected_city],
            'Score'            : [score],
            'Wickets'          : [wickets_remaining],
            'Remaining Balls'  : [remaining_balls],
            'crr'              : [crr],
            'projected_score'  : [projected_score],
            'wicket_pressure'  : [wickets_pressure],
            'scoring_pressure' : [scoring_pressure],
            'h2h_win_rate'     : [h2h_win_rate]
        })

        result = model1.predict_proba(input_df)

    else:  # 2nd Innings
        if score >= target:
            st.error("Current score cannot be equal to or greater than the target.")
            st.stop()

        runs_left = target - score
        rrr = (runs_left * 6) / remaining_balls if remaining_balls > 0 else 0.0

        input_df = pd.DataFrame({
            'batting_team'    : [batting_team],
            'bowling_team'    : [bowling_team],
            'city'            : [selected_city],
            'Score'           : [score],
            'Wickets'         : [wickets_remaining],
            'Remaining Balls' : [remaining_balls],
            'target_left'     : [runs_left],
            'crr'             : [crr],
            'rrr'             : [rrr],
            'h2h_win_rate'    : [h2h_win_rate]
        })

        result = model2.predict_proba(input_df)

    win  = result[0][1]
    loss = result[0][0]

    st.subheader("Win Probability")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric(label=batting_team, value=f"{round(win * 100)}%")
    with col_b:
        st.metric(label=bowling_team, value=f"{round(loss * 100)}%")