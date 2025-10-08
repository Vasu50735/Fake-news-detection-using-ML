import streamlit as st
from model import load_models, predict_fake_news, generate_summary
from report import generate_csv_report

# Page configuration
st.set_page_config(
    page_title="Fake News Detector for Students",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state for quiz
if 'quiz_started' not in st.session_state:
    st.session_state.quiz_started = False
    st.session_state.difficulty = None
    st.session_state.questions = []
    st.session_state.quiz_index = 0
    st.session_state.score = 0


def get_quiz_questions(difficulty):
    # Sample headlines for each difficulty (add 10 each)
    easy = [
        {"headline": "Scientists find mermaid fossils in Pacific Ocean", "answer": "FAKE"},
        {"headline": "New study finds coffee reduces heart disease risk", "answer": "REAL"},
        {"headline": "Annual hot dog eating contest breaks new record", "answer": "REAL"},
        {"headline": "City bans dogs for being too cute", "answer": "FAKE"},
        {"headline": "Researchers discover new flower species in urban park", "answer": "REAL"},
        {"headline": "Chocolate cures all types of cancer, scientists say", "answer": "FAKE"},
        {"headline": "Local library offers free yoga classes", "answer": "REAL"},
        {"headline": "Man builds submarine in backyard", "answer": "FAKE"},
        {"headline": "New recycling plant opens downtown", "answer": "REAL"},
        {"headline": "School replaces desks with yoga balls", "answer": "REAL"}
    ]
    medium = [
        {"headline": "AI chatbot passes university-level final exam", "answer": "REAL"},
        {"headline": "Government releases edible water bottles to reduce plastic", "answer": "FAKE"},
        {"headline": "Scientists map human brain in unprecedented detail", "answer": "REAL"},
        {"headline": "City council approves flying car lanes", "answer": "FAKE"},
        {"headline": "Breakthrough in quantum computing lowers error rates", "answer": "REAL"},
        {"headline": "Company unveils transparent smartphone screen", "answer": "FAKE"},
        {"headline": "Archaeologists find 3,000-year-old city under desert", "answer": "REAL"},
        {"headline": "Hospital replaces doctors with robots", "answer": "FAKE"},
        {"headline": "New material stronger than steel discovered", "answer": "REAL"},
        {"headline": "Scientists genetically engineer glow-in-the-dark human", "answer": "FAKE"}
    ]
    hard = [
        {"headline": "Quantum entanglement used to teleport human memories", "answer": "FAKE"},
        {"headline": "New antibiotic discovered in Antarctic ice cores", "answer": "REAL"},
        {"headline": "Researchers develop edible vaccine tablets", "answer": "REAL"},
        {"headline": "Scientists reverse aging in mice using nanobots", "answer": "FAKE"},
        {"headline": "Breakthrough in dark matter detection confirmed", "answer": "REAL"},
        {"headline": "Engineer builds perpetual motion machine", "answer": "FAKE"},
        {"headline": "First human trials of brain-computer interface succeed", "answer": "REAL"},
        {"headline": "Company invents fuel that powers cars forever", "answer": "FAKE"},
        {"headline": "Discovery of habitable exoplanet 20 light-years away", "answer": "REAL"},
        {"headline": "Time travel achieved in private lab", "answer": "FAKE"}
    ]
    return {"easy": easy, "medium": medium, "hard": hard}[difficulty]


def main():
    st.title("🔍 Fake News Detector for Students")
    st.markdown("### Analyze articles, assess credibility, and get trustworthy summaries")

    model, summarizer = load_models()
    tab1, tab2 = st.tabs(["📰 Article Analysis", "🎮 Fake News Quiz Game"])

    with tab1:
        st.header("Article Analysis")
        article_text = st.text_area(
            "Paste your news article here:", height=200
        )
        if st.button("🔍 Analyze Article"):
            if not article_text.strip(): st.warning("Enter an article.")
            else:
                with st.spinner("Analyzing..."):
                    label, confidence = predict_fake_news(model, article_text)
                    summary = generate_summary(summarizer, article_text)
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Prediction")
                    if label=="REAL": st.success(f"✅ REAL ({confidence:.2%})")
                    else: st.error(f"❌ FAKE ({confidence:.2%})")
                with col2:
                    st.subheader("Summary")
                    st.write(summary)
                csv_buf = generate_csv_report(article_text, label, confidence, summary)
                st.download_button("📄 Download CSV Report", data=csv_buf, file_name="analysis.csv")

    with tab2:
        st.header("🎮 Fake News Quiz Game")
        if not st.session_state.quiz_started:
            diff = st.radio("Select Difficulty:", ["Easy","Medium","Hard"]).lower()
            if st.button("Start Quiz"):
                st.session_state.difficulty=diff
                st.session_state.questions=get_quiz_questions(diff)
                st.session_state.quiz_started=True
        else:
            idx=st.session_state.quiz_index
            qs=st.session_state.questions
            if idx<len(qs):
                q=qs[idx]
                st.subheader(f"Q{idx+1} of {len(qs)}")
                st.write(q['headline'])
                if st.button("REAL"): 
                    if q['answer']=="REAL": st.session_state.score+=1
                    st.session_state.quiz_index+=1
                if st.button("FAKE"): 
                    if q['answer']=="FAKE": st.session_state.score+=1
                    st.session_state.quiz_index+=1
            else:
                sc=st.session_state.score; tot=len(qs)
                st.subheader("Quiz Complete!")
                st.write(f"Score: {sc}/{tot}")
                if sc==tot: st.balloons(); st.success("Perfect!")
                elif sc>=tot*0.7: st.success("Great job!")
                else: st.warning("Keep practicing!")
                if st.button("Play Again"):
                    for key in ['quiz_started','quiz_index','score']: st.session_state[key]=False if key=='quiz_started' else 0

if __name__=="__main__": main()