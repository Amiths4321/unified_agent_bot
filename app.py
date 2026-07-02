import streamlit as st
from agent_core import AnalyticalAgent
from eval_pipeline import RealTimeEvaluator

# App setup
st.set_page_config(page_title="Production Agent Portal", layout="wide")
st.title("🤖 Enterprise RAG Agent & Real-Time Eval System")
st.markdown("This portal links an autonomous **Agent routing chain**, a custom **HNSW Vector Store**, and an **Automated Evaluation Pipeline**.")
st.markdown("---")

# Initialize persistent session states
if "agent" not in st.session_state:
    st.session_state.agent = AnalyticalAgent()

# Layout view splits
col_input, col_diagnostics = st.columns([5, 4])

with col_input:
    st.subheader("💬 Chat Interface")
    user_query = st.text_input(
        "Ask a question:", 
        placeholder="e.g., How long does shipping take? or What does premium cost?"
    )
    
    if user_query:
        # Run through the Agent loop
        with st.spinner("Agent parsing path..."):
            result = st.session_state.agent.process_query(user_query)
            
        # Run real-time evaluation checks on the output
        faithfulness = RealTimeEvaluator.evaluate_faithfulness(result["context_used"], result["response"])
        relevance = RealTimeEvaluator.calculate_relevance(user_query, result["context_used"])
        
        # Display the response
        st.markdown("### **Response:**")
        st.info(result["response"])
        
        # Display metrics directly underneath the chat bubble
        st.markdown("### **System Status Check:**")
        metric_1, metric_2 = st.columns(2)
        metric_1.metric(
            label="🎯 Faithfulness Score", 
            value=f"{faithfulness * 100:.0f}%", 
            help="High scores indicate the response is perfectly grounded in the source text with no hallucinations."
        )
        metric_2.metric(
            label="🔍 Context Relevance", 
            value=f"{relevance * 100:.0f}%", 
            help="High scores indicate the retrieval engine successfully found highly accurate context matches."
        )

with col_diagnostics:
    st.subheader("🛠️ Agent Diagnostics & Logs")
    if user_query and 'result' in locals():
        st.markdown("**Autonomous Reasoning Trace:**")
        st.code(result["thought"], language="text")
        
        st.markdown("**Data Lineage Source:**")
        st.warning(f"Routed to: {result['source']}")
        
        st.markdown("**Raw Context Extracted from Vector Store:**")
        st.text_area(label="Context Block", value=result["context_used"], height=100, disabled=True)
    else:
        # Changed st.gray() to pass to fix the AttributeError
        pass
        st.info("Submit a question to view the agent's internal reasoning trace and real-time evaluation logs here.")