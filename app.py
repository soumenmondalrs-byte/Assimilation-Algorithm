import streamlit as st
import pandas as pd
import numpy as np
import re
import time
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# ১. পেজ কনফিগারেশন ও স্টাইলিং
# ---------------------------------------------------------
st.set_page_config(
    page_title="SmartLib: Cognitive-Aware Digital Library",
    page_icon="📚",
    layout="wide"
)

# ---------------------------------------------------------
# ২. নমুনা ডিজিটাল লাইব্রেরি ডেটাসেট (বিল্ট-ইন + CSV সাপোর্ট)
# ---------------------------------------------------------
@st.cache_data
def load_sample_corpus():
    data = [
        {
            "doc_id": "DL_001",
            "title": "Introduction to Artificial Intelligence in Modern Libraries",
            "authors": "R. K. Das, S. M. Islam",
            "keywords": "artificial intelligence, digital library, automation, cataloging, beginners",
            "abstract": "This introductory paper explains how artificial intelligence (AI) helps libraries automate cataloging, manage digital collections, and assist patrons with basic reference queries using simple chatbots.",
            "complexity": 1,
            "beginner_summary": "এই পেপারটি সহজ ভাষায় ব্যাখ্যা করে যে কীভাবে কৃত্রিম বুদ্ধিমত্তা (AI) লাইব্রেরির বই সাজানো, ডিজিটাল সংগ্রহ পরিচালনা এবং পাঠকদের সাধারণ প্রশ্নের উত্তর দিতে সাহায্য করে।",
            "methodology": "Descriptive survey and qualitative case analysis of 15 university libraries adopting basic AI tools.",
            "key_findings": "AI chatbots reduced routine reference workload by 40% and improved catalog search accuracy for undergraduate students."
        },
        {
            "doc_id": "DL_002",
            "title": "User Modelling and Personalized Information Retrieval: A Conceptual Framework",
            "authors": "N. J. Belkin, P. Ingwersen",
            "keywords": "user modelling, personalization, information retrieval, cognitive state, ASK model",
            "abstract": "Information retrieval systems often fail because they ignore the user's Anomalous State of Knowledge (ASK). This study proposes a user modelling framework incorporating domain expertise and search history to re-rank retrieved documents.",
            "complexity": 2,
            "beginner_summary": "সাধারণ সার্চ ইঞ্জিন ব্যবহারকারীর জ্ঞানের স্তর বোঝে না। এই গবেষণায় এমন একটি মডেল প্রস্তাব করা হয়েছে যা পাঠকের পূর্বজ্ঞান ও সার্চ ইতিহাস বিশ্লেষণ করে উপযুক্ত নথি সামনে নিয়ে আসে।",
            "methodology": "Mixed-methods experimental study with 60 postgraduate students comparing standard keyword search against profile-aware retrieval.",
            "key_findings": "Incorporating user knowledge level into ranking improved information comprehension scores by 28%."
        },
        {
            "doc_id": "DL_003",
            "title": "Optimizing Information Assimilation via Cognitive Load Reduction in Digital Libraries",
            "authors": "G. Maity, A. Chatterjee",
            "keywords": "information assimilation, cognitive load theory, digital library, adaptive summarization",
            "abstract": "Retrieval alone does not guarantee knowledge acquisition. Grounded in Sweller's Cognitive Load Theory, this research evaluates multi-granular summarization and semantic concept mapping to optimize information assimilation in academic digital libraries.",
            "complexity": 2,
            "beginner_summary": "শুধু তথ্য খুঁজে পাওয়াই যথেষ্ট নয়, তা বুঝতে পারাও জরুরি। এই গবেষণায় দেখানো হয়েছে যে ধাপে ধাপে সারসংক্ষেপ ও কনসেপ্ট ম্যাপ ব্যবহার করলে পাঠকের মস্তিষ্কের ওপর চাপ কমে এবং তথ্য আত্মীকরণ সহজ হয়।",
            "methodology": "Controlled pre-test and post-test experiment measuring understanding, retention, and application across two user cohorts.",
            "key_findings": "Adaptive summarization reduced extraneous cognitive load and increased 7-day knowledge retention by 34%."
        },
        {
            "doc_id": "DL_004",
            "title": "Neural Semantic Re-Ranking Using Transformer Embeddings and Bayesian User Profiles",
            "authors": "S. Ghodratnama, M. Zakershahrak",
            "keywords": "transformer embeddings, BERT, bayesian user model, semantic re-ranking, neural IR",
            "abstract": "We formulate a probabilistic latent-variable user model coupled with dense bi-encoder Sentence-BERT representations. Document re-ranking is optimized via gradient-boosted pairwise loss constrained by Kullback-Leibler divergence between user cognitive priors and lexical perplexity.",
            "complexity": 3,
            "beginner_summary": "এটি একটি উচ্চস্তরের প্রযুক্তিগত গবেষণা, যেখানে ডিপ লার্নিং (BERT) এবং গাণিতিক সম্ভাব্যতা মডেল ব্যবহার করে পাঠকের বোধগম্যতা অনুযায়ী সার্চ রেজাল্ট পুনর্বিন্যাস করা হয়েছে।",
            "methodology": "Empirical evaluation on TREC and OpenAlex corpora using NDCG@10, MRR, and lexical perplexity alignment metrics.",
            "key_findings": "The cognitive-constrained neural re-ranker outperformed BM25 baselines by 19.4% in NDCG@10 while maintaining readability alignment."
        },
        {
            "doc_id": "DL_005",
            "title": "Semantic Ontology and Knowledge Graphs for Indigenous and Multilingual Archives",
            "authors": "S. Murmu, B. K. Tudu",
            "keywords": "knowledge graph, ontology, multilingual IR, digital archive, metadata",
            "abstract": "This paper presents an RDF/OWL ontological architecture for connecting multilingual metadata records in academic digital repositories, enabling visual exploration of conceptual relationships across regional collections.",
            "complexity": 3,
            "beginner_summary": "এই গবেষণায় বহুভাষিক ডিজিটাল আর্কাইভের তথ্যগুলোকে একটি ভিজ্যুয়াল নেটওয়ার্ক বা নলেজ গ্রাফের মাধ্যমে যুক্ত করার পদ্ধতি দেখানো হয়েছে, যাতে পাঠক এক বিষয়ের সাথে অন্য বিষয়ের সম্পর্ক সহজে বুঝতে পারেন।",
            "methodology": "Ontology engineering using Protégé, MARC21-to-RDF crosswalk mapping, and graph traversal latency benchmarking.",
            "key_findings": "Graph-based discovery increased cross-disciplinary document exploration by 45% among doctoral researchers."
        },
        {
            "doc_id": "DL_006",
            "title": "Evaluating Information Retrieval Systems: From Precision-Recall to Assimilation Metrics",
            "authors": "T. Saracevic, C. C. Kuhlthau",
            "keywords": "IR evaluation, precision, recall, information search process, assimilation metrics",
            "abstract": "Traditional evaluation metrics such as Precision and Recall measure system output rather than human cognitive gain. We introduce a four-dimensional evaluation rubric: Understanding, Retention, Application, and User Satisfaction.",
            "complexity": 1,
            "beginner_summary": "প্রচলিত সার্চ সিস্টেম শুধু কতগুলো ফলাফল মিলল তা মাপে। কিন্তু এই প্রবন্ধে পাঠক তথ্যটি কতটা বুঝলেন, মনে রাখলেন এবং কাজে লাগাতে পারলেন—তা মাপার নতুন পদ্ধতি আলোচনা করা হয়েছে।",
            "methodology": "Theoretical synthesis and longitudinal user study across academic library portals.",
            "key_findings": "High Precision scores do not always correlate with high user comprehension when document complexity is mismatched."
        }
    ]
    return pd.DataFrame(data)

# ---------------------------------------------------------
# ৩. কন্টেক্সচুয়াল কনসেপ্ট গ্লসারি অভিধান (Ontology Dictionary)
# ---------------------------------------------------------
CONCEPT_GLOSSARY = {
    "Anomalous State of Knowledge (ASK)": "ব্যবহারকারীর মনে কোনো বিষয়ে তথ্যের অভাব বা অস্পষ্টতা, যার কারণে তিনি সার্চ ইঞ্জিনে তথ্য খোঁজেন।",
    "Cognitive Load Theory": "জন সোয়েলারের তত্ত্ব—মানুষের মস্তিষ্ক একসাথে সীমিত পরিমাণ তথ্য প্রক্রিয়াকরণ করতে পারে; অতিরিক্ত জটিল তথ্য শেখার গতি কমিয়ে দেয়।",
    "Information Assimilation": "তথ্য আত্মীকরণ—নতুন পাওয়া তথ্যকে বুঝে নিজের পূর্বজ্ঞানের সাথে যুক্ত করা এবং বাস্তব ক্ষেত্রে প্রয়োগ করার ক্ষমতা।",
    "Sentence-BERT": "একটি আধুনিক AI ভাষা মডেল যা বাক্যের অর্থগত মিল (Semantic Similarity) গাণিতিক ভেক্টরের মাধ্যমে পরিমাপ করে।",
    "Kullback-Leibler divergence": "দুটি সম্ভাব্যতা বিন্যাসের (Probability Distributions) মধ্যে পার্থক্য পরিমাপ করার একটি গাণিতিক পদ্ধতি।",
    "RDF/OWL": "ওয়েব বা ডিজিটাল লাইব্রেরিতে তথ্যের পারস্পরিক সম্পর্ক ও অর্থ প্রকাশ করার আন্তর্জাতিক মানদণ্ড (Semantic Web standards)।",
    "Precision and Recall": "তথ্য পুনরুদ্ধার ব্যবস্থার প্রচলিত দুটি পরিমাপক—সঠিক ফলাফলের অনুপাত (Precision) এবং মোট প্রাসঙ্গিক ফলাফল খুঁজে পাওয়ার হার (Recall)।"
}

# ---------------------------------------------------------
# ৪. অ্যালগরিদম: Cognitive-Aware Hybrid Retrieval & Re-ranking
# ---------------------------------------------------------
def compute_cognitive_ranking(df, query, k_u, interest_history, alpha, beta, gamma, mode="Proposed"):
    corpus_texts = (df["title"] + " " + df["keywords"] + " " + df["abstract"]).tolist()
    
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    
    # ১. Semantic/Query Relevance Score (S_rel)
    if query.strip():
        q_vec = vectorizer.transform([query])
        s_rel = cosine_similarity(q_vec, tfidf_matrix).flatten()
    else:
        s_rel = np.ones(len(df)) * 0.5

    # যদি Mode A (Baseline) হয়, তবে শুধু Query Relevance অনুযায়ী র‍্যাঙ্ক হবে
    if mode == "Baseline":
        results = df.copy()
        results["S_rel"] = np.round(s_rel, 3)
        results["Sim_Iu"] = 0.0
        results["Cog_Penalty"] = 0.0
        results["Final_Score"] = results["S_rel"]
        return results.sort_values(by="Final_Score", ascending=False)

    # ২. User Interest Vector Similarity: Sim(I_u, D_i)
    if interest_history:
        interest_text = " ".join(interest_history)
        i_vec = vectorizer.transform([interest_text])
        sim_iu = cosine_similarity(i_vec, tfidf_matrix).flatten()
    else:
        sim_iu = np.zeros(len(df))

    # ৩. Cognitive Complexity Mismatch Penalty: |K_u - C_d| (Normalized 0 to 1)
    c_d = df["complexity"].values
    cog_diff = np.abs(k_u - c_d) / 2.0  # সর্বোচ্চ পার্থক্য ২ হতে পারে (|3 - 1| = 2)

    # ৪. Final Score Formula: α * S_rel + β * Sim(I_u, D_i) - γ * |K_u - C_d|
    final_scores = (alpha * s_rel) + (beta * sim_iu) - (gamma * cog_diff)

    results = df.copy()
    results["S_rel"] = np.round(s_rel, 3)
    results["Sim_Iu"] = np.round(sim_iu, 3)
    results["Cog_Penalty"] = np.round(cog_diff, 3)
    results["Final_Score"] = np.round(final_scores, 3)
    
    return results.sort_values(by="Final_Score", ascending=False)

# ---------------------------------------------------------
# ৫. ভিজ্যুয়াল নলেজ গ্রাফ ফাংশন
# ---------------------------------------------------------
def render_knowledge_graph(results_df, query):
    G = nx.Graph()
    center_node = f"Query:\n{query[:20]}" if query.strip() else "Digital Library\nCorpus"
    G.add_node(center_node, node_type="query")

    top_docs = results_df.head(5)
    for _, row in top_docs.iterrows():
        doc_label = f"{row['doc_id']}\n(Level {row['complexity']})"
        G.add_node(doc_label, node_type="doc")
        G.add_edge(center_node, doc_label, weight=max(row["Final_Score"], 0.1))

        # মূল কী-ওয়ার্ডগুলো নোড হিসেবে যুক্ত করা
        kws = [k.strip() for k in str(row["keywords"]).split(",")[:2]]
        for kw in kws:
            G.add_node(kw, node_type="kw")
            G.add_edge(doc_label, kw, weight=0.5)

    fig, ax = plt.subplots(figsize=(7, 4))
    pos = nx.spring_layout(G, seed=42, k=0.8)
    
    node_colors = []
    for node in G.nodes():
        ntype = G.nodes[node].get("node_type")
        if ntype == "query":
            node_colors.append("#FF6B6B")
        elif ntype == "doc":
            node_colors.append("#4ECDC4")
        else:
            node_colors.append("#FFE66D")

    nx.draw(
        G, pos, with_labels=True, node_color=node_colors,
        node_size=1600, font_size=8, font_weight="bold",
        edge_color="#CCCCCC", ax=ax
    )
    ax.set_title("Visual Knowledge Graph (Top Retrieved Documents & Concepts)", fontsize=10)
    st.pyplot(fig)

# ---------------------------------------------------------
# ৬. সেশন স্টেট ইনিশিয়ালাইজেশন (গবেষণার লগ সংরক্ষণের জন্য)
# ---------------------------------------------------------
if "reading_history" not in st.session_state:
    st.session_state.reading_history = []
if "experiment_logs" not in st.session_state:
    st.session_state.experiment_logs = []

# ---------------------------------------------------------
# ৭. সাইডবার: Admin Control (A/B Mode) ও User Profile (U)
# ---------------------------------------------------------
st.sidebar.title("⚙️ Research & User Control")

# A/B Testing Mode Toggle
system_mode = st.sidebar.radio(
    "🔬 Experiment Mode (A/B Testing):",
    options=["Mode B: Proposed System (Cognitive-Aware)", "Mode A: Baseline System (Traditional IR)"],
    index=0
)
is_proposed = "Mode B" in system_mode

st.sidebar.markdown("---")

# User Profile Vector U = {K_u, I_u, P_u}
st.sidebar.subheader("👤 User Profile Modeling (U)")
participant_id = st.sidebar.text_input("Participant ID:", value="P_01")

knowledge_map = {
    "1 - Beginner (স্নাতক / নবীন)": 1,
    "2 - Intermediate (স্নাতকোত্তর / মধ্যম)": 2,
    "3 - Expert (গবেষক / বিশেষজ্ঞ)": 3
}
selected_k_label = st.sidebar.selectbox("Knowledge Level (K_u):", list(knowledge_map.keys()), index=0)
k_u = knowledge_map[selected_k_label]

p_u = st.sidebar.selectbox(
    "Preferred Granularity (P_u):",
    ["Beginner Summary (সহজ সারাংশ)", "Methodology Focus (গবেষণা পদ্ধতি)", "Key Findings (মূল ফলাফল)"]
)

# অ্যালগরিদম ওয়েট প্যারামিটার (শুধুমাত্র Mode B-তে সক্রিয়)
if is_proposed:
    with st.sidebar.expander("🎛️ Algorithm Weights (α, β, γ)", expanded=False):
        alpha = st.slider("α (Query Relevance Weight)", 0.0, 1.0, 0.5, 0.05)
        beta = st.slider("β (User Interest History Weight)", 0.0, 1.0, 0.2, 0.05)
        gamma = st.slider("γ (Cognitive Mismatch Penalty)", 0.0, 1.0, 0.3, 0.05)
else:
    alpha, beta, gamma = 1.0, 0.0, 0.0

# নিজস্ব CSV ডেটাসেট আপলোড করার অপশন
st.sidebar.markdown("---")
uploaded_file = st.sidebar.file_uploader("📂 Upload Custom Dataset (CSV)", type=["csv"])
if uploaded_file is not None:
    df_corpus = pd.read_csv(uploaded_file)
else:
    df_corpus = load_sample_corpus()

# ---------------------------------------------------------
# ৮. মূল ইন্টারফেস: সার্চ ও অ্যাসিমিলেশন পোর্টাল
# ---------------------------------------------------------
st.title("📚 SmartLib: Cognitive-Aware Digital Library Prototype")
st.caption("Integrating User Modelling and Personalization to Optimize Information Assimilation in IR Systems")

if is_proposed:
    st.success(f"**Active Mode:** Mode B (Experimental) | **User Knowledge Level ($K_u$):** {k_u} | **Interest History Items:** {len(st.session_state.reading_history)}")
else:
    st.warning("**Active Mode:** Mode A (Control / Baseline) — Personalization & Assimilation Aids are Disabled.")

# সার্চ বার
col_q, col_btn = st.columns([4, 1])
with col_q:
    search_query = st.text_input(
        "🔍 Search Digital Library Corpus:",
        placeholder="e.g., information assimilation, user modelling, artificial intelligence..."
    )
with col_btn:
    st.write("")
    st.write("")
    search_clicked = st.button("Search", use_container_width=True)

# র‍্যাঙ্কিং গণনা
mode_key = "Proposed" if is_proposed else "Baseline"
ranked_df = compute_cognitive_ranking(
    df_corpus, search_query, k_u, st.session_state.reading_history, alpha, beta, gamma, mode=mode_key
)

# ফলাফল প্রদর্শন
st.subheader(f"📄 Retrieved Documents ({len(ranked_df)} results)")

for idx, row in ranked_df.iterrows():
    complexity_badges = {1: "🟢 Level 1: Beginner", 2: "🟡 Level 2: Intermediate", 3: "🔴 Level 3: Expert"}
    c_badge = complexity_badges.get(row["complexity"], f"Level {row['complexity']}")
    
    with st.container(border=True):
        top_c1, top_c2 = st.columns([3, 1])
        with top_c1:
            st.markdown(f"### {row['title']}")
            st.markdown(f"**Authors:** {row['authors']} | **Doc ID:** `{row['doc_id']}` | **Complexity ($C_d$):** {c_badge}")
        with top_c2:
            if is_proposed:
                st.metric("Final Cognitive Score", f"{row['Final_Score']:.3f}")
                st.caption(f"Rel: {row['S_rel']} | Hist: {row['Sim_Iu']} | Penalty: -{row['Cog_Penalty']}")
            else:
                st.metric("Baseline Relevance", f"{row['S_rel']:.3f}")

        st.write(row["abstract"])

        # Mode B-তে তথ্য আত্মীকরণ (Assimilation) ফিচারগুলো দেখানো হবে
        if is_proposed:
            # ১. Contextual Concept Glossary সনাক্তকরণ
            matched_terms = [term for term in CONCEPT_GLOSSARY if term.lower() in (row["title"] + " " + row["abstract"]).lower()]
            if matched_terms:
                with st.expander("💡 Contextual Concept Glossary (কঠিন পরিভাষার সহজ অর্থ)"):
                    for term in matched_terms:
                        st.markdown(f"- **{term}:** {CONCEPT_GLOSSARY[term]}")

            # ২. Adaptive Multi-Level Summarization বাটন/ট্যাব
            tab1, tab2, tab3 = st.tabs(["📘 Beginner Summary", "🔬 Methodology Focus", "🎯 Key Findings"])
            with tab1:
                st.info(row.get("beginner_summary", "Summary not available."))
            with tab2:
                st.write(row.get("methodology", "Methodology not available."))
            with tab3:
                st.success(row.get("key_findings", "Key findings not available."))

        # পাঠকের আগ্রহ (Implicit Profile I_u) আপডেট করার বাটন
        if st.button(f"📖 Mark as Read & Update Interest Profile ({row['doc_id']})", key=f"read_{row['doc_id']}"):
            st.session_state.reading_history.append(f"{row['title']} {row['keywords']}")
            st.toast(f"'{row['doc_id']}' আপনার Interest Vector ($I_u$)-এ যুক্ত হয়েছে!")
            st.rerun()

# ---------------------------------------------------------
# ৯. Visual Knowledge Graph (শুধুমাত্র Mode B-তে)
# ---------------------------------------------------------
if is_proposed:
    st.markdown("---")
    st.subheader("🕸️ Visual Knowledge Graph (Big Picture Exploration)")
    render_knowledge_graph(ranked_df, search_query)

# ---------------------------------------------------------
# ১০. গবেষণা মূল্যায়ন ফর্ম ও ডেটা এক্সপোর্ট (For PhD Data Collection)
# ---------------------------------------------------------
st.markdown("---")
st.subheader("📊 Researcher Evaluation & Assimilation Logging")

with st.form("assimilation_eval_form"):
    st.write("ব্যবহারকারীর তথ্য আত্মীকরণ (Information Assimilation) স্কোর রেকর্ড করুন:")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        understanding = st.slider("1. Understanding (বোধগম্যতা)", 1, 5, 4)
    with c2:
        retention = st.slider("2. Retention (মনে রাখার ক্ষমতা)", 1, 5, 4)
    with c3:
        application = st.slider("3. Application (প্রয়োগযোগ্যতা)", 1, 5, 3)
    with c4:
        satisfaction = st.slider("4. Satisfaction (সন্তুষ্টি)", 1, 5, 4)

    submitted = st.form_submit_button("💾 Save Participant Log")
    if submitted:
        assimilation_avg = round((understanding + retention + application + satisfaction) / 4.0, 2)
        log_entry = {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Participant_ID": participant_id,
            "System_Mode": "Mode_B_Proposed" if is_proposed else "Mode_A_Baseline",
            "User_Knowledge_Ku": k_u,
            "Preferred_Granularity": p_u,
            "Search_Query": search_query,
            "Understanding": understanding,
            "Retention": retention,
            "Application": application,
            "Satisfaction": satisfaction,
            "Assimilation_Index": assimilation_avg
        }
        st.session_state.experiment_logs.append(log_entry)
        st.success(f"লগ সংরক্ষিত হয়েছে! Assimilation Index = {assimilation_avg}/5.0")

if st.session_state.experiment_logs:
    log_df = pd.DataFrame(st.session_state.experiment_logs)
    st.dataframe(log_df, use_container_width=True)
    csv_data = log_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ Download PhD Experiment Logs (CSV)",
        data=csv_data,
        file_name="smartlib_assimilation_experiment_logs.csv",
        mime="text/csv"
    )
