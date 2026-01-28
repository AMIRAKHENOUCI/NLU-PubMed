import streamlit as st
import streamlit.components.v1 as components
import sys
import os
import pandas as pd
import nltk
import spacy
import graphviz 
from spacy import displacy


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from main import executer_analyse_complete
try:
   from language_model.lm_processor import calculate_sentence_probability
   from parsing.parser_logic import generate_parsing_tree
except ImportError:
   pass


try:
   nlp = spacy.load("en_core_web_sm")
except:
   st.error("Missing spaCy model. Please run: python -m spacy download en_core_web_sm")


st.set_page_config(page_title="NLU PubMed Console", layout="wide", page_icon="🏥")
st.title("🏥 NLU-PubMed Analyzer")
st.caption("Computational Linguistics Mini-Project: Statistical & Syntactic Analysis of Medical Abstracts")

DATA_PATH = "../backend/data/processed/abstracts.txt"


st.sidebar.header(" Control Panel")
st.sidebar.markdown("Click the button below to process the PubMed dataset.")
if st.sidebar.button(" Run Global Analysis"):
   with st.spinner('Analyzing dataset... Please wait.'):
       results = executer_analyse_complete(DATA_PATH)
       st.session_state['results'] = results
   st.sidebar.success("Analysis Completed!")


if 'results' in st.session_state:
   res = st.session_state['results']
   st.subheader("1. Global Statistics & Transition Matrices")
   
   col1, col2, col3 = st.columns(3)
   col1.metric("Total Tokens", f"{res['stats_globale']['total_mots']:,}")
   col2.metric("Unique Vocabulary", f"{res['stats_globale']['mots_uniques']:,}")
   st.info(f" Extracted Topics: {', '.join(res['topics_extraits'])}")

   tab_words, tab_pos, tab_ner = st.tabs([" Word Frequencies", " POS Matrix", " NER Matrix"])
   
   with tab_words:
       st.write("### Top 10 Most Frequent Words")
       df_words = pd.DataFrame(res['stats_globale']['frequence_mots'], columns=['Word', 'Frequency'])
       st.bar_chart(df_words.set_index('Word'))
   
   with tab_pos:
       st.write("### Part-of-Speech (POS) Transition Matrix")
       df_pos = pd.DataFrame(res['pos_matrices']['bigram']).fillna(0)
       st.dataframe(df_pos.style.format("{:.4f}"), height=300)

   with tab_ner:
       st.write("### Named Entity Recognition (NER) Transition Matrix")
       if res['ner_matrices']['bigram']:
           df_ner = pd.DataFrame(res['ner_matrices']['bigram']).fillna(0)
           st.dataframe(df_ner.style.format("{:.4f}"), height=300)
       else:
           st.warning("Not enough NER data to generate a transition matrix.")

st.markdown("---")


st.subheader("2. Morphosyntactic Analysis & Tagging")

input_mode = st.radio("Input Method:", ["Free Text", "Upload File (.txt)"])

user_input = ""
if input_mode == "Free Text":
   user_input = st.text_area("Enter a sentence or an abstract (max 500 words):", placeholder="e.g., Clinical study shows significant results in patients.")
else:
   uploaded_file = st.file_uploader("Choose a text file", type=["txt"])
   if uploaded_file:
       user_input = uploaded_file.read().decode("utf-8")

if user_input:
    doc = nlp(user_input)
    
    
    st.write("###  Syntactic Parsing Tree (Visual Representation)")
    
    
    sentences = nltk.sent_tokenize(user_input)
    
    if len(sentences) > 1:
        st.info(f"Detected {len(sentences)} sentences. Processing each individually...")

    
    for i, sent in enumerate(sentences):
    
        with st.expander(f"Sentence {i+1} Analysis", expanded=(i==0)):
            st.write(f"**Text:** {sent}")
            nltk_tree = generate_parsing_tree(sent)
            
            if nltk_tree and isinstance(nltk_tree, nltk.Tree):
                def tree_to_graphviz(tree):
                    dot = graphviz.Digraph(format='svg')
                    dot.attr(rankdir='TB') 
                    dot.attr('node', shape='box', style='filled', fillcolor='#F0F2F6', color='#A0C4FF', fontname='Arial', fontsize='12')
                    
                    def add_nodes(t, parent_id=None):
                        node_id = str(id(t))
                        label = t.label() if isinstance(t, nltk.Tree) else str(t)
                        dot.node(node_id, label)
                        if parent_id:
                            dot.edge(parent_id, node_id, color='#A0C4FF')
                        if isinstance(t, nltk.Tree):
                            for child in t:
                                add_nodes(child, node_id)
                    
                    add_nodes(tree)
                    return dot
                
                graph = tree_to_graphviz(nltk_tree)
                st.graphviz_chart(graph)
            else:
                st.error(f" Grammar Coverage Error for Sentence {i+1}")
                st.warning("The current CFG grammar cannot parse this specific sentence structure.")

    
    st.write("###  Bigram Sentence Probability Score")

    if 'results' in st.session_state:
        res = st.session_state['results']
        prob = calculate_sentence_probability(
            user_input,
            res['stats_globale']['word_freq_raw'],
            res['stats_globale']['bigram_freq_raw']
        )
        st.metric("Sentence Probability (P)", f"{prob:.4e}")
        st.caption("Score calculated using Bigram model with Laplace Smoothing.")
    else:
        st.info("Please run the 'Global Analysis' in the sidebar first to enable probability calculation.")

    
    st.markdown("---")
    st.write("###  Tag Extraction & Classification")

    c_pos, c_ner = st.columns(2)

    with c_pos:
        st.write("**Part-of-Speech (POS) Tagging:**")
        pos_data = [
            {
                "Token": t.text,
                "Tag": t.pos_,
                "Description": spacy.explain(t.pos_)
            }
            for t in doc
        ]
        st.table(pd.DataFrame(pos_data))

    with c_ner:
        st.write("**Named Entity Recognition (NER):**")
        if doc.ents:
            ner_data = [
                {
                    "Entity": ent.text,
                    "Label": ent.label_,
                    "Meaning": spacy.explain(ent.label_)
                }
                for ent in doc.ents
            ]
            st.table(pd.DataFrame(ner_data))
        else:
            st.info("No medical entities detected in the text.")
else:
    st.info("Waiting for input... Please enter text or upload a file to begin analysis.")