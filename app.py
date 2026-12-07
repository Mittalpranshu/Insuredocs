"""Basic web frontend for the agent.

Run it with:  streamlit run app.py

It is only a display layer: all the work is done by graph.run(), the same
function the CLI uses.
"""

import re

import streamlit as st
from google.genai import errors

from src import graph, llm

st.set_page_config(page_title="InsureDocs Agent")
st.title("InsureDocs Agent")
st.caption("Ask about the loaded health insurance policies. Answers cite the file and page. "
           "Not financial or legal advice.")

# A form so that nothing is sent to the API until the button (or Enter) is pressed.
with st.form("ask"):
    question = st.text_input("Your question", max_chars=500,
                             placeholder="What is the grace period in the SBI General policy?")
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    try:
        with st.spinner("Searching the policies..."):
            state = graph.run(question.strip())
    except llm.MissingAPIKeyError as exc:
        st.error(str(exc))
        st.stop()
    except errors.APIError as exc:
        st.error(f"Gemini API error {exc.code}. Please try again in a minute.")
        st.stop()

    chunks = {c["id"]: c for c in state.get("chunks", [])}

    if state["status"] == "answered":
        # Hide inline chunk ids like [file.pdf::p3::c2]; the sources are listed below.
        st.success(re.sub(r"\s*\[[^\]]*::p\d+::c\d+[^\]]*\]", "", state["answer"]))
        st.subheader("Sources")
        for citation in state["citations"]:
            with st.expander(f"{citation['source']}, page {citation['page']}"):
                st.text(chunks[citation["chunk_id"]]["text"])
    elif state["status"] == "needs_human_review":
        st.warning("Not confident enough to answer. A person should check these passages.")
        for chunk in chunks.values():
            with st.expander(f"{chunk['source']}, page {chunk['page']} (score {chunk['score']:.2f})"):
                st.text(chunk["text"])
    elif not chunks:
        st.error("No documents are loaded. Run `python -m src.ingest` first.")
    else:
        st.info(state["answer"])

    with st.expander("How the agent got there"):
        st.text("\n".join(state["trace"]))
