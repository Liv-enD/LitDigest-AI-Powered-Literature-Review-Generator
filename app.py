# LitDigest: A Streamlit-based Literature Review Generator
# This application allows users to search for papers on arXiv,
# generate a literature review using a local LLM, and download the results.

import streamlit as st
import arxiv
import requests
import os
import time
import pdfkit
from dotenv import load_dotenv

# --- Configuration ---
# Load environment variables if available (e.g., for API keys)
load_dotenv()

# --- Page Setup ---
st.set_page_config(
    page_title="LitDigest",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for a Modern and Smart Look ---
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #F0F2F6;
    }
    /* Title styling - Removed gradient and made bigger */
    .title {
        font-size: 6rem; /* Made it even bigger */
        font-weight: 900;
        font-family: 'Arial Black', sans-serif;
        text-align: center;
        padding: 20px;
        color: #1E3A8A; /* Restored solid color */
        text-shadow: 3px 3px 6px rgba(0,0,0,0.15); /* Adjusted shadow for new size */
    }
    /* Subheader styling */
    .stSubheader {
        font-size: 1.5rem;
        color: #374151;
        text-align: center;
        font-family: 'Arial', sans-serif;
    }
    /* Quote Styling */
    .quote {
        font-size: 1.2rem;
        font-style: italic;
        color: #5A677B;
        text-align: center;
        padding: 0 2rem 2rem 2rem;
        font-family: 'Georgia', serif;
    }
    /* Button styling */
    .stButton>button {
        background-color: #2563EB; /* A vibrant blue */
        color: white;
        border-radius: 8px;
        padding: 12px 24px;
        border: none;
        cursor: pointer;
        font-size: 1.1rem;
        font-weight: bold;
        transition: background-color 0.3s ease;
        width: 100%; /* Make button full width of its column */
    }
    .stButton>button:hover {
        background-color: #1D4ED8; /* A darker shade for hover effect */
    }
    /* Text input styling */
    .stTextInput>div>div>input {
        border-radius: 8px;
        border: 2px solid #D1D5DB; /* A light gray border */
        padding: 10px;
        font-size: 1.1rem;
        transition: border-color 0.3s ease, box-shadow 0.3s ease;
    }
    .stTextInput>div>div>input:focus {
        border-color: #2563EB;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.2);
    }
    /* Expander styling */
    .stExpander {
        border: 1px solid #E5E7EB;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stExpander header {
        font-size: 1.2rem;
        font-weight: bold;
        color: #1E3A8A;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

def search_arxiv(query, max_results=20):
    """
    Searches arXiv for papers based on a query.
    """
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        results = list(search.results())
        return results
    except Exception as e:
        st.error(f"An error occurred while searching arXiv: {e}")
        return []

def generate_literature_review(papers, model_name="qwen2.5:0.5b"):
    """
    Generates an academic literature review using a local LLM.
    """
    context = ( 
        "You are an AI assistant specializing in academic writing. "
        "Generate a comprehensive and well-structured literature review based on the provided research papers. "
        "The review should:\n"
        "1.  Start with a brief introduction that sets the context of the research area.\n"
        "2.  Organize the main body thematically, synthesizing the findings from the papers.\n"
        "3.  Use formal academic language and maintain a critical but objective tone.\n"
        "4.  Integrate in-text citations seamlessly using the (Author, Year) format.\n"
        "5.  Conclude with a summary of the key findings and potential research gaps.\n\n"
        "Here are the papers to review:\n\n"

    )
    for i, paper in enumerate(papers):
        first_author_lastname = str(paper.authors[0]).split(' ')[-1]
        citation = f"({first_author_lastname}, {paper.published.year})"

        context += f"--- Paper {i+1} ---\n"
        context += f"Title: {paper.title}\n"
        context += f"Authors: {', '.join(str(author) for author in paper.authors)}\n"
        context += f"Publication Year: {paper.published.year}\n"
        context += f"Citation Key: {citation}\n"
        context += f"Summary: {paper.summary}\n\n"

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": context,
                "stream": False
            }
        )
        response.raise_for_status()
        return response.json()["response"]
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to the local LLM: {e}")
        st.info("Please ensure Ollama is running and the model is available.")
        return None

def create_pdf_report(review_text, query):
    """
    Creates a readable, well-formatted PDF report that mirrors the UI style.
    """
    safe_query = "".join(c for c in query if c.isalnum() or c in (' ', '_')).rstrip()
    filename = f"{safe_query.replace(' ', '_')}_review.pdf"

    paragraphs = ''.join(f'<p>{line}</p>' for line in review_text.split('\n') if line.strip())

    html_content = f"""
    <html>
        <head>
            <meta charset="UTF-8">
            <title>Literature Review: {query}</title>
            <style>
                body {{
                    font-family: 'Arial', sans-serif;
                    font-size: 11pt;
                    line-height: 1.6;
                    color: #374151;
                    background-color: #F0F2F6;
                    padding: 2em;
                }}
                h1 {{
                    font-size: 24pt;
                    font-weight: bold;
                    color: #1E3A8A;
                    text-align: center;
                    border-bottom: 2px solid #1E3A8A;
                    padding-bottom: 15px;
                    margin-bottom: 1.5em;
                }}
                p {{
                    text-align: justify;
                    margin-bottom: 1.2em;
                }}
            </style>
        </head>
        <body>
            <h1>Literature Review on "{query}"</h1>
            {paragraphs}
        </body>
    </html>
    """

    try:
        pdfkit.from_string(html_content, filename)
        return filename
    except Exception as e:
        st.error(f"Could not generate PDF. Make sure wkhtmltopdf is installed and in your PATH.")
        st.error(f"Error: {e}")
        return None

# --- Main Application ---

st.header('📚 LitDigest')
st.subheader("Your AI-Powered Literature Review Assistant")
st.markdown('<p class="quote">"Research is to see what everybody else has seen, and to think what nobody else has thought." - Albert Szent-Györgyi</p>', unsafe_allow_html=True)


# --- Controls ---
# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Advanced Controls")
    num_papers = st.slider("Number of papers to review:", 5, 50, 15, help="Select the number of papers to include in the review.")
    #year_review = st.slider("Year of publication range", 2025, 2000, (2025, 2020))
    model_name = st.text_input("Ollama Model Name:", "qwen2.5:0.5b")
    

# --- Main Body Controls ---
search_query = st.text_input("Enter your research query:", "Quantum Machine Learning", label_visibility="visible")

if st.button("✨ Generate Review"):
    if not search_query:
        st.warning("Please enter a search query.")
    else:
        if 'review' in st.session_state:
            del st.session_state['review']
        if 'papers' in st.session_state:
            del st.session_state['papers']

        with st.spinner("Searching for papers on arXiv..."):
            papers = search_arxiv(search_query, num_papers)
            if papers:
                st.session_state['papers'] = papers
                st.success(f"Found {len(papers)} relevant papers.")
            else:
                st.error("No papers found for your query.")

        if 'papers' in st.session_state:
            with st.spinner("🧠 Generating your academic literature review... This may take a moment."):
                review = generate_literature_review(st.session_state['papers'], model_name)
                if review:
                    st.session_state['review'] = review
                    st.success("Literature review generated successfully!")
                else:
                    st.error("Failed to generate the literature review.")

# --- Display Results ---
if 'review' in st.session_state:
    st.header("Generated Literature Review")
    st.markdown(st.session_state['review'], unsafe_allow_html=True)

    st.header("Download Review")
    pdf_path = create_pdf_report(st.session_state['review'], search_query)
    if pdf_path:
        with open(pdf_path, "rb") as file:
            st.download_button(
                label="Download as PDF",
                data=file,
                file_name=os.path.basename(pdf_path),
                mime="application/pdf"
            )
        os.remove(pdf_path)

if 'papers' in st.session_state:
    st.header("Reviewed Papers")
    for i, paper in enumerate(st.session_state['papers']):
        with st.expander(f"**{i+1}. {paper.title}**"):
            st.markdown(f"**Authors:** {', '.join(str(author) for author in paper.authors)}")
            st.markdown(f"**Published:** {paper.published.strftime('%B %d, %Y')}")
            st.markdown(f"**Summary:** {paper.summary}")
            st.markdown(f"[Read on arXiv]({paper.entry_id})")

st.markdown("---")
st.markdown("Created by ISASE Group 3 with ❤️ using Streamlit, arXiv, and Ollama.")