import streamlit as st
import os
import re
import yaml
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain.callbacks.tracers.langchain import LangChainTracer
from langchain.callbacks.manager import CallbackManager
import spacy
import nltk
from nltk.tokenize import sent_tokenize
from langchain.schema import Document


# Install NLTK resources
nltk.download("punkt")

# Load spaCy model
nlp = spacy.load("en_core_web_sm")


# Set the page configuration for Streamlit
st.set_page_config(page_title="ChatPDF")

# Function to load API keys and other configurations from config.yaml
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

# Load the configuration from config.yaml
config = load_config()

# Extract values from the config
google_api_key = config["google_api_key"]
index_directory = config["index_directory"]
documents_folder = config["documents_folder"]
embedding_model_name = config["embedding_model_name"]
chunk_size = config["chunk_size"]
chunk_overlap = config["chunk_overlap"]
temperature = config["temperature"]

# Index path
index_path = os.path.join(index_directory, "index.faiss")

# Ensure the index directory exists
os.makedirs(index_directory, exist_ok=True)

# Function to extract text from PDFs in the given folder
def get_pdf_text_from_folder(folder_path):
    text = ""
    pdf_files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
    for pdf_file in pdf_files:
        pdf_path = os.path.join(folder_path, pdf_file)
        pdf_reader = PdfReader(pdf_path)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

# Function to split text into chunks
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = text_splitter.split_text(text)
    return chunks

# Function to create and save the vector store
def get_vector_store(text_chunks, google_api_key):
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name, google_api_key=google_api_key)
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(index_directory)  # Save the index to the specified directory

# Function to create the conversational chain using ChatGoogleGenerativeAI
def get_conversational_chain(google_api_key):
    prompt_template = """
    You are a Telecom expert. Use the context provided to answer the user's question in a detailed and professional tone.

    - Use PDF context where available.
    - If the information is not available in the PDFs, answer based on your general knowledge.
    - If unsure, state: "The answer is not available in the provided context or my general knowledge."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=temperature, google_api_key=google_api_key)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # Build the QA chain with the model and callback manager
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain

# Function to enhance and format the response using spaCy and NLTK
# def enhance_response(response):
#     # Extract entities with spaCy
#     doc = nlp(response)
#     entities = [(ent.text, ent.label_) for ent in doc.ents]

#     # Highlight entities in bold and remove entity labels
#     for ent, label in entities:
#         response = response.replace(ent, f"**{ent}**")  # Remove label but highlight entity text

#     # Clean up any remaining entity label formatting (e.g., (CARDINAL))
#     response = re.sub(r'\([A-Za-z0-9_]+\)', '', response)

#     # Break the response into sentences using NLTK and format it with bullet points
#     sentences = sent_tokenize(response)
#     formatted_response = "\n".join(f"- {sentence}" for sentence in sentences)

#     return formatted_response

def enhance_response(response):
    # Extract entities with spaCy
    doc = nlp(response)
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Highlight entities in bold and remove entity labels
    for ent, label in entities:
        response = response.replace(ent, f"**{ent}**")  # Remove label but highlight entity text

    # Clean up any remaining entity label formatting (e.g., (CARDINAL))
    response = re.sub(r'\([A-Za-z0-9_]+\)', '', response)

    # Break the response into sentences using NLTK
    sentences = sent_tokenize(response)

    # Formatting with markdown:
    formatted_response = ""
    for sentence in sentences:
        formatted_response += f"{sentence}\n"

    # Adding section for conclusion or other details, you can customize this section:
    # formatted_response += "\n---\n\n**Conclusion**: The answer is based on the context provided in the documents."

    return formatted_response


# Function to handle user input and fetch the response
def user_input(user_question, google_api_key):
    embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name, google_api_key=google_api_key)

    # Check if the index file exists before loading
    if not os.path.exists(index_path):
        st.error("Index file not found. Please process documents first.")
        return

    # Load vector store
    vector_store = FAISS.load_local(index_directory, embeddings, allow_dangerous_deserialization=True)
    docs = vector_store.similarity_search(user_question, k=5)

    # Combine content from PDF and Internet
    pdf_context = " ".join([doc.page_content for doc in docs])

    # Generate internet-based answer
    internet_chain = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        temperature=temperature,
        google_api_key=google_api_key
    )

    # Add prompt for context to the internet-based model
    prompt = f"Answer the following question based on current internet information: {user_question}"
    internet_response = internet_chain.predict(text=prompt)

    print(internet_response)

    # Wrap the internet response into a dictionary format to mimic a document structure
    internet_document = Document(page_content=internet_response)

    # Prepare documents for QA chain (combine the documents retrieved from the vector store and the internet response)
    combined_documents = docs + [internet_document]
    
    # Conversational chain to process combined documents
    chain = get_conversational_chain(google_api_key)

    # Generate the final response
    response = chain({"input_documents": combined_documents, "question": user_question}, return_only_outputs=True)

    # Enhance and display the response
    enhanced_response = enhance_response(response["output_text"])
    # st.markdown("### Reply: \n")
    chatbot_logo_path = "bot.png"  # Replace with the path to your logo or URL
    st.image(chatbot_logo_path, width=30)
    st.markdown(enhanced_response)
    return enhanced_response


# Custom CSS for styling Streamlit elements

def add_custom_css():
    st.markdown(
        """
        <style>
        /* General Body Styling */
        body {
            background-color: #ffe680;  /* Light grey background */
            font-family: 'Arial', sans-serif;  /* Set font family */
        }

        /* Header Styling */
        h1, h2, h3, h4, h5, h6 {
            color: #4CAF50;  /* Green color for headers */
        }

        /* Sidebar Styling */
        .css-1d391kg {  /* Default sidebar class */
            background-color: #F0F0F0;
            border-right: 1px solid #ccc;
            padding: 20px;
        }

        /* Text Input Styling */
        .stTextInput > div {
            border: 1px solid #4CAF50;  /* Green border for text input */
            border-radius: 8px;
        }

        .qna-box {
            background-color: #f9f9f9;
            padding: 15px;
            border-radius: 8px;
            margin: 10 25 10 25;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        }
        

        /* Styling for the question text */
        .question {
            font-size: 16px;
            font-weight: bold;
            color: #333;
            margin-bottom: 10px;
        }

        /* Styling for the answer text */
        .answer {
            font-size: 14px;
            color: #555;
            margin-bottom: 15px;
        }

        /* Styling for the copy button */
        .copy-button {
            background-color: #007bff;
            color: white;
            border: none;
            padding: 8px 15px;
            border-radius: 5px;
            cursor: pointer;
        }

        .copy-button:hover {
            background-color: #0056b3;
        }
 
         /* Question Styling */
        .question-box {
            display: inline-block;
            background-color: #eef6ff;  /* Light blue */
            padding: 15px;
            border-radius: 10px;
            font-size: 18px;
            font-weight: bold;
            text-align: right;
        }

        /* Answer Section Styling */
        .answer-box {
            background-color: white;
            padding: 20px;
            margin: 5px;
            border: 1px solid #e0e0e0;
            border-radius: 10px;
            font-size: 16px;
            line-height: 1.6;
        }

        .submit-btn {
            display: inline-flex;
            text-decoration: none;
            align-items: center;
            padding: 10px 20px;
            background-color: #1aff1a;
            color: white;
            font-size: 16px;
            border-radius: 5px;
            cursor: pointer;
            border: none;
        }

        .submit-btn:hover {
            background-color: #aaff80;
        }

        .submit-btn i {
            margin-right: 8px;
        }

        /* Markdown Links */
        a {
            color: #007BFF;  /* Blue links */
            text-decoration: none;
        }
        a:hover {
            text-decoration: underline;  /* Underline links on hover */
        }

        /* Formatting for Enhanced Responses */
        # Answer:
        font-size: 18px;
        line-height: 1.6;
        color: #333;
        margin-top: 20px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )




# Main Streamlit function to handle UI and interactions
def main():
    st.header("ChatPDF")
    # Call this function at the beginning of the app
    add_custom_css()

    # Initialize session state to store questions and answers
    if "qna_history" not in st.session_state:
        st.session_state.qna_history = []

    # Function to add a question and answer to the history
    def add_to_history(question, answer):
        st.session_state.qna_history.append({"question": question, "answer": answer})

    #Creating the input container with both text input and submit button
    with st.form(key='user_question_form', clear_on_submit=True):
        # Text input for the user's question
        user_question = st.text_input("Question", placeholder="Type your question here...", key='styledinput')

        # Submit button
        submit_button = st.form_submit_button("Submit")


    if user_question and submit_button:  # Only process if a question is provided
        st.markdown(f'<div class="question-box">{user_question}</div>', unsafe_allow_html=True)
        with st.spinner("Generating answer..."):
            answer = user_input(user_question, google_api_key)
        add_to_history(user_question, answer)  # Save question and answer to session state

    # Display all previous questions and answers
    if st.session_state.qna_history:
        st.markdown("## Previous Questions and Answers")
        for i, qna in enumerate(st.session_state.qna_history[-2::-1]):  # Reverse to show recent first
            # question_html = f'<div class="question-box">Q{i + 1}: {qna["question"]}<br></div>'
            # st.markdown(question_html, unsafe_allow_html=True)
        
            # answer_html = f"""
            # <div class="answer-box">
            #     {qna["answer"]}
            #     <br><br>
            #     <button class="copy-button" onclick="navigator.clipboard.writeText(`{qna['answer']}`)">Copy</button>
            # </div>
            # """
            # st.markdown(answer_html, unsafe_allow_html=True)

            qna_html = f"""
            <div class="qna-box">
                <div class="question">{qna['question']}</div>
                <div class="answer">{qna['answer']}</div>
                <button class="copy-button" onclick="navigator.clipboard.writeText('{qna['answer']}')">Copy</button>
            </div>
            """
            st.markdown(qna_html, unsafe_allow_html=True)

            


    with st.sidebar:
        st.title("Menu:")
        # Check if the index exists and prompt for reprocessing documents
        if not os.path.exists(index_path):
            if st.button("Reprocess Documents"):
                with st.spinner("Processing documents..."):
                    raw_text = get_pdf_text_from_folder(documents_folder)
                    text_chunks = get_text_chunks(raw_text)
                    get_vector_store(text_chunks, google_api_key)
                    st.success("Documents processed and index created.")
        else:
            st.info("Documents have already been processed.")

if __name__ == "__main__":
    main()
