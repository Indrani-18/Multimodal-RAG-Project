import gradio as gr

from rag_pipeline import run_rag


# Chat function

def chat_with_pdf(pdf, query):

    if pdf is None:
        return "Please upload a PDF."

    if not query:
        return "Please enter a question."

    try:

        answer = run_rag(
            pdf.name,
            query
        )

        return answer

    except Exception as e:

        return f"Error: {str(e)}"
# Gradio UI

interface = gr.Interface(

    fn=chat_with_pdf,

    inputs=[
        gr.File(
            label="Upload PDF"
        ),
        gr.Textbox(
            label="Ask Question",
            placeholder="Ask anything about the document"
        )
    ],

    outputs=gr.Textbox( 
        label="AI Answer"
    ),

    title="Multimodal PDF RAG Assistant",

    description=(
        "Upload a PDF and ask questions about it."
    )
)
if __name__ == "__main__":

    interface.launch(share=True)

