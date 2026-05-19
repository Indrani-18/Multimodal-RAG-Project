import fitz
import os
from image_captioning import generate_caption

from langchain_text_splitters import (
     RecursiveCharacterTextSplitter
)


def extract_pdf(pdf_path):

    pdf = fitz.open(pdf_path)

    text_chunks = []
    image_chunks = []

    os.makedirs("images", exist_ok=True)

    # Better chunking
    splitter = RecursiveCharacterTextSplitter(

        chunk_size=500,

        chunk_overlap=50,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ]
    )

    for page_num in range(len(pdf)):

        page = pdf[page_num]

        # Extract text
        text = page.get_text()

        # Split text into better chunks
        chunks = splitter.split_text(text)

        for chunk in chunks:

            if chunk.strip():

                text_chunks.append({

                    "type": "text",

                    "page": page_num + 1,

                    "content": chunk
                })

        # Extract images
        images = page.get_images(full=True)

        for idx, img in enumerate(images):

            xref = img[0]

            base_image = pdf.extract_image(xref)

            image_bytes = base_image["image"]

            image_ext = base_image["ext"]

            image_path = (
                f"images/page_{page_num+1}_{idx}.{image_ext}"
            )

            with open(image_path, "wb") as f:

                f.write(image_bytes)

            # Generate real caption
            caption = generate_caption(image_path)

            image_chunks.append({

                "type": "image",

                "page": page_num + 1,

                "content": caption,

                "path": image_path
            })

    return text_chunks, image_chunks