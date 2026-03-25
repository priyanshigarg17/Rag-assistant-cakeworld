from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import torch
import os

def extract_qa_from_pdf(pdf_path: str) -> list:

    # ✅ Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # ✅ Chunk
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    texts = [chunk.page_content.strip() for chunk in chunks if chunk.page_content.strip()]
    print(f"Total chunks: {len(texts)}")

    # ✅ Load Qwen
    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    model.eval()

    qa_pairs = []

    for i, text in enumerate(texts):
        print(f"Processing chunk {i+1}/{len(texts)}...")
        try:
            # ✅ Generate Question
            q_messages = [
                {"role": "system", "content": "Generate one clear question from the given text."},
                {"role": "user", "content": f"Text:\n{text}\n\nQuestion:"}
            ]
            q_text = tokenizer.apply_chat_template(q_messages, tokenize=False, add_generation_prompt=True)
            q_inputs = tokenizer(q_text, return_tensors="pt", truncation=True, max_length=512)

            with torch.no_grad():
                q_out = model.generate(
                    **q_inputs,
                    max_new_tokens=50,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            question = tokenizer.decode(q_out[0][q_inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            # ✅ Generate Answer
            a_messages = [
                {"role": "system", "content": "Answer the question using only the provided context."},
                {"role": "user", "content": f"Context: {text}\n\nQuestion: {question}\n\nAnswer:"}
            ]
            a_text = tokenizer.apply_chat_template(a_messages, tokenize=False, add_generation_prompt=True)
            a_inputs = tokenizer(a_text, return_tensors="pt", truncation=True, max_length=512)

            with torch.no_grad():
                a_out = model.generate(
                    **a_inputs,
                    max_new_tokens=100,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            answer = tokenizer.decode(a_out[0][a_inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            if question and answer:
                qa_pairs.append({
                    "input": question,
                    "output": answer,
                    "context": text
                })

        except Exception as e:
            print(f"Error on chunk {i+1}: {e}")
            continue

    os.makedirs("data", exist_ok=True)
    with open("data/bakery_qa.json", "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(qa_pairs)} QA pairs to data/bakery_qa.json")
    return qa_pairs


if __name__ == "__main__":
    qa_pairs = extract_qa_from_pdf("data/Bakery_Chatbot_FAQ.pdf")
    print(json.dumps(qa_pairs[0], indent=2))