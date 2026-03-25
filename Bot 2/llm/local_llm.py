from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch, os
from typing import List

BASE_MODEL    = "Qwen/Qwen2.5-0.5B-Instruct"
FINETUNED_PATH = "models/qwen-bakery"

print("Loading Qwen...")
tokenizer = AutoTokenizer.from_pretrained(
    FINETUNED_PATH if os.path.exists(FINETUNED_PATH) else BASE_MODEL
)
tokenizer.pad_token = tokenizer.eos_token

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32,
    device_map="cpu"
)

if os.path.exists(FINETUNED_PATH):
    print("✅ Fine-tuned Qwen loaded")
    model = PeftModel.from_pretrained(base, FINETUNED_PATH)
else:
    print("⚠️ Using base Qwen")
    model = base

model.eval()

SYSTEM_PROMPT = (
    "You are a helpful customer service assistant for Sweet Sensations Bakery. "
    "Answer questions based ONLY on the provided context. "
    "Give detailed and accurate answers. "
    "If context doesn't have the answer, say: please contact us directly."
)

def generate_answer(query: str, context_passages: List[str]) -> str:
    try:
        context = "\n\n".join(context_passages[:3])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        ).to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id
            )

        answer = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()

        if not answer or len(answer.split()) <= 2:
            return "Please contact Sweet Sensations Bakery directly! 🎂"

        return answer

    except Exception as e:
        return f"Error: {str(e)}"