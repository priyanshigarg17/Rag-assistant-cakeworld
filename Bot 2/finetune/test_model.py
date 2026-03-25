from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

def test(question: str, context: str = ""):
    tokenizer = AutoTokenizer.from_pretrained("models/qwen-bakery")
    base = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct",
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, "models/qwen-bakery")
    model.eval()

    messages = [
        {"role": "system", "content": "You are a helpful assistant for Sweet Sensations Bakery."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}" if context else question}
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    print(f"\nQ: {question}\nA: {answer}")


if __name__ == "__main__":
    test("What flavors of cake do you offer?")
    test("Do you offer same day delivery?")
    test("What are your working hours?")