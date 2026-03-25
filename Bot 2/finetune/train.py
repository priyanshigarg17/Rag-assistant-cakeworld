from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
from torch.utils.data import Dataset
import torch, json, os

class BakeryDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant for Sweet Sensations Bakery. Answer using the context only."
            },
            {
                "role": "user",
                "content": f"Context: {item['context']}\n\nQuestion: {item['input']}"
            },
            {
                "role": "assistant",
                "content": item["output"]
            }
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        input_ids = enc["input_ids"].squeeze()
        attention_mask = enc["attention_mask"].squeeze()
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


def train():
    with open("data/bakery_qa.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Training on {len(data)} QA pairs")

    MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="cpu"
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["q_proj", "v_proj"]
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    split = int(0.9 * len(data))
    train_dataset = BakeryDataset(data[:split], tokenizer)
    val_dataset   = BakeryDataset(data[split:], tokenizer)

    training_args = TrainingArguments(
        output_dir="models/qwen-bakery",
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        warmup_steps=10,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=False,
        dataloader_num_workers=0,
        report_to="none"
    )

    Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer
    ).train()

    os.makedirs("models/qwen-bakery", exist_ok=True)
    model.save_pretrained("models/qwen-bakery")
    tokenizer.save_pretrained("models/qwen-bakery")
    print("\n✅ Model saved to models/qwen-bakery")


if __name__ == "__main__":
    train() 