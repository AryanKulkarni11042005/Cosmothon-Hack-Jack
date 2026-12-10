"""AWS Unsloth bf16/fp16 LoRA training script for Qwen/Qwen3.5-2B on sft_v1.

Example (on AWS g5.xlarge A10G / g6.xlarge L4 / g4dn.xlarge T4):
    uv run python -m quasar.train.train_sft --sft-dir data/sft/sft_v1 --output-dir data/models/quasar-2b-lora
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import MODEL_NAME, MODELS_DIR, SFT_DIR


def train(
    *,
    model_name: str = MODEL_NAME,
    sft_dir: Path = SFT_DIR / "sft_v1",
    output_dir: Path = MODELS_DIR / "quasar-2b-lora",
    max_seq_length: int = 2048,
    batch_size: int = 4,
    grad_accum: int = 4,
    epochs: int = 2,
    lr: float = 2e-4,
    save_steps: int = 200,
    push_hf_repo: str | None = None,
) -> None:
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel, is_bf16_supported
    from unsloth.chat_templates import train_on_responses_only

    output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=False,  # bf16/fp16 LoRA (not QLoRA) per Plan.md
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    ds = load_dataset(
        "json",
        data_files={"train": str(sft_dir / "train.jsonl"), "validation": str(sft_dir / "val.jsonl")},
    )

    def _format(batch):
        texts = []
        for msgs in batch["messages"]:
            try:
                txt = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            texts.append(txt)
        return {"text": texts}

    ds = ds.map(_format, batched=True, remove_columns=ds["train"].column_names)

    use_bf16 = is_bf16_supported()
    args = SFTConfig(
        output_dir=str(output_dir),
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        num_train_epochs=epochs,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=save_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds["train"], eval_dataset=ds["validation"], args=args)
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer_stats = trainer.train()
    print(f"Training done: {trainer_stats.metrics}")
    adapter_dir = output_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if push_hf_repo:
        model.push_to_hub(push_hf_repo, private=True)
        tokenizer.push_to_hub(push_hf_repo, private=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--sft-dir", type=Path, default=SFT_DIR / "sft_v1")
    ap.add_argument("--output-dir", type=Path, default=MODELS_DIR / "quasar-2b-lora")
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--push-hf", default=None)
    args = ap.parse_args()
    train(
        model_name=args.model,
        sft_dir=args.sft_dir,
        output_dir=args.output_dir,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        lr=args.lr,
        save_steps=args.save_steps,
        push_hf_repo=args.push_hf,
    )


if __name__ == "__main__":
    main()
