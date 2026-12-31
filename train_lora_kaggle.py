import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from datasets import load_dataset, interleave_datasets
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
import os
# Force HuggingFace to download the massive 15GB model into Kaggle's 73GB partition,
# instead of the tiny root partition which causes a silent crash.
os.environ["HF_HOME"] = "/kaggle/working/huggingface"

def train_lora_kaggle():
    try:
        print("CRATON PHASE 7: ENTERPRISE LORA ENGINE INITIALIZING...")
        
        model_id = "Qwen/Qwen2.5-7B"
        
        print("Compressing the 7-Billion Parameter Base Brain...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16 # Fixed for Kaggle T4 architecture compatibility
        )
        
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        
        # Force model entirely onto GPU 0 to prevent CPU-offload crashes
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16 # FORCE all non-quantized layers to float16
        )
        
        model.gradient_checkpointing_enable()
        model = prepare_model_for_kbit_training(model)
        
        print("Attaching the Craton Neural Adapter...")
        lora_config = LoraConfig(
            r=16, 
            lora_alpha=32, 
            target_modules=["q_proj", "v_proj"], 
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model = get_peft_model(model, lora_config)
        
        print("Downloading Conversational Datasets...")
        ds_chat_raw = load_dataset("OpenAssistant/oasst1", split="train[:10%]") # Grab a 10% slice
        msg_by_id = {row["message_id"]: row for row in ds_chat_raw}
        paired_texts = []
        for row in ds_chat_raw:
            if row["role"] == "assistant" and row["parent_id"] in msg_by_id:
                parent = msg_by_id[row["parent_id"]]
                paired_texts.append(
                    f"<|USER|>\n{parent['text']}\n<|ASSISTANT|>\n{row['text']}\n"
                )
        from datasets import Dataset
        if paired_texts:
            ds_chat = Dataset.from_dict({"text": paired_texts})
        else:
            ds_chat = ds_chat_raw.map(
                lambda x: {"text": f"{'<|USER|>' if x['role'] == 'prompter' else '<|ASSISTANT|>'}\n{x['text']}\n"},
                remove_columns=ds_chat_raw.column_names,
            )
        
        print("Downloading Deep Scientific Research Datasets...")
        # Grab a 5% slice of massive scientific papers
        ds_science = load_dataset("ccdv/arxiv-summarization", split="train[:5%]")
        
        def format_science(x):
            # Keep prompt compact so the target abstract fits inside max_length=512
            article_snippet = x['article'][:900] + "..."
            abstract_snippet = x['abstract'][:900]
            prompt = f"<|USER|>\nSummarize the following scientific research:\n{article_snippet}\n<|ASSISTANT|>\n{abstract_snippet}\n"
            return {"text": prompt}
            
        ds_science = ds_science.map(format_science, remove_columns=ds_science.column_names)
        
        print("Building Verified Craton v2 Neuro-Symbolic Bridge Dataset (Math + Conjecture + Code)...")
        from craton_v2.bridge.lora_data import build_verified_craton_sft_examples
        craton_records = build_verified_craton_sft_examples(
            n_math=240, n_code=120, n_conjectures=40, seed=42, verify_code_sandbox=True
        )
        ds_craton = Dataset.from_dict({"text": [r["text"] for r in craton_records]})
        print(f"Verified Craton Bridge traces accepted: {len(craton_records)}")

        print("Fusing Datasets (40% Conversation / 25% Science / 35% Craton Verified Math+Code)...")
        dataset = interleave_datasets(
            [ds_chat, ds_science, ds_craton],
            probabilities=[0.40, 0.25, 0.35],
            stopping_strategy="all_exhausted",
        )
        
        print("Initiating LoRA Fine-Tuning Sequence on Kaggle GPU...")
        training_args = SFTConfig(
            output_dir="/kaggle/working/craton_lora_adapter",
            per_device_train_batch_size=2, # Aggressively lowered to prevent OOM
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            max_steps=5000, # Massive overnight training run
            logging_steps=10,
            optim="paged_adamw_8bit",
            fp16=False, # Disable PyTorch GradScaler entirely to kill the unscale crash!
            bf16=False,
            max_grad_norm=0.3, # Explicitly limit gradient clipping
            save_strategy="steps", # Save checkpoints during the 12-hour run
            save_steps=500, # Backup every 500 steps
            save_total_limit=2, # Keep only the last 2 backups to save disk space
            max_length=512, # Renamed from max_seq_length in newest trl versions
            dataset_text_field="text" # Ensure it reads our custom formatted column
        )
        
        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            processing_class=tokenizer,
            args=training_args,
        )
        
        trainer.train()
        
        print("Training Complete! Saving Craton LoRA Adapter & Bridge Manifest...")
        trainer.save_model("/kaggle/working/craton_lora_adapter")
        import json
        manifest = {
            "base_model": model_id,
            "adapter_dir": "/kaggle/working/craton_lora_adapter",
            "bridge_module": "craton_v2.bridge.cortex.HybridNeuroSymbolicCortex",
            "craton_verified_traces": len(craton_records),
            "dataset_mix": {"chat": 0.40, "science": 0.25, "craton_verified_math_code": 0.35},
            "verifiers": [
                "SandboxedMathVerifier",
                "ConjectureEngine",
                "SandboxedCodeVerifier(gcc -Wall -Wextra -Werror + AST-Python)",
                "ConstitutionalValidator",
            ],
        }
        with open("/kaggle/working/craton_lora_adapter/bridge_manifest.json", "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        
    except Exception as e:
        # If Kaggle crashes, write the exact error to a text file so it gets saved to the output!
        with open("/kaggle/working/CRASH_LOG.txt", "w") as f:
            import traceback
            f.write(traceback.format_exc())
        print(f"CRITICAL ERROR: {e}")

if __name__ == "__main__":
    train_lora_kaggle()
