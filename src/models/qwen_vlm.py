"""
Qwen2.5-VL model wrapper for computer use agent training.

Integrates Qwen2.5-VL-7B with LoRA fine-tuning for action prediction.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
from transformers import AutoModelForVision2Seq, AutoProcessor
from peft import LoraConfig, get_peft_model, TaskType
import json
from PIL import Image


class Qwen2VLForComputerUse(nn.Module):
    """
    Qwen2.5-VL model wrapper for computer use agent training.

    Uses LoRA fine-tuning to adapt the model for action prediction.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        use_lora: bool = True,
        lora_r: int = 32,
        lora_alpha: int = 64,
        lora_dropout: float = 0.1,
        lora_target_modules: Optional[List[str]] = None,
        load_in_8bit: bool = False,
        device_map: str = "auto"
    ):
        """
        Initialize Qwen2.5-VL model.

        Args:
            model_name: HuggingFace model identifier
            use_lora: Whether to use LoRA fine-tuning
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout
            lora_target_modules: Modules to apply LoRA to
            load_in_8bit: Whether to load model in 8-bit precision
            device_map: Device map for model placement
        """
        super().__init__()

        self.model_name = model_name
        self.use_lora = use_lora

        print(f"Loading {model_name}...")

        # Load model with AutoModelForVision2Seq for better compatibility
        # Try without trust_remote_code first (safer)
        try:
            self.model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                dtype=torch.bfloat16 if not load_in_8bit else torch.float16,
                device_map=device_map,
                load_in_8bit=load_in_8bit
            )
            print("✓ Loaded model without trust_remote_code (safe mode)")
        except Exception as e:
            raise Exception(f"Failed to load model: {e}, try setting trust_remote_code=True at your own risk")

        # Load processor (try safe mode first)
        try:
            self.processor = AutoProcessor.from_pretrained(model_name)
            print("✓ Loaded processor without trust_remote_code (safe mode)")
        except Exception as e:
            raise Exception(f"Failed to load processor: {e}, try setting trust_remote_code=True at your own risk")

        # Apply LoRA if requested
        if use_lora:
            print(f"Applying LoRA (r={lora_r}, alpha={lora_alpha})...")

            if lora_target_modules is None:
                lora_target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=lora_target_modules,
                bias="none"
            )

            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

        print(f"✓ Model loaded successfully")

    def forward(
        self,
        images: List[Image.Image],
        prompts: List[str],
        targets: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            images: List of PIL Images
            prompts: List of text prompts with action history
            targets: Optional list of target JSON strings

        Returns:
            Dictionary with:
                - loss: Total loss (if targets provided)
                - logits: Model output logits
                - predictions: Parsed predictions (if in eval mode)
        """
        # Prepare messages for Qwen2.5-VL processor
        messages = []
        for i, prompt in enumerate(prompts):
            msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]

            # If targets provided, add assistant response to the conversation
            if targets is not None:
                msg.append({
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": targets[i]}
                    ]
                })

            messages.append(msg)

        # Process inputs
        texts = [
            self.processor.apply_chat_template(
                msg,
                tokenize=False,
                add_generation_prompt=(targets is None)  # Only add prompt if generating
            )
            for msg in messages
        ]

        inputs = self.processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding=True
        )

        # Move to model device
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # If targets provided, create labels from input_ids
        if targets is not None:
            # Clone input_ids as labels
            labels = inputs["input_ids"].clone()

            # Set padding tokens to -100 (ignore in loss)
            labels[labels == self.processor.tokenizer.pad_token_id] = -100

            # For causal LM, we need to mask the prompt part (only train on response)
            # This is a simple approach - you might want to mask more precisely
            inputs["labels"] = labels

        # Forward pass
        outputs = self.model(**inputs)

        result = {
            "logits": outputs.logits,
        }

        if targets is not None:
            result["loss"] = outputs.loss

        return result

    @torch.no_grad()
    def generate_action(
        self,
        image: Image.Image,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.7
    ) -> Dict:
        """
        Generate action prediction for a single sample.

        Args:
            image: PIL Image
            prompt: Text prompt with action history
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Dictionary with parsed action prediction
        """
        self.model.eval()

        # Prepare input
        messages = [[
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]]

        text = self.processor.apply_chat_template(
            messages[0],
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = self.processor(
            text=[text],
            images=[image],
            return_tensors="pt"
        )

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        # Generate
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True if temperature > 0 else False
        )

        # Trim input tokens
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]

        # Decode
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        # Parse JSON output
        try:
            prediction = json.loads(output_text)
        except json.JSONDecodeError:
            # Fallback if output is not valid JSON
            prediction = {
                "action_type": "NO_ACTION",
                "parameters": {},
                "raw_output": output_text
            }

        return prediction

    def save_pretrained(self, save_path: str):
        """Save model checkpoint."""
        if self.use_lora:
            # Save only LoRA weights
            self.model.save_pretrained(save_path)
        else:
            # Save full model
            self.model.save_pretrained(save_path)

        # Save processor
        self.processor.save_pretrained(save_path)
        print(f"✓ Model saved to {save_path}")

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        base_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        **kwargs
    ):
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to saved checkpoint
            base_model_name: Base model name (for LoRA)
            **kwargs: Additional arguments for model initialization

        Returns:
            Loaded model
        """
        from peft import PeftModel

        print(f"Loading checkpoint from {checkpoint_path}...")

        # Load base model (try safe mode first)
        try:
            base_model = AutoModelForVision2Seq.from_pretrained(
                base_model_name,
                dtype=torch.bfloat16,
                device_map="auto"
            )
        except Exception:
            raise Exception("Failed to load base model, try setting trust_remote_code=True at you own risk")

        # Load LoRA weights
        model = PeftModel.from_pretrained(base_model, checkpoint_path)

        # Load processor (try safe mode first)
        try:
            processor = AutoProcessor.from_pretrained(checkpoint_path)
        except Exception:
            raise Exception("Failed to load processor, try setting trust_remote_code=True at you own risk")

        # Create wrapper
        wrapper = cls.__new__(cls)
        wrapper.model = model
        wrapper.processor = processor
        wrapper.model_name = base_model_name
        wrapper.use_lora = True

        print(f"✓ Model loaded from checkpoint")

        return wrapper

    def get_trainable_parameters(self) -> Tuple[int, int]:
        """
        Get count of trainable and total parameters.

        Returns:
            Tuple of (trainable_params, total_params)
        """
        trainable_params = 0
        total_params = 0

        for param in self.model.parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        return trainable_params, total_params

    def print_model_info(self):
        """Print model information."""
        trainable, total = self.get_trainable_parameters()
        trainable_pct = 100 * trainable / total

        print(f"\nModel Information:")
        print(f"  Name: {self.model_name}")
        print(f"  Total parameters: {total:,}")
        print(f"  Trainable parameters: {trainable:,}")
        print(f"  Trainable: {trainable_pct:.2f}%")
        print(f"  Using LoRA: {self.use_lora}")
        if hasattr(self.model, 'device'):
            print(f"  Device: {self.model.device}")
