from transformers import (LogitsProcessor)
import torch
import torch.nn.functional as F

class DynamicGuidanceLogits(LogitsProcessor):
    """
    Dynamic Guidance Logits Processor.
    
    Method (dynamic_baseline_scaled):
        λ_t = r + (1-r) × α_t
        z_final = (1 + α_t) × [(1 - λ_t) × z_orig + λ_t × z_obj]
        → Mixing ratio changes from r to 1 + logistic magnitude scaling
        → r: initial guidance weight (higher r increases guidance influence)
    
    ⚠️ NOTE: This implementation assumes batch_size=1 and num_beams=1.
             For beam search or larger batches, self.out (guidance KV cache)
             would need to be expanded to match the beam/batch dimensions.
    """

    def __init__(self, guidance, images, attention_mask, model, 
                 tokenizer=None, t0: int = 40, k: float = 0.1, r: float = 0.5):
        """
        Args:
            guidance (torch.Tensor): The guidance input tensor.
            images (torch.Tensor): The images tensor.
            attention_mask (torch.Tensor): The attention mask tensor.
            model (torch.nn.Module): The model to use.
            tokenizer: Tokenizer (optional).
            t0 (int): Logistic midpoint parameter.
            k (float): Logistic steepness parameter.
            r (float): Initial guidance weight (0~1). Higher r increases guidance influence.
        """
        self.guidance = guidance
        self.images = images
        self.attention_mask = attention_mask
        self.model = model
        self.out = None
        self.tokenizer = tokenizer
        self.first_call = True
        self.initial_prompt_length = None
        
        self.t0 = t0
        self.k = k
        self.r = r
        
        print(f"\n{'='*80}")
        print(f"🚨 DynamicGuidanceLogits.__init__() CALLED! 🚨")
        print(f"{'='*80}")
        print(f"  t0: {t0}")
        print(f"  k:  {k}")
        print(f"  r:  {r} (initial guidance weight)")
        print(f"{'='*80}\n")

    def __call__(self, input_ids, logits):
        z_orig = logits
        
        if self.initial_prompt_length is None:
            self.initial_prompt_length = input_ids.size(1)
        
        abs_t = input_ids.size(1)
        gen_step = abs_t - self.initial_prompt_length
        
        if self.out is None:
            guidance_device = self.guidance.to(z_orig.device)
            self.out = self.model(input_ids=guidance_device, 
                                  pixel_values=self.images, 
                                  attention_mask=self.attention_mask,
                                  use_cache=True)
        else:
            self.out = self.model(input_ids[:, -1:],
                                  use_cache=True,
                                  past_key_values=self.out.past_key_values)

        if isinstance(self.out.logits, (list, tuple)) and len(self.out.logits) == 1:
            z_obj = self.out.logits[0][-1:]
        else:
            z_obj = self.out.logits[:, -1:, :]
        z_obj = z_obj.to(z_orig.device)
        z_obj = z_obj.squeeze(1)

        alpha_t = torch.sigmoid(torch.tensor(self.k * (gen_step - self.t0), device=z_orig.device, dtype=torch.float32))
        
        if self.first_call:
            self.first_call = False
            print(f"\n{'='*80}")
            print(f"🔍 [DEBUG] Generation Info")
            print(f"{'='*80}")
            print(f"  📍 abs_t (total sequence length): {abs_t}")
            print(f"  📍 initial_prompt_length:    {self.initial_prompt_length}")
            print(f"  📍 gen_step (generated tokens):    {gen_step}")
            print(f"  📍 t0: {self.t0}, k: {self.k}, r: {self.r}")
            print(f"  📍 alpha_t = sigmoid({self.k} * ({gen_step} - {self.t0})) = {alpha_t.item():.4f}")
            
            diff_orig_obj = (z_orig - z_obj).abs()
            max_diff = diff_orig_obj.max().item()
            mean_diff = diff_orig_obj.mean().item()
            print(f"  📊 |z_orig - z_obj|: max={max_diff:.4f}, mean={mean_diff:.4f}")
            print(f"{'='*80}\n")

        lambda_t = self.r + (1.0 - self.r) * alpha_t
        if gen_step in [0, 1, 2, 5, 10, 15, 20, 30, 40, 50]:
            z_orig_weight = (1-lambda_t).item()
            z_obj_weight = lambda_t.item()
            scale = (1 + alpha_t).item()
            print(f"    └─ gen_step={gen_step}, λ_t={lambda_t.item():.4f}, scale={scale:.4f} → [{z_orig_weight:.2%} orig + {z_obj_weight:.2%} obj] × {scale:.2f}")
        fused = (1.0 + alpha_t) * ((1.0 - lambda_t) * z_orig + lambda_t * z_obj)

        return fused

