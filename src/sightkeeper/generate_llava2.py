import argparse
import torch
import os
import json
import shortuuid
from tqdm import tqdm

from torch.utils.data import DataLoader
from transformers import LogitsProcessorList

from sightkeeper.utils.utils import get_chunk, get_answers_file_name, get_model_name_from_path
from sightkeeper.utils.utils_dataset import COCOEvalDataset, custom_collate_fn
from sightkeeper.utils.utils_model import load_model


def eval_model(args):
    from sightkeeper.utils.utils_guidance_dynamic import DynamicGuidanceLogits as GuidanceLogits
    print(f"[INFO] Using DynamicGuidanceLogits (dynamic_baseline_scaled)")
    
    print(f"\n{'='*60}")
    print(f"🔧 HYPERPARAMETERS CHECK")
    print(f"{'='*60}")
    if args.no_guidance:
        print(f"  🚫 NO GUIDANCE MODE (Baseline)")
    else:
        print(f"  Logistic T0:  {args.logistic_t0}")
        print(f"  Logistic K:   {args.logistic_k}")
        print(f"  Mix R:        {args.mix_r} (initial guidance weight)")
    print(f"  Temperature:  {args.temperature}")
    print(f"  Sampling:     {args.sampling}")
    print(f"{'='*60}\n")
    
    model_path = args.model_path
    model_name = get_model_name_from_path(model_path)
    model, tokenizer, processor = load_model(model_name, model_path)

    questions = json.load(open(os.path.expanduser(
        os.path.join(args.question_path, args.question_file)), "r"))
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    if args.answers_file is None:
        args.answers_file = get_answers_file_name(args, model_name)

    answers_file = os.path.expanduser(
        os.path.join(args.answer_path, args.answers_file))
    os.makedirs(os.path.dirname(answers_file), exist_ok=True)
    ans_file = open(answers_file, "w")

    dataset = COCOEvalDataset(
        questions,
        args.image_folder_orig,
        args.image_folder_guidance,
        processor,
        tokenizer,
        args.conv_mode,
        getattr(model.config, 'mm_use_im_start_end', False),
        orig_prompt=args.orig_prompt,
        guidance_prompt=args.guidance_prompt
    )
    eval_dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, collate_fn=custom_collate_fn)

    total_questions = len(questions)
    print(f"\n🚀 Starting generation for {total_questions} images...")
    print(f"📁 Output: {answers_file}\n")
    
    progress_bar = tqdm(eval_dataloader, desc="Generating captions", unit="batch")
    for prompts, question_ids, img_ids, input_ids, guidance_ids, images, guidance_images, attention_masks, guidance_attention_masks in progress_bar:
        
        with torch.inference_mode():
            if args.no_guidance:
                output_ids = model.generate(
                    input_ids,
                    pixel_values=images,
                    do_sample=args.sampling,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                )
            else:
                output_ids = model.generate(
                    input_ids,
                    pixel_values=images,
                    do_sample=args.sampling,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    logits_processor=LogitsProcessorList([
                        GuidanceLogits(
                            guidance=guidance_ids,
                            images=guidance_images,
                            attention_mask=guidance_attention_masks,
                            model=model,
                            tokenizer=tokenizer,
                            t0=args.logistic_t0,
                            k=args.logistic_k,
                            r=args.mix_r,
                        ),
                    ])
                )

        input_token_len = input_ids.shape[1]
        decoded_outputs = tokenizer.batch_decode(
            output_ids[:, input_token_len:], skip_special_tokens=True)

        for i, output in enumerate(decoded_outputs):
            output = output.strip()
            progress_bar.set_postfix({"current_img": img_ids[i]})

            ans_id = shortuuid.uuid()
            ans_file.write(json.dumps({"question_id": question_ids[i],
                                       "image_id": img_ids[i],
                                       "prompt": prompts[i],
                                       "text": output,
                                       "answer_id": ans_id,
                                       "model_id": model_name,
                                       "metadata": {}}) + "\n")

        ans_file.flush()
    
    ans_file.close()
    print(f"\n✅ Generation complete!")
    print(f"📁 Saved {total_questions} answers to: {answers_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str,
                        default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--image_folder_orig", type=str,
                        default="./data/coco/val2014")
    parser.add_argument("--image_folder_guidance", type=str,
                        default="./data/coco/val2014_gradient_30")
    parser.add_argument("--question_path", type=str,
                        default="./data")
    parser.add_argument("--question_file", type=str,
                        default="chair_coco.json")
    parser.add_argument("--answer_path", type=str,
                        default="./output/llava2/answers")
    parser.add_argument("--answers_file", type=str, default=None)

    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num_chunks", type=int, default=1)
    parser.add_argument("--chunk_idx", type=int, default=0)
    
    parser.add_argument("--orig_prompt", type=str, 
                        default="Describe the image in detail.")
    parser.add_argument("--guidance_prompt", type=str, 
                        default="Describe the image in detail. Mention only clearly visible objects. No guesses, no inferences, omit uncertainty.")
    
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_new_tokens", type=int, default=64)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--sampling", action="store_true")
    parser.add_argument("--logistic_t0", type=int, default=40,
                        help="Logistic schedule midpoint (based on gen_step)")
    parser.add_argument("--logistic_k", type=float, default=0.1,
                        help="Logistic schedule steepness")
    parser.add_argument("--mix_r", type=float, default=0.5,
                        help="Initial guidance weight (0~1). Higher r increases guidance influence")
    parser.add_argument("--no_guidance", action="store_true",
                        help="Disable guidance (baseline mode: pure LLaVA generation)")
    args = parser.parse_args()

    from transformers import set_seed
    set_seed(args.seed)

    eval_model(args)