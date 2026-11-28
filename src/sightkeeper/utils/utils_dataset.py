import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from PIL import Image

from sightkeeper.utils.llava_compat import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    get_conv_template,
)


class COCOEvalDataset(Dataset):
    """
    Dataset class for COCO-style evaluation of LVLMs.
    Each item includes the image, prompt, negative prompt, and tokenized inputs.
    """
    def __init__(
        self,
        questions: List[dict],
        image_dir: str,
        guidance_image_dir: str,
        processor,
        tokenizer,
        conv_mode: str,
        mm_use_im_start_end: bool,
        orig_prompt: str = "Describe the image in detail.",
        guidance_prompt: str = "Describe the image in detail. Mention only clearly visible objects. No guesses, no inferences, omit uncertainty."
    ):
        self.questions = questions
        self.image_dir = image_dir
        self.guidance_image_dir = guidance_image_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.conv_mode = conv_mode
        self.mm_use_im_start_end = mm_use_im_start_end
        self.orig_prompt = orig_prompt
        self.guidance_prompt = guidance_prompt

    def __len__(self) -> int:
        return len(self.questions)

    def __getitem__(self, idx: int):
        data = self.questions[idx]
        question_id = data["id"]
        img_id = data.get("image")

        if img_id is None:
            raise ValueError(f"Missing image in question {question_id}")

        image_path = os.path.join(self.image_dir, img_id)
        image = Image.open(image_path)
        
        if img_id.lower().endswith('.jpg'):
            guidance_img = img_id[:-4] + '_partial_bg_gradient.jpg'
        elif img_id.lower().endswith('.png'):
            guidance_img = img_id[:-4] + '_partial_bg_gradient.png'
        else:
            guidance_img = img_id + '_partial_bg_gradient.jpg'
        guidance_image_path = os.path.join(self.guidance_image_dir, guidance_img)
        if os.path.exists(guidance_image_path):
            guidance_image = Image.open(guidance_image_path)
        else:
            print(f"Warning: Guidance image not found: {guidance_image_path}. Using original image for guidance.")
            guidance_image = image

        qs = self.orig_prompt
        qs_neg = self.guidance_prompt

        image_token = DEFAULT_IMAGE_TOKEN
        if self.mm_use_im_start_end:
            image_token = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN

        prompt = image_token + "\n" + qs
        guidance_prompt = image_token + "\n" + qs_neg
        cur_prompt = "<image>\n" + qs

        conv = get_conv_template(self.conv_mode)
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        full_prompt = conv.get_prompt()

        conv_neg = get_conv_template(self.conv_mode)
        conv_neg.append_message(conv_neg.roles[0], guidance_prompt)
        conv_neg.append_message(conv_neg.roles[1], None)
        full_prompt_neg = conv_neg.get_prompt()

        inputs = self.processor(text=full_prompt, images=image, return_tensors="pt")
        guidance_inputs = self.processor(text=full_prompt_neg, images=guidance_image, return_tensors="pt")

        return (
            cur_prompt,
            question_id,
            img_id,
            inputs["input_ids"],
            guidance_inputs["input_ids"],
            inputs["pixel_values"],
            guidance_inputs["pixel_values"],
            inputs["attention_mask"],
            guidance_inputs["attention_mask"]
        )


def custom_collate_fn(batch: List[Tuple[
    str,          # cur_prompt
    str,          # question_id
    str,          # img_id
    torch.Tensor, # input_ids
    torch.Tensor, # guidance_input_ids
    torch.Tensor, # image_tensor
    torch.Tensor, # guidance_image_tensor
    torch.Tensor, # attention_mask
    torch.Tensor  # guidance_attention_mask
]]) -> Tuple[torch.Tensor, ...]:
    """
    Custom collate function to pad input/guidance_ids and attention masks,
    and stack image tensors. All outputs are moved to CUDA.
    """
    (
        prompts,
        question_ids,
        img_ids,
        input_ids_list,
        guidance_ids_list,
        image_tensors,
        guidance_image_tensors,
        attention_masks_list,
        guidance_attention_masks_list
    ) = zip(*batch)

    def process_sequence(seq_list):
        seq_list = [seq.squeeze(0).flip(dims=[0]) for seq in seq_list]
        return pad_sequence(seq_list, batch_first=True, padding_value=0).flip(dims=[1])

    input_ids_batch = process_sequence(input_ids_list).cuda()
    guidance_ids_batch = process_sequence(guidance_ids_list).cuda()
    
    image_tensor_batch = torch.stack(image_tensors).squeeze(1).cuda()
    guidance_image_tensor_batch = torch.stack(guidance_image_tensors).squeeze(1).cuda()

    attn_mask_batch = process_sequence(attention_masks_list).cuda()
    guidance_attn_mask_batch = process_sequence(guidance_attention_masks_list).cuda()

    return (
        list(prompts),
        list(question_ids),
        list(img_ids),
        input_ids_batch,
        guidance_ids_batch,
        image_tensor_batch,
        guidance_image_tensor_batch,
        attn_mask_batch,
        guidance_attn_mask_batch
    )
