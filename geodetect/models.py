import math

import torch
from PIL import Image
from torchvision import transforms
from transformers import BertForMaskedLM

from models.tokenization_bert import BertTokenizer

NORMALIZE = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
CLIP_ARCH = {"clip_cnn": "RN50", "clip_vit": "ViT-B/16"}

# layers whose LID is saved; evaluate.py selects columns of this matrix
FUSED_LAYERS = ["image_embed", "image_block3", "image_block4", "image_block5", "image_block6", "image_block7",
                "fusion_output", "image_feat", "fusion_output"]
LID_LAYERS = {
    "clip_cnn": ["image_s1", "image_s2", "image_s3", "image_s4", "image_b1", "image_b2", "image_b3", "image_b4", "image_feat"],
    "clip_vit": ["image_pconv", "image_b0", "image_b1", "image_b2", "image_b10", "image_b11", "image_feat"],
    "albef": FUSED_LAYERS,
    "tcl": FUSED_LAYERS,
}
FUSED_CONFIG = dict(image_res=384, vision_width=768, embed_dim=256, temp=0.07, queue_size=65536, momentum=0.995,
                    distill=False, bert_config="configs/config_bert.json")


class VLP:
    """One interface over CLIP (aligned) and ALBEF / TCL (fused)."""

    def __init__(self, name, device, checkpoint=None, text_encoder="bert-base-uncased", clip_root=None):
        self.name, self.device = name, device
        self.fused = name in ("albef", "tcl")
        self.tokenizer = BertTokenizer.from_pretrained(text_encoder)
        self.ref_model = BertForMaskedLM.from_pretrained(text_encoder).to(device).eval()
        if self.fused:
            from models.model_retrieval import ALBEF
            if checkpoint is None:
                raise ValueError("--checkpoint is required for albef / tcl")
            net = ALBEF(config=FUSED_CONFIG, text_encoder=text_encoder, tokenizer=self.tokenizer)
            state = torch.load(checkpoint, map_location="cpu")
            state = state.get("model", state)
            for key in list(state.keys()):
                if "bert" in key:
                    state[key.replace("bert.", "")] = state.pop(key)
            msg = net.load_state_dict(state, strict=False)
            print("checkpoint loaded; missing:", len(msg.missing_keys), "unexpected:", len(msg.unexpected_keys))
            self.net = net.to(device).eval()
            res = FUSED_CONFIG["image_res"]
            resize = [transforms.Resize((res, res), interpolation=Image.BICUBIC)]
            self.max_length = 30
        else:
            from models.clip import clip
            net, _ = clip.load(CLIP_ARCH[name], device=device, download_root=clip_root)
            net.set_tokenizer(self.tokenizer)
            self.net = net.float().eval()
            res = net.visual.input_resolution
            resize = [transforms.Resize(res, interpolation=Image.BICUBIC), transforms.CenterCrop(res)]
            self.max_length = 77
        self.net.requires_grad_(False)   # only the image perturbation needs gradients
        self.transform = transforms.Compose(resize + [transforms.ToTensor()])
        self.batch_size = 64 if self.fused else 128
        self.lid_k = 40 if self.fused else 100

    @torch.no_grad()
    def features(self, images, texts):
        """`images` must already be normalised."""
        if self.fused:
            texts = self.tokenizer(texts, padding="max_length", truncation=True, max_length=30,
                                   return_tensors="pt").to(self.device)
        return self.net.inference(images, texts)

    @torch.no_grad()
    def image_feat(self, images, texts):
        return self.net.inference_image(images)["image_feat"] if self.fused else self.net.inference(images, texts)["image_feat"]

    @torch.no_grad()
    def mcm(self, images, texts, class_prompts):
        """Maximum softmax similarity. For fused models the softmax is over the prompts in
        the batch, as computed for the paper."""
        if self.fused:
            out = self.features(images, texts)
            logits = math.log(1 / 0.07) * out["image_feat"] @ out["text_feat"].t()
        else:
            from models.clip import clip
            logits, _ = self.net(images, clip.tokenize(class_prompts).to(self.device))
        return logits.softmax(dim=-1).max(dim=-1)[0].cpu()
