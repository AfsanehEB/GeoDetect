"""Attacks used in the paper, adapted from Co-Attack (https://github.com/adversarial-for-goodness/Co-Attack).

sep_uni   image PGD on the image-encoder embedding
sep_multi image PGD on the multimodal (fusion) embedding; fused models only
co        Co-Attack: BERT-Attack on the text, then image PGD away from the clean image
          and the adversarial text
"""
import torch
import torch.nn.functional as F


class MultiModalAttacker:
    def __init__(self, net, image_attacker, text_attacker, tokenizer, max_length):
        self.net = net
        self.image_attacker = image_attacker
        self.text_attacker = text_attacker
        self.tokenizer = tokenizer
        self.max_length = max_length

    def _tokenize(self, text, device):
        return self.tokenizer(text, padding="max_length", truncation=True,
                              max_length=self.max_length, return_tensors="pt").to(device)

    def run(self, attack, images, text, num_iters=10, alpha=3.0):
        if attack == "sep_uni":
            return self.image_attacker.run(self.net, images, num_iters), text
        if attack == "sep_multi":
            return self._sep_multi(images, text, num_iters), text
        if attack == "co":
            return self._co_attack(images, text, num_iters, alpha)
        raise ValueError(attack)

    def _sep_multi(self, images, text, num_iters):
        ia = self.image_attacker
        text_input = self._tokenize(text, images.device)
        with torch.no_grad():
            clean = self.net.inference(ia.preprocess(images), text_input)["fusion_output"]
        target = ia.select(clean).detach().softmax(dim=-1)
        criterion = torch.nn.KLDivLoss(reduction="batchmean")
        steps = ia.attack(images, num_iters)
        for _ in range(num_iters):
            adv = self.net.inference(next(steps), text_input)["fusion_output"]
            loss = criterion(ia.select(adv).log_softmax(dim=-1), target)
            (loss - ia.penalty(adv, clean)).backward()
        return next(steps)

    def _co_attack(self, images, text, num_iters, alpha, k=10):
        ia = self.image_attacker
        with torch.no_grad():
            text_adv = self.text_attacker.attack(self.net, text, k)
            text_embed = ia.select(self.net.inference_text(self._tokenize(text_adv, images.device))["text_embed"])
            clean = self.net.inference_image(ia.preprocess(images))["image_embed"]
        target = ia.select(clean).detach().softmax(dim=-1)
        text_target = F.normalize(text_embed, dim=-1).softmax(dim=-1)
        criterion = torch.nn.KLDivLoss(reduction="batchmean")
        steps = ia.attack(images, num_iters)
        for _ in range(num_iters):
            adv = self.net.inference_image(next(steps))["image_embed"]
            embed = ia.select(adv)
            loss_image = criterion(embed.log_softmax(dim=-1), target) - ia.penalty(adv, clean)
            loss_text = criterion(F.normalize(embed, dim=-1).log_softmax(dim=-1), text_target)
            (loss_image + alpha * loss_text).backward()
        return next(steps), text_adv
