"""PGD image attack (Sep-Attack of Co-Attack, Zhang et al. 2022), with an optional
detector-aware term for the adaptive attacks of Table 3."""
import torch

from geodetect.scores import lid_mle


def adaptive_penalty(adv, clean, adaptive, knn_k=10, lid_k=20):
    """Metric(z', {z_j}) of Eq. (6), computed on the attack-generation batch B_g.

    Fused models pass [batch, tokens, dim] embeddings. As in the code used for the
    paper, k-NN is then taken over tokens of the same sample, LID over flattened samples.
    """
    if adaptive == "knn":
        dist, _ = torch.sort(torch.cdist(adv, clean, p=2), dim=1)
        return dist[:, :knn_k].mean(dim=1).mean()
    if adaptive == "lid":
        return lid_mle(adv, clean, k=lid_k).mean()
    raise ValueError(adaptive)


class ImageAttacker:
    def __init__(self, epsilon, preprocess, cls=True, bounding=(0, 1),
                 adaptive=None, zeta=0.1, knn_k=10, lid_k=20):
        self.epsilon = epsilon
        self.preprocess = preprocess
        self.cls = cls                # True: use the [CLS] token (fused models)
        self.bounding = bounding
        self.adaptive = adaptive      # None | "knn" | "lid"
        self.zeta = zeta
        self.knn_k = knn_k
        self.lid_k = lid_k

    def attack(self, image, num_iters):
        """Generator: yields the preprocessed image for each step, then the final AE."""
        self.delta = torch.zeros_like(image).uniform_(0.0, 1.0) * self.epsilon
        step = self.epsilon / num_iters * 1.25
        for _ in range(num_iters):
            self.delta = self.delta.detach()
            self.delta.requires_grad = True
            yield self.preprocess(image + self.delta)
            self.delta = self.delta.data + step * torch.sign(self.delta.grad)
            self.delta = torch.clamp(self.delta, -self.epsilon, self.epsilon)
            self.delta = torch.clamp(image + self.delta, *self.bounding) - image
        yield (image + self.delta).detach()

    def select(self, embed):
        return embed[:, 0, :] if self.cls else embed.flatten(1)

    def penalty(self, adv_embed, clean_embed):
        if self.adaptive is None:
            return 0.0
        return self.zeta * adaptive_penalty(adv_embed, clean_embed, self.adaptive, self.knn_k, self.lid_k)

    def run(self, net, image, num_iters):
        """Unimodal image attack (Sep_uni)."""
        with torch.no_grad():
            clean = net.inference_image(self.preprocess(image))["image_embed"]
        target = self.select(clean).detach().softmax(dim=-1)
        criterion = torch.nn.KLDivLoss(reduction="batchmean")
        steps = self.attack(image, num_iters)
        for _ in range(num_iters):
            adv = net.inference_image(next(steps))["image_embed"]
            loss = criterion(self.select(adv).log_softmax(dim=-1), target)
            (loss - self.penalty(adv, clean)).backward()
        return next(steps)
