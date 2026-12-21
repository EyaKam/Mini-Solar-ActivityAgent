"""
Grad-CAM generique -- marche avec SmallCNN (modele A) ET ResNet18Classifier (modele B).

Principe : on ne code pas en dur le nom de la couche cible. On prend automatiquement
la DERNIERE couche de convolution du modele, quelle que soit son architecture.
C'est la couche qui porte l'information spatiale la plus riche juste avant que le
reseau n'agrege tout en un vecteur.

Utilise par :
- l'etape 3 de l'analyse d'erreur (galerie VP / FP / FN)
- l'etape 8, l'application Gradio (carte affichee a cote de la prediction)
"""
import numpy as np
import torch
import torch.nn.functional as F


def derniere_couche_conv(model: torch.nn.Module) -> torch.nn.Conv2d:
    """Renvoie la derniere Conv2d du modele, dans l'ordre de definition.

    SmallCNN            -> la conv du 4e bloc (features[3][0])
    ResNet18Classifier  -> la derniere conv de backbone.layer4
    """
    convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
    if not convs:
        raise ValueError("Aucune couche Conv2d trouvee dans ce modele.")
    return convs[-1]


class GradCAM:
    """Grad-CAM pour un modele a sortie unique (un logit, classification binaire).

    Exemple :
        cam = GradCAM(model)
        carte, proba = cam(x)        # x : tenseur (1, C, H, W)
        cam.close()                  # retire les hooks
    """

    def __init__(self, model: torch.nn.Module, couche_cible: torch.nn.Module = None):
        self.model = model.eval()
        self.couche = couche_cible if couche_cible is not None else derniere_couche_conv(model)
        self._activations = None
        self._gradients = None
        self._handles = [
            self.couche.register_forward_hook(self._garder_activations),
            self.couche.register_full_backward_hook(self._garder_gradients),
        ]

    def _garder_activations(self, module, entree, sortie):
        self._activations = sortie.detach()

    def _garder_gradients(self, module, grad_entree, grad_sortie):
        self._gradients = grad_sortie[0].detach()

    def __call__(self, x: torch.Tensor):
        """x : tenseur (1, C, H, W). Renvoie (carte_cam HxW dans [0,1], probabilite)."""
        if x.dim() != 4 or x.shape[0] != 1:
            raise ValueError(f"Attendu un tenseur (1, C, H, W), recu {tuple(x.shape)}")

        self.model.zero_grad(set_to_none=True)
        logit = self.model(x)
        if logit.dim() > 1:
            logit = logit.squeeze()
        score = logit.reshape(-1)[0]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Les hooks n'ont rien capture : couche cible inatteignable.")

        # Poids = importance moyenne de chaque canal (moyenne des gradients sur H et W)
        poids = self._gradients.mean(dim=(2, 3), keepdim=True)          # (1, K, 1, 1)
        carte = (poids * self._activations).sum(dim=1, keepdim=True)    # (1, 1, h, w)
        carte = F.relu(carte)                                           # on garde l'influence positive

        # Remise a la taille de l'image d'entree
        carte = F.interpolate(carte, size=x.shape[-2:], mode="bilinear", align_corners=False)
        carte = carte[0, 0].cpu().numpy()

        # Normalisation dans [0, 1] (si la carte est plate, on renvoie des zeros)
        etendue = carte.max() - carte.min()
        carte = (carte - carte.min()) / etendue if etendue > 1e-12 else np.zeros_like(carte)

        proba = torch.sigmoid(score.detach()).item()
        return carte, proba

    def close(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def superposer(image_grise: np.ndarray, carte: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpose la carte Grad-CAM (en rouge/jaune) sur l'image, sans dependance a matplotlib.

    image_grise : tableau HxW dans [0, 1] ou [0, 255]
    carte       : tableau HxW dans [0, 1]
    Renvoie une image RGB uint8 HxWx3.
    """
    img = image_grise.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0

    # La carte sort a la taille d'ENTREE du modele (256x256), alors que l'image affichee
    # garde sa taille d'origine. On remet la carte a la taille de l'image, sinon la
    # superposition echoue des que l'utilisateur charge une image d'une autre taille.
    if carte.shape != img.shape:
        import cv2
        carte = cv2.resize(carte.astype(np.float32), (img.shape[1], img.shape[0]),
                           interpolation=cv2.INTER_LINEAR)

    base = np.stack([img, img, img], axis=-1)

    # Palette simple : bleu (froid) -> rouge -> jaune (chaud)
    chaleur = np.zeros((*carte.shape, 3), dtype=np.float32)
    chaleur[..., 0] = np.clip(carte * 2.0, 0, 1)              # rouge monte en premier
    chaleur[..., 1] = np.clip(carte * 2.0 - 1.0, 0, 1)        # puis vert -> donne du jaune
    chaleur[..., 2] = np.clip(1.0 - carte * 2.0, 0, 1) * 0.5  # bleu residuel dans le froid

    melange = (1 - alpha * carte[..., None]) * base + (alpha * carte[..., None]) * chaleur
    return (np.clip(melange, 0, 1) * 255).astype(np.uint8)
