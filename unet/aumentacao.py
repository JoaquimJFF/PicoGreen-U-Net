import numpy as np
import albumentations as A

# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

N_AUMENTACOES = 5
SEMENTE = 31415

# Classes presentes nas máscaras
CLASSES = [0, 1, 2]


# ============================================================
# 2. TRANSFORMAÇÕES
# ============================================================

transformacao = A.Compose([

    A.RandomToneCurve(
        scale=0.1,
        p=0.5
    ),

    A.GaussNoise(
        std_range=(0.005, 0.02),
        mean_range=(0.0, 0.0),
        p=0.3
    ),

])


# ------------------------------------------------------------
# Combinações geométricas
# ------------------------------------------------------------

COMBINACOES = [
    (k, flip)
    for flip in (False, True)
    for k in range(4)
    if (k, flip) != (0, False)
]

def geometria_d4(imagem, mascara, k, flip):

    imagem = np.asarray(imagem)
    mascara = np.asarray(mascara)

    if flip:
        imagem = np.flip(imagem, axis=1)
        mascara = np.flip(mascara, axis=1)

    imagem = np.rot90(imagem, k, axes=(0, 1))
    mascara = np.rot90(mascara, k, axes=(0, 1))

    return np.ascontiguousarray(imagem), np.ascontiguousarray(mascara)


# ============================================================
# 3. NORMALIZAÇÃO
# ============================================================

def normalizar(imagem):

    dtype_original = np.asarray(imagem).dtype
    imagem = np.asarray(imagem, dtype=np.float32)

    # Escala fixa quando o tipo permite (preserva significado
    # das intensidades entre amostras)
    if dtype_original == np.uint8:
        return imagem / 255.0

    if dtype_original == np.uint16:
        return imagem / 65535.0

    # Outros casos (float, int16, HU, etc.): min-max por imagem
    imin, imax = imagem.min(), imagem.max()

    if imax > imin:
        return (imagem - imin) / (imax - imin)

    return np.zeros_like(imagem)


# ============================================================
# 4. FUNÇÃO DE AUMENTAÇÃO
# ============================================================

def aumentar_dados(imagem, mascara, transformacao):

    imagem = normalizar(imagem)
    mascara = np.asarray(mascara, dtype=np.uint8)

    # Verifica correspondência dimensional
    if imagem.shape[:2] != mascara.shape[:2]:
        raise ValueError(
            f"Dimensões incompatíveis: "
            f"imagem {imagem.shape}, máscara {mascara.shape}"
        )

    resultado = transformacao(
        image=imagem,
        mask=mascara
    )

    imagem_aug = np.clip(resultado["image"], 0.0, 1.0).astype(np.float32)
    mascara_aug = resultado["mask"]

    # Verifica se as classes foram preservadas
    classes_encontradas = np.unique(mascara_aug)

    if not np.all(np.isin(classes_encontradas, CLASSES)):
        raise ValueError(
            f"Classes inesperadas na máscara: "
            f"{classes_encontradas}"
        )

    # Como só há flips/rotações de 90°, a contagem de pixels de
    # cada classe tem que ser idêntica à da máscara original
    for c in CLASSES:
        if np.sum(mascara == c) != np.sum(mascara_aug == c):
            raise ValueError(
                f"Contagem de pixels da classe {c} mudou após aumentação"
            )

    return imagem_aug, mascara_aug


# ============================================================
# 5. AUMENTAÇÃO DO DATASET
# ============================================================

def gerar_dataset_aumentado(
    X_treino,
    y_treino,
    n_aumentacoes=5
):

    if len(X_treino) != len(y_treino):
        raise ValueError(
            "O número de imagens e máscaras é diferente."
        )

    if n_aumentacoes > len(COMBINACOES):
        raise ValueError(
            f"n_aumentacoes={n_aumentacoes} excede as "
            f"{len(COMBINACOES)} combinações geométricas distintas "
            f"disponíveis (sem repetir)."
        )

    X_aug = []
    y_aug = []

    rng = np.random.default_rng(SEMENTE)

    for i, (imagem, mascara) in enumerate(zip(X_treino, y_treino)):

        # Imagem original (normalizada, mesma escala das aumentadas)
        X_aug.append(normalizar(imagem))
        y_aug.append(np.asarray(mascara, dtype=np.uint8).copy())

        # Sorteia, SEM reposição, quais combinações geométricas
        # serão usadas nesta imagem
        escolhas = rng.choice(
            len(COMBINACOES),
            size=n_aumentacoes,
            replace=False
        )

        # Versões aumentadas
        for idx in escolhas:

            k, flip = COMBINACOES[idx]

            # Geometria aplicada na imagem crua (dtype preservado);
            # a normalização acontece dentro de aumentar_dados
            imagem_g, mascara_g = geometria_d4(imagem, mascara, k, flip)

            seed = int(rng.integers(0, 2**31 - 1))

            transformacao_i = A.Compose(
                transformacao.transforms,
                seed=seed
            )

            img, mask = aumentar_dados(
                imagem_g,
                mascara_g,
                transformacao_i
            )

            X_aug.append(img)
            y_aug.append(mask)

        if (i + 1) % 10 == 0:
            print(f"Processadas {i + 1}/{len(X_treino)} imagens")

    # dtype=object porque as imagens podem ter shapes diferentes
    X_out = np.empty(len(X_aug), dtype=object)
    y_out = np.empty(len(y_aug), dtype=object)

    for k in range(len(X_aug)):
        X_out[k] = X_aug[k]
        y_out[k] = y_aug[k]

    return X_out, y_out