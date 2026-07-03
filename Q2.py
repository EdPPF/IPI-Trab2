import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# 1. Ler a imagem “onion.jpg”
img = cv.imread("./brain/onion.jpg")
assert img is not None, "Erro ao ler a imagem. Verifique o caminho e o formato da imagem."

# 2. Rode o algoritmo de k-means de forma de tentar identificar a melhor quantidade de cluster para tentar segmentar por cor, de forma que segmente cada vegetal

# 2.1. Ler a imagem e converter para RGB (OpenCV lê em BGR por padrão)
img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)

# 2.2. Preparar os dados para o K-Means
# O K-Means espera uma lista de pontos (dados 2D). Nossa imagem é 3D (Altura x Largura x 3 Canais de Cor).
# Precisamos "achatar" a imagem para uma matriz plana de pixels x 3 cores.
pixels = img_rgb.reshape((-1, 3))

# Converter para float32 (requisito do OpenCV para o K-Means)
pixels = pixels.astype(np.float32)

# 2.3. Configurar os parâmetros do algoritmo K-Means
# Critério de parada: Parar após 100 iterações OU se os centroides se moverem menos que 0.2 (epsilon)
criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.2)

# Definir a quantidade de clusters (K). 
# Com base na imagem, umas 7 cores
K = 7
attempts = 10 # O algoritmo tentará 10 inicializações diferentes e manterá a melhor

# Rodar o K-Means
best_labels = np.empty((pixels.shape[0], 1), dtype=np.int32)
ret, labels, centers = cv.kmeans(
	pixels,
	K,
	best_labels,
	criteria,
	attempts,
	cv.KMEANS_RANDOM_CENTERS,
)

# 2.4. Reconstruir a imagem segmentada
# Os 'centers' contêm as cores médias (em float) de cada cluster. Vamos converter para inteiros de 8 bits.
centers = np.uint8(centers)

# 'labels' contém o índice do cluster (de 0 a K-1) ao qual cada pixel pertence.
# Mapeamos cada label para a cor do seu respectivo centroide.
label_idx = labels.reshape(-1).astype(np.intp, copy=False)
segmented_pixels = np.take(centers, label_idx, axis=0)

# Remodelar a matriz plana de volta para o formato original da imagem (Altura x Largura x 3)
segmented_image = segmented_pixels.reshape(img_rgb.shape)

# 3. Mostre o resultado da segmentação
plt.figure(figsize=(14, 7))

plt.subplot(1, 2, 1)
plt.title('Imagem Original')
plt.imshow(img_rgb)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title(f'Segmentação K-Means (K={K})')
plt.imshow(segmented_image)
plt.axis('off')

plt.tight_layout()
plt.show()
