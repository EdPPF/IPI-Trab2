import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# 1. Ler imagem 
img = cv.imread('./brain/brain.jpg')
assert img is not None, "Erro ao ler a imagem. Verifique o caminho e o formato da imagem."
# 2. Converter para monocromático (grayscale)
gray_img = cv.imread('./brain/brain.jpg', 0)
assert gray_img is not None, "Erro ao ler a imagem. Verifique o caminho e o formato da imagem."

# 3. filtro passa baixas e filtro de mediana para tirar ruído
blurred = cv.GaussianBlur(gray_img, (5, 5), 0)
median = cv.medianBlur(gray_img, 5)

img_filtrada = median # Preferi a mediana (empiricamente)

# histograma da imagem filtrada
histograma = cv.calcHist([img_filtrada], [0], None, [256], [0, 256])

# Binarização por Método de Otsu
limiar_otsu, img_binaria = cv.threshold(img_filtrada, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)

print(f"Limiar ótimo calculado por Otsu: {limiar_otsu}")

# cv.imwrite('./brain/brain_binaria.jpg', img_binaria)

# --- Opening and Closing ---
SE_disk7 = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
# Opening
im_o = cv.morphologyEx(img_binaria, cv.MORPH_OPEN, SE_disk7)

# Closing
im_c = cv.morphologyEx(img_binaria, cv.MORPH_CLOSE, SE_disk7)


num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(im_c, connectivity=8)

# Criando uma lista de (label, area) ignorando o fundo (label 0)
componentes = []
for i in range(1, num_labels):
    componentes.append((i, stats[i, cv.CC_STAT_AREA]))

# Ordenando a lista do maior para o menor com base na área
componentes.sort(key=lambda x: x[1], reverse=True)

# O crânio na imagem é o maior componente. Analisando empiricamente a partir do fechamento, o tumor foi o quarto maior
label_cranio = componentes[0][0]
label_tumor = componentes[3][0]

# Isolando o Tumor
img_tumor = np.zeros_like(im_c)
img_tumor[labels == label_tumor] = 255

# Criando um mapa de cores para visualização gráfica
# Isso pinta cada componente de uma cor aleatória para ver se eles estão se tocando
img_colorida = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
for i in range(1, num_labels):
    cor = np.random.randint(0, 255, size=3).tolist() # cor aleatória
    img_colorida[labels == i] = cor


plt.figure(figsize=(7, 3))

plt.subplot(1, 3, 2)
plt.title('Histograma e Limiar de Otsu')
plt.plot(histograma, color='black')
plt.axvline(x=limiar_otsu, color='red', linestyle='--', label=f'Otsu: {limiar_otsu}')
plt.xlim(0, 256)
plt.legend()

plt.figure(figsize=(15, 10))

# 1. Imagem Original
plt.subplot(2, 3, 1)
plt.title('1. Imagem Original (Grayscale)')
plt.imshow(gray_img, cmap='gray')
plt.axis('off')

# 2. Imagem Binarizada
plt.subplot(2, 3, 2)
plt.title('2. Binarização (Otsu)')
plt.imshow(img_binaria, cmap='gray')
plt.axis('off')

# 3. Abertura Morfológica
plt.subplot(2, 3, 3)
plt.title('3. Abertura (Remove Ruídos)')
plt.imshow(im_o, cmap='gray')
plt.axis('off')

# 4. Fechamento Morfológica
plt.subplot(2, 3, 4)
plt.title('4. Fechamento (Preenche Buracos)')
plt.imshow(im_c, cmap='gray')
plt.axis('off')

# 5. Mapa Colorido (Verificação de Conexões)
plt.subplot(2, 3, 5)
plt.title('5. Componentes Conexos Detectados')
plt.imshow(cv.cvtColor(img_colorida, cv.COLOR_BGR2RGB))
plt.axis('off')

# 6. Resultado Final: Tumor Isolado
plt.subplot(2, 3, 6)
plt.title('6. Máscara do Tumor (4ª Maior Área)')
plt.imshow(img_tumor, cmap='gray')
plt.axis('off')

# Ajusta os espaçamentos e exibe a imagem
plt.tight_layout()
plt.show()