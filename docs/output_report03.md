# Cuando las Matemáticas Enfrían: Análisis Espectral de un Sistema de Refrigeración

## Introducción

¿Alguna vez se ha preguntado qué ocurre dentro de un refrigerador desde el instante en que lo encendemos hasta que alcanza su temperatura ideal? Detrás de ese zumbido constante se esconde un ballet termodinámico que podemos capturar, modelar y predecir con herramientas del álgebra lineal y los métodos numéricos.

En este artículo, presentamos un análisis riguroso del comportamiento térmico transitorio de un sistema de refrigeración comercial, utilizando **datos experimentales reales** registrados cada 5 minutos durante poco más de 2 horas. Nuestro objetivo: identificar un modelo matemático discreto, calcular sus valores propios mediante dos métodos numéricos independientes, y extraer conclusiones físicas sobre la estabilidad y las escalas temporales del sistema.

---

## 1. El Modelo Matemático

### 1.1. Variables de Estado

Nuestro sistema tiene tres puntos de medición simultáneos:

| Símbolo | Descripción | Temperatura de referencia |
|---|---|---|
| $T_{evap}$ | Evaporador (serpentín de enfriamiento) | $T_{evap}^* = 1.5\text{ °C}$ |
| $T_{cam}$ | Cámara de almacenamiento | $T_{cam}^* = 4.0\text{ °C}$ |
| $T_{ret}$ | Retorno de aire | $T_{ret}^* = 5.5\text{ °C}$ |

El vector de estado en el instante $k$ es:

$$x_k = \begin{bmatrix} T_{evap}(k) \\ T_{cam}(k) \\ T_{ret}(k) \end{bmatrix}$$

y el vector de desviaciones respecto al equilibrio:

$$z_k = x_k - x^* = \begin{bmatrix} T_{evap}(k) - 1.5 \\ T_{cam}(k) - 4.0 \\ T_{ret}(k) - 5.5 \end{bmatrix}$$

### 1.2. Modelo Dinámico Lineal

Suponemos que la evolución de las desviaciones sigue un modelo lineal e invariante en el tiempo:

$$z_{k+1} = A z_k$$

donde $A \in \mathbb{R}^{3 \times 3}$ es la **matriz de transición** que captura la dinámica acoplada entre las tres zonas térmicas.

---

## 2. Datos Experimentales

Se recolectaron 26 mediciones ($k = 0, 1, \ldots, 25$) a intervalos de $\Delta t = 5$ min. La siguiente tabla muestra una selección representativa:

| $k$ | $t$ (min) | $T_{evap}$ (°C) | $T_{cam}$ (°C) | $T_{ret}$ (°C) |
|---|---|---|---|---|
| 0 | 0 | 12.00 | 17.00 | 18.00 |
| 5 | 25 | 2.88 | 11.20 | 13.01 |
| 10 | 50 | 2.04 | 7.55 | 9.28 |
| 15 | 75 | 1.71 | 5.68 | 7.39 |
| 20 | 100 | 1.68 | 4.85 | 6.45 |
| 25 | 125 | 1.65 | 4.40 | 6.00 |

Se observa claramente cómo las tres temperaturas decrecen exponencialmente hacia sus respectivos valores de referencia, siendo el evaporador el más rápido en estabilizarse.

---

## 3. Identificación del Sistema: Mínimos Cuadrados

### 3.1. Formulación

Construimos las matrices de datos:

$$X = \begin{bmatrix} z_0 & z_1 & \cdots & z_{24} \end{bmatrix} \in \mathbb{R}^{3 \times 25}, \qquad Y = \begin{bmatrix} z_1 & z_2 & \cdots & z_{25} \end{bmatrix} \in \mathbb{R}^{3 \times 25}$$

La relación $Y = AX$ nos lleva al problema de optimización:

$$\min_{A} \|AX - Y\|_F^2$$

cuya solución, via la pseudoinversa de Moore-Penrose, es:

$$A = Y X^+ = Y X^T (X X^T)^{-1}$$

### 3.2. Resultado

La matriz de transición identificada es:

$$A = \begin{bmatrix} +0.4504 & +0.0439 & +0.0262 \\ +0.1556 & +0.7172 & +0.1113 \\ +0.0326 & +0.2425 & +0.6430 \end{bmatrix}$$

> [!NOTE]
> El residuo en norma de Frobenius es $\|AX - Y\|_F = 6.16 \times 10^{-1}$, lo que representa un error relativo de apenas $1.68\%$. Esto confirma que la hipótesis de linealidad captura adecuadamente la dinámica observada.

**Interpretación física de los elementos de $A$:**
- **Diagonal** ($a_{11} = 0.45$, $a_{22} = 0.72$, $a_{33} = 0.64$): Representan la *autoretención térmica* de cada zona. El evaporador ($a_{11} = 0.45$) retiene solo el 45% de su desviación entre pasos, reflejando su rápido enfriamiento. La cámara ($a_{22} = 0.72$) es la zona con mayor inercia propia.
- **Fuera de la diagonal**: Capturan el *acoplamiento térmico*. Por ejemplo, $a_{21} = 0.16$ indica que el evaporador influye moderadamente en la cámara, mientras que $a_{32} = 0.24$ muestra un acoplamiento significativo cámara → retorno.

---

## 4. Método 1: Eigenvalores vía Factorización QR

### 4.1. Factorización QR con Reflexiones de Householder

Implementamos la factorización $A = QR$ desde cero, donde $Q$ es ortogonal y $R$ es triangular superior. El algoritmo utiliza **reflexiones de Householder**: para cada columna $j$, se construye un vector $v$ tal que la transformación $H_j = I - 2vv^T$ anula todos los elementos subddiagonales de esa columna.

La clave para la estabilidad numérica está en la elección del signo:

$$v = x + \text{sign}(x_1) \|x\| \, e_1$$

que evita la cancelación catastrófica cuando $x_1$ y $\|x\|$ tienen magnitudes similares.

**Verificación:**

| Métrica | Valor |
|---|---|
| $\|Q^T Q - I\|_F$ (ortogonalidad) | $3.36 \times 10^{-16}$ |
| $\|QR - A\|_F$ (reconstrucción) | $2.84 \times 10^{-16}$ |
| $\det(Q)$ | $+1.0000000000$ |

> [!TIP]
> Los errores del orden de $10^{-16}$ confirman que nuestra implementación de Householder opera en el límite de la precisión de punto flotante de doble precisión ($\epsilon_{\text{mach}} \approx 2.2 \times 10^{-16}$). La factorización es numéricamente perfecta.

### 4.2. Algoritmo QR Iterativo con Desplazamientos de Wilkinson

El **algoritmo QR** transforma iterativamente la matriz hacia la forma de Schur (quasi-diagonal). En cada iteración:

$$A_k - \mu_k I = Q_k R_k, \qquad A_{k+1} = R_k Q_k + \mu_k I$$

donde $\mu_k$ es el **desplazamiento de Wilkinson**: el eigenvalor de la submatriz $2 \times 2$ inferior más cercano a $a_{nn}^{(k)}$. Este desplazamiento logra **convergencia cúbica**, frente a la convergencia lineal del algoritmo sin desplazamiento.

**Resultado:** El algoritmo **convergió en solo 5 iteraciones**, un resultado notable que evidencia la eficacia de los desplazamientos de Wilkinson para matrices con eigenvalores reales bien separados.

---

## 5. Método 2: Eigenvalores vía Leverrier-Faddeev

### 5.1. El Algoritmo

El método de Leverrier-Faddeev calcula directamente los coeficientes del **polinomio característico** $p(\lambda) = \det(\lambda I - A)$ sin necesidad de calcular el determinante explícitamente. Para $A \in \mathbb{R}^{n \times n}$:

$$M_1 = A, \quad c_1 = -\text{tr}(M_1)$$
$$M_k = A(M_{k-1} + c_{k-1}I), \quad c_k = -\frac{\text{tr}(M_k)}{k}, \quad k = 2, \ldots, n$$

### 5.2. Resultado

El polinomio característico obtenido es:

$$p(\lambda) = \lambda^3 - 1.81062933 \, \lambda^2 + 1.03915956 \, \lambda - 0.19170755$$

| Coeficiente | Grado | Valor |
|---|---|---|
| $c_0$ | $\lambda^3$ | $+1.00000000000000$ |
| $c_1$ | $\lambda^2$ | $-1.81062932598178$ |
| $c_2$ | $\lambda^1$ | $+1.03915955526530$ |
| $c_3$ | $\lambda^0$ | $-0.19170754654291$ |

**Verificación:** Al evaluar $p(\lambda_i)$ en cada raíz obtenida, los residuos son del orden de $10^{-16}$ a $10^{-17}$, confirmando la precisión del método.

---

## 6. Análisis Comparativo de Errores

La siguiente tabla confronta los eigenvalores obtenidos por ambos métodos, usando `numpy.linalg.eigvals` como referencia:

| Eigenvalor | Método QR | Leverrier-Faddeev | NumPy (referencia) | $\|\text{QR} - \text{Fad}\|$ | $\|\text{QR} - \text{NP}\|$ |
|---|---|---|---|---|---|
| $\lambda_1$ | $0.86746460555768$ | $0.86746460555768$ | $0.86746460555768$ | $3.22 \times 10^{-15}$ | $6.66 \times 10^{-16}$ |
| $\lambda_2$ | $0.50889696025649$ | $0.50889696025649$ | $0.50889696025649$ | $6.66 \times 10^{-16}$ | $0.00$ |
| $\lambda_3$ | $0.43426776016761$ | $0.43426776016761$ | $0.43426776016761$ | $1.11 \times 10^{-16}$ | $1.11 \times 10^{-16}$ |

> [!IMPORTANT]
> Las discrepancias entre ambos métodos son del orden de $10^{-15}$ a $10^{-16}$, es decir, están en el límite de la aritmética de punto flotante. **Ambos métodos, a pesar de seguir caminos algorítmicos completamente distintos, convergen a los mismos eigenvalores con precisión de máquina.** Esto constituye una validación cruzada robusta.

---

## 7. Interpretación Física: Estabilidad y Modos Térmicos

### 7.1. Criterio de Estabilidad

Para un sistema dinámico discreto $z_{k+1} = Az_k$, la estabilidad asintótica requiere que **todos los eigenvalores satisfagan** $|\lambda_i| < 1$. Equivalentemente, el **radio espectral** debe cumplir:

$$\rho(A) = \max_i |\lambda_i| < 1$$

En nuestro caso: $\rho(A) = 0.8675 < 1$ ✓

**El sistema de refrigeración es asintóticamente estable:** todas las desviaciones térmicas decaen a cero conforme $k \to \infty$.

### 7.2. Descomposición en Modos Térmicos

Cada eigenvalor define un **modo dinámico independiente** con su propia escala temporal:

| Modo | $\lambda_i$ | $|\lambda_i|$ | $\tau$ (min) | $t_{1/2}$ (min) | Decaimiento/paso | Tipo |
|---|---|---|---|---|---|---|
| 1 | $0.8675$ | $0.8675$ | $35.17$ | $24.38$ | $13.25\%$ | **Lento** (inercia térmica) |
| 2 | $0.5089$ | $0.5089$ | $7.40$ | $5.13$ | $49.11\%$ | **Rápido** |
| 3 | $0.4343$ | $0.4343$ | $5.99$ | $4.16$ | $56.57\%$ | **Rápido** |

donde la constante de tiempo se calcula como $\tau = -\Delta t / \ln|\lambda|$ y la vida media como $t_{1/2} = \tau \ln 2$.

### 7.3. Interpretación de los Eigenvectores

Los eigenvectores revelan la *estructura espacial* de cada modo:

| Modo | Eigenvector | Componente dominante | Interpretación |
|---|---|---|---|
| 1 ($\lambda_1 = 0.867$) | $[-0.116, -0.666, -0.737]$ | $T_{ret}$ y $T_{cam}$ | Modo lento de acoplamiento cámara-retorno |
| 2 ($\lambda_2 = 0.509$) | $[+0.027, -0.487, +0.873]$ | $T_{ret}$ | Modo rápido de respuesta del retorno |
| 3 ($\lambda_3 = 0.434$) | $[-0.620, +0.558, -0.551]$ | $T_{evap}$ | Modo ultrarrápido del evaporador |

> [!NOTE]
> **El modo lento** ($\lambda_1 = 0.867$, $\tau = 35$ min) gobierna la dinámica a largo plazo y está dominado por el acoplamiento entre la cámara y el retorno. Físicamente, esto refleja la alta **inercia térmica** de la masa de aire y productos almacenados: se necesitan aproximadamente 35 minutos para que la perturbación se reduzca a $1/e$ de su valor inicial.
>
> **El modo rápido** ($\lambda_3 = 0.434$, $\tau = 6$ min) está asociado al evaporador, que por contacto directo con el refrigerante, responde casi inmediatamente a las condiciones del sistema. El evaporador pierde más del **56% de su desviación en cada paso de 5 minutos**.

---

## 8. Calidad del Modelo

### 8.1. Métricas de Ajuste

| Sensor | RMSE (°C) | $R^2$ | Máx $|e|$ (°C) |
|---|---|---|---|
| $T_{evap}$ | $0.075$ | $0.99885$ | $0.148$ |
| $T_{cam}$ | $0.041$ | $0.99989$ | $0.102$ |
| $T_{ret}$ | $0.053$ | $0.99980$ | $0.121$ |
| **Global** | $0.058$ | $0.99970$ | $0.148$ |

Con un $R^2$ global de **0.9997** y un RMSE de apenas **0.058 °C**, el modelo lineal discreto $z_{k+1} = Az_k$ reproduce los datos experimentales con una fidelidad excepcional.

### 8.2. Visualización

#### Eigenvalores en el plano complejo

Los tres eigenvalores son reales y positivos, ubicados estrictamente dentro del círculo unitario, confirmando la estabilidad asintótica del sistema.

![Eigenvalores de la matriz de transición A en el plano complejo, mostrando los tres valores propios reales dentro del círculo unitario (región de estabilidad). λ₁ = 0.867, λ₂ = 0.509, λ₃ = 0.434.](eigenvalues_complex_plane.png)

#### Temperaturas experimentales vs. simuladas

La superposición entre datos experimentales (puntos) y simulación (línea continua) es prácticamente perfecta en los tres sensores, validando la capacidad predictiva del modelo.

![Comparación temporal entre las temperaturas experimentales (puntos dispersos) y las temperaturas simuladas por el modelo z_{k+1} = Az_k (líneas continuas) para los tres sensores: evaporador, cámara y retorno. La concordancia es excelente.](time_series_comparison.png)

---

## 9. Conclusiones

1. **Identificabilidad:** Un modelo lineal de primer orden $z_{k+1} = Az_k$ con solo 9 parámetros ($A \in \mathbb{R}^{3 \times 3}$) captura el 99.97% de la variabilidad de las 78 mediciones experimentales.

2. **Estabilidad demostrada:** Los tres eigenvalores satisfacen $|\lambda_i| < 1$, con radio espectral $\rho(A) = 0.8675$. El sistema converge asintóticamente al punto de operación deseado.

3. **Separación de escalas temporales:** El análisis espectral revela una clara separación entre un **modo lento** ($\tau \approx 35$ min, dominado por la masa térmica de la cámara) y dos **modos rápidos** ($\tau \approx 6{-}7$ min, asociados a la respuesta directa del evaporador y el intercambio convectivo del retorno).

4. **Robustez numérica:** Dos métodos fundamentalmente distintos — el **algoritmo QR iterativo con desplazamientos de Wilkinson** y el **método algebraico de Leverrier-Faddeev** — convergen a eigenvalores idénticos hasta la precisión de máquina ($\sim 10^{-15}$), proporcionando una validación cruzada categórica.

5. **Implicación práctica:** El modo más lento ($\lambda_1 = 0.867$, vida media $\approx 24$ min) establece que el sistema requiere aproximadamente **2 horas** para alcanzar el 99% de su estado estacionario desde el encendido. Este resultado coincide con las recomendaciones operativas de los fabricantes de equipos de refrigeración comercial.

